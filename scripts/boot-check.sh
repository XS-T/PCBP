#!/usr/bin/env bash
# Bare-metal production-boot parity check for the PCBP container packaging.
# Runs the REAL docker-entrypoint.sh with the repo venv's pcbp on PATH,
# mimicking what the container does at role=dashboard and role=all:
#   /healthz must answer 200 {"ok":true} and SIGTERM must drain cleanly (exit 0).
# Daemonless: no Docker daemon needed. (dcFRB NEX-27 runbook pattern.)
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
PORT_DASH=8517
PORT_ALL=8518
rc=0
cleanup() { [ -n "${DASH_PID:-}" ] && kill -9 "$DASH_PID" 2>/dev/null; [ -n "${ALL_PID:-}" ] && kill -9 "$ALL_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT

wait_healthz() { # url, deadline seconds
  local url="$1" deadline=$(( $(date +%s) + $2 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if curl -fsS -m 2 "$url" 2>/dev/null | grep -q '"ok": *true'; then return 0; fi
    sleep 0.5
  done
  return 1
}

echo "== role=dashboard: entrypoint exec boot =="
( cd "$TMP" && PATH="$REPO/.venv/bin:$PATH" \
  PCBP_ROLE=dashboard PCBP_CONFIG="$TMP/config.yaml" PCBP_DATA_DIR="$TMP/data" \
  PCBP_DASHBOARD_HOST=127.0.0.1 PCBP_DASHBOARD_PORT=$PORT_DASH PCBP_OFFLINE=auto \
  sh "$REPO/docker-entrypoint.sh" ) >"$TMP/dash.log" 2>&1 &
DASH_PID=$!
if wait_healthz "http://127.0.0.1:$PORT_DASH/healthz" 20; then
  echo "  ok  - /healthz 200 {\"ok\":true} (role=dashboard)"
else
  echo "  FAIL- /healthz never healthy (role=dashboard)"; cat "$TMP/dash.log"; rc=1
fi
# Dockerfile HEALTHCHECK command parity (stdlib urllib, no curl in image):
( cd "$TMP" && PATH="$REPO/.venv/bin:$PATH" PCBP_DASHBOARD_PORT=$PORT_DASH \
  "$REPO/.venv/bin/python" -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PCBP_DASHBOARD_PORT','8501')+'/healthz',timeout=4)" ) \
  && echo "  ok  - Dockerfile HEALTHCHECK command exits 0" \
  || { echo "  FAIL- HEALTHCHECK command"; rc=1; }
kill -TERM "$DASH_PID" 2>/dev/null
for i in $(seq 1 20); do kill -0 "$DASH_PID" 2>/dev/null || break; sleep 0.5; done
if kill -0 "$DASH_PID" 2>/dev/null; then
  echo "  FAIL- role=dashboard did not exit on SIGTERM"; kill -9 "$DASH_PID"; rc=1
else
  wait "$DASH_PID"; code=$?
  if [ "$code" = 0 ] && grep -q "dashboard stopped" "$TMP/dash.log" && ! grep -q Traceback "$TMP/dash.log"; then
    echo "  ok  - SIGTERM drain: exit 0, clean shutdown message, no traceback (role=dashboard)"
  else
    echo "  FAIL- role=dashboard exit=$code"; tail -20 "$TMP/dash.log"; rc=1
  fi
fi
DASH_PID=""

echo "== role=all: bot loop + dashboard supervised, entrypoint forwards TERM =="
( cd "$TMP" && PATH="$REPO/.venv/bin:$PATH" \
  PCBP_ROLE=all PCBP_CONFIG="$TMP/config.yaml" PCBP_DATA_DIR="$TMP/data-all" \
  PCBP_DASHBOARD_HOST=127.0.0.1 PCBP_DASHBOARD_PORT=$PORT_ALL PCBP_OFFLINE=auto \
  sh "$REPO/docker-entrypoint.sh" ) >"$TMP/all.log" 2>&1 &
ALL_PID=$!
if wait_healthz "http://127.0.0.1:$PORT_ALL/healthz" 30; then
  echo "  ok  - /healthz 200 (role=all, bot looping in parallel)"
else
  echo "  FAIL- /healthz never healthy (role=all)"; cat "$TMP/all.log"; rc=1
fi
sleep 2   # let the bot record at least a poll cycle of offline learning
kill -TERM "$ALL_PID" 2>/dev/null
for i in $(seq 1 40); do kill -0 "$ALL_PID" 2>/dev/null || break; sleep 0.5; done
if kill -0 "$ALL_PID" 2>/dev/null; then
  echo "  FAIL- role=all did not exit on SIGTERM"; kill -9 "$ALL_PID"; rc=1
else
  wait "$ALL_PID"; code=$?
  if [ "$code" = 0 ] && ! grep -q Traceback "$TMP/all.log"; then
    echo "  ok  - SIGTERM drain: exit 0, no traceback (role=all)"
  else
    echo "  FAIL- role=all exit=$code"; tail -20 "$TMP/all.log"; rc=1
  fi
fi
ALL_PID=""

echo
[ "$rc" = 0 ] && echo "production-boot check: ALL PASS" || echo "production-boot check: FAILURES"
exit "$rc"
