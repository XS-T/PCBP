#!/usr/bin/env bash
# Static packaging validation for PCBP (daemonless — safe on runners without a
# Docker daemon). Run by CI in .github/workflows/docker-publish.yml.
#
#   scripts/validate-packaging.sh
#
# Exits non-zero if any check failed. Docker CLI with compose plugin is
# required (docker compose config renders without a daemon), plus jq.
set -euo pipefail
cd "$(dirname "$0")/.."

pass=0
fail=0
ok()   { echo "  ok  - $1"; pass=$((pass+1)); }
bad()  { echo "  FAIL- $1"; fail=$((fail+1)); }

echo "== env example hygiene (NEX-38: inline comments poison env_file values) =="
if grep -nE '^[A-Z_]+=[[:space:]]*#' .env.example portainer/stack.env.example; then
  bad "inline comments after KEY= found above — they become the key's VALUE through compose env_file"
else
  ok "no KEY= # comment lines in .env.example / portainer/stack.env.example"
fi

echo "== Portainer stack refuses to render without an image (guard fires) =="
if env -u APP_IMAGE docker compose -f portainer/stack.yml config -q 2>/tmp/pcbp-guard.err; then
  bad "portainer/stack.yml rendered without APP_IMAGE — the :? guard is broken"
else
  grep -q 'Set APP_IMAGE' /tmp/pcbp-guard.err \
    && ok "missing APP_IMAGE fails with the guiding guard message" \
    || bad "guard failed without a guiding message: $(head -3 /tmp/pcbp-guard.err)"
fi

echo "== both variants render (daemonless) =="
# Keep .env materialized (env_file requires the file); env_file-only keys
# (Alpaca…) stay empty, which is the offline-simulator default.
cp .env.example .env
export APP_IMAGE=ghcr.io/xs-t/pcbp:ci
for f in docker-compose.yml portainer/stack.yml; do
  if docker compose -f "$f" config -q 2>/tmp/pcbp-render.err; then
    ok "$f renders clean"
  else
    bad "$f failed: $(head -3 /tmp/pcbp-render.err)"
  fi
done

echo "== rendered hardening, network, exposure (both variants) =="
for f in docker-compose.yml portainer/stack.yml; do
  CFG=$(docker compose -f "$f" config --format json)
  echo "$CFG" | jq -e '
    .services.app as $a
    | ($a.read_only == true)
      and ($a.cap_drop // [] | index("ALL") != null)
      and (($a.security_opt // []) | index("no-new-privileges:true") != null)
      and (.volumes.pcbp_data.name == "pcbp_data")
  ' >/dev/null && ok "$f: read_only + cap_drop ALL + no-new-privileges + fixed-name pcbp_data volume" \
    || bad "$f: app service hardening drifted"
  echo "$CFG" | jq -e '(.services.app.networks | has("bots")) and (.networks.bots.name == "bots")' >/dev/null \
    && ok "$f: app on the shared private 'bots' network" \
    || bad "$f: app not on the fixed-name 'bots' network"
  echo "$CFG" | jq -e '(.services | keys) == ["app"]' >/dev/null \
    && ok "$f: single app service (no reverse proxy in this stack)" \
    || bad "$f: unexpected extra services: $(echo "$CFG" | jq -c '.services | keys')"
  echo "$CFG" | jq -e '[.services.app.ports // [] | .[] | .host_ip] | all(. == "127.0.0.1")' >/dev/null \
    && ok "$f: dashboard published on 127.0.0.1 only (it has no built-in auth)" \
    || bad "$f: a port is published beyond loopback"
  if grep -qiE 'traefik\.(enable|http|docker)|image:[[:space:]]*traefik' "$f"; then
    bad "$f still has Traefik labels or a Traefik service"
  else
    ok "$f: no Traefik labels or service"
  fi
done

echo "== portainer stack: CE-safe (no build, no env_file, no relative binds) =="
f=portainer/stack.yml
if grep -qE '^\s*(build|env_file):' "$f" || grep -qE ':\s*\./' "$f"; then
  bad "$f uses build/env_file/relative mounts (Portainer-CE-unsafe)"
else
  ok "$f has no build/env_file/relative mounts"
fi
rm -f .env

echo "== Dockerfile hardening =="
for pat in 'HEALTHCHECK' 'STOPSIGNAL SIGTERM' 'USER pcbp' 'AS build'; do
  grep -qE "$pat" Dockerfile && ok "Dockerfile: $pat" || bad "Dockerfile missing $pat"
done

echo
echo "validate-packaging: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
