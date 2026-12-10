#!/usr/bin/env bash
# Static packaging validation for PCBP (daemonless — safe on runners without a
# Docker daemon). Mirrors the CI checks in .github/workflows/docker-publish.yml.
#
#   scripts/validate-packaging.sh
#
# Exits non-zero on the first failed check group. Docker CLI with compose
# plugin is required (docker compose config renders without a daemon).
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

echo "== unedited .env.example must refuse to render (guards fire) =="
cp .env.example .env
if docker compose -f docker-compose.yml config -q 2>/tmp/pcbp-guard.err; then
  bad "compose rendered from an UNEDITED .env.example — a :? guard is broken"
else
  grep -qE 'set (DOMAIN|ACME_EMAIL|DASHBOARD_USERS)' /tmp/pcbp-guard.err \
    && ok "unedited .env.example fails with the guiding guard message" \
    || bad "guard failed without a guiding message: $(head -3 /tmp/pcbp-guard.err)"
fi
rm -f .env

echo "== all three variants render (daemonless) =="
# Keep .env materialized (env_file requires the file); exported shell vars
# win over .env for ${} interpolation, so the guards get real values while
# env_file-only keys (Alpaca…) stay empty.
cp .env.example .env
export APP_IMAGE=ghcr.io/xs-t/pcbp:ci
export DOMAIN=ci.example.com ACME_EMAIL=ci@example.com
export DASHBOARD_USERS='ci-user:$apr1$CIxNW$Ignored'
for f in docker-compose.yml portainer/stack.yml portainer/stack-existing-traefik.yml; do
  if docker compose -f "$f" config -q 2>/tmp/pcbp-render.err; then
    ok "$f renders clean"
  else
    bad "$f failed: $(head -3 /tmp/pcbp-render.err)"
  fi
done

echo "== rendered hardening + labels (docker-compose.yml) =="
CFG=$(docker compose -f docker-compose.yml config --format json)
echo "$CFG" | jq -e '
  .services.app as $a
  | ($a.read_only == true)
    and ($a.cap_drop // [] | index("ALL") != null)
    and (($a.security_opt // []) | index("no-new-privileges:true") != null)
    and ($a.labels["traefik.http.services.pcbp-dash.loadbalancer.healthcheck.path"] == "/healthz")
    and (.volumes.pcbp_data.name == "pcbp_data")
    and (.volumes.letsencrypt.name == "pcbp_letsencrypt")
' >/dev/null && ok "app: read_only + cap_drop ALL + no-new-privileges + /healthz label + fixed-name volumes" \
  || bad "app service hardening/labels drifted"
echo "$CFG" | jq -e '
  .services.traefik.command
  | (index("--providers.docker.exposedByDefault=false") != null)
    and (index("--accesslog.fields.headers.defaultmode=drop") != null)
    and (index("--certificatesresolvers.le.acme.tlschallenge=true") != null)
' >/dev/null && ok "traefik: exposedByDefault=false + accesslog header drop + ACME TLS challenge" \
  || bad "traefik command flags drifted"

echo "== portainer stacks: CE-safe (no build, no env_file, no relative binds) =="
for f in portainer/stack.yml portainer/stack-existing-traefik.yml; do
  if grep -qE '^\s*(build|env_file):' "$f" || grep -qE ':\s*\./' "$f"; then
    bad "$f uses build/env_file/relative mounts (Portainer-CE-unsafe)"
  else
    ok "$f has no build/env_file/relative mounts"
  fi
  grep -q 'traefik.http.middlewares.dash-compress.compress=true' "$f" \
    && ok "$f inlines the compress middleware as a label" \
    || bad "$f missing inline compress middleware"
done

echo "== Dockerfile hardening =="
for pat in 'HEALTHCHECK' 'STOPSIGNAL SIGTERM' 'USER pcbp' 'AS build'; do
  grep -qE "$pat" Dockerfile && ok "Dockerfile: $pat" || bad "Dockerfile missing $pat"
done

echo
echo "validate-packaging: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
