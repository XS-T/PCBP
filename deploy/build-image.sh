#!/usr/bin/env sh
# Build the image directly on the Portainer host (no registry needed), then deploy a stack-image.yml
# with BOT_IMAGE=pcbp:latest.
#   Usage (from the repo root on the server):  sh deploy/build-image.sh
set -e
cd "$(dirname "$0")/.."
docker build -t pcbp:latest .
echo
echo "Built pcbp:latest. In Portainer deploy deploy/portainer/stack-image.yml (or the -traefik one)"
echo "with BOT_IMAGE=pcbp:latest."
