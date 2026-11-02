#!/usr/bin/env bash
# PCBP regression gate — one command, exit code = pass/fail.
#
# Runs (in order): full pytest suite -> bounded multi-seed bench gate
# (3 seeds x 2000 bars, mean > 52% and every seed > 50%) -> one
# regime-shift run (seed 7, 1000+1000 bars, post-shift accuracy > 50%).
#
# Threshold provenance: pcbp/regression.py module docstring (single source
# of truth; measured 2026-11-01 on Python 3.13.5 / numpy 2.5.4; at least
# 2pp below the measured mean, never above the 52%/50% spec floors).
#
# Usage: scripts/regression.sh [--skip-pytest]
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python
  else PY=python3; fi
fi

exec "$PY" -m pcbp regression "$@"
