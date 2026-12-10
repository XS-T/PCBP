#!/bin/sh
# PCBP container entrypoint — supervises bot + dashboard, forwards SIGTERM.
#
# PCBP is two decoupled processes by design (pcbp/run + pcbp/dashboard sharing
# data_dir through the append-only journal). This script runs one or both
# depending on PCBP_ROLE, traps SIGTERM/SIGINT and waits for a clean exit —
# docker stop then gets the bot's persist-memory path, not a hard kill.
set -u

ROLE="${PCBP_ROLE:-all}"
CONFIG="${PCBP_CONFIG:-/app/config/config.yaml}"
DATA_DIR="${PCBP_DATA_DIR:-/app/data}"
DASH_HOST="${PCBP_DASHBOARD_HOST:-0.0.0.0}"
DASH_PORT="${PCBP_DASHBOARD_PORT:-8501}"

# Config is optional in containers: Portainer stacks and CI smoke runs mount
# none. BotConfig.load() falls back to the safe built-in defaults (paper mode,
# data_dir=data relative to /app → /app/data, the mounted volume) when the
# file is missing — a mounted config always wins.
if [ ! -f "$CONFIG" ]; then
    echo "[entrypoint] no config at $CONFIG — using built-in defaults (paper mode)"
fi

# PCBP_OFFLINE=auto → paper-trade on the built-in simulator unless Alpaca keys
# are present. Never a surprise live boot: live needs all four interlocks
# inside the container anyway (config + env + CLI flag + ack file).
if [ "${PCBP_OFFLINE:-auto}" = "auto" ]; then
    if [ -n "${ALPACA_API_KEY_ID:-}" ] && [ -n "${ALPACA_API_SECRET_KEY:-}" ]; then
        OFFLINE_FLAG=""
        echo "[entrypoint] Alpaca keys present → paper trading via Alpaca feed"
    else
        OFFLINE_FLAG="--offline"
        echo "[entrypoint] no Alpaca keys → offline paper simulator (PCBP_OFFLINE=auto)"
    fi
else
    OFFLINE_FLAG=""
fi

BOT_ARGS="run --loop --config $CONFIG $OFFLINE_FLAG"
DASH_ARGS="dashboard --config $CONFIG --host $DASH_HOST --port $DASH_PORT"

case "$ROLE" in
    bot)
        echo "[entrypoint] role=bot: $BOT_ARGS"
        exec pcbp $BOT_ARGS
        ;;
    dashboard)
        echo "[entrypoint] role=dashboard: $DASH_ARGS"
        exec pcbp $DASH_ARGS
        ;;
    all)
        # Run both, forward TERM/INT, wait for either to exit, stop the other.
        echo "[entrypoint] role=all: bot loop + dashboard"
        pcbp $BOT_ARGS &
        BOT_PID=$!
        pcbp $DASH_ARGS &
        DASH_PID=$!
        trap 'kill -TERM $BOT_PID $DASH_PID 2>/dev/null' INT TERM
        # dash has no `wait -n`; poll until either child exits
        while kill -0 "$BOT_PID" 2>/dev/null && kill -0 "$DASH_PID" 2>/dev/null; do
            sleep 1
        done
        kill -TERM $BOT_PID $DASH_PID 2>/dev/null
        wait "$BOT_PID"
        EXIT=$?
        wait "$DASH_PID" 2>/dev/null
        exit $EXIT
        ;;
    *)
        echo "[entrypoint] ERROR: unknown PCBP_ROLE '$ROLE' (expected all|bot|dashboard)" >&2
        exit 64
        ;;
esac
