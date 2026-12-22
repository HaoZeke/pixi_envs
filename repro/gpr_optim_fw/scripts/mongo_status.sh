#!/usr/bin/env bash
set -uo pipefail
MONGO_PORT="${MONGO_PORT:-27018}"
MONGO_PIDFILE="${MONGO_PIDFILE:-$HOME/gpr-optim-fw/mongodb.pid}"
MONGO_BIND_IP="${MONGO_BIND_IP:-127.0.0.1,172.16.71.1}"
if [[ -s "$MONGO_PIDFILE" ]] && kill -0 "$(<"$MONGO_PIDFILE")" 2>/dev/null; then
    echo "mongo: running (pid=$(<"$MONGO_PIDFILE"))"
else
    echo "mongo: stopped"
fi
nc -zv "${MONGO_BIND_IP##*,}" "$MONGO_PORT" 2>&1 || true
