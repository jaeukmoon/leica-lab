#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=python
[ -x .venv/bin/python ] && PY=.venv/bin/python
# "./run.sh lan" exposes the app on the local network (phone/tablet access).
HOST=127.0.0.1
[ "$1" = "lan" ] && HOST=0.0.0.0
"$PY" -m uvicorn server.main:app --host "$HOST" --port 8791
