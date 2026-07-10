#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=python
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" -m uvicorn server.main:app --host 127.0.0.1 --port 8791
