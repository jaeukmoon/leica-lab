@echo off
cd /d "%~dp0"
set PY=python
if exist .venv\Scripts\python.exe set PY=.venv\Scripts\python.exe
rem "run.bat lan" exposes the app on the local network (phone/tablet access).
set HOST=127.0.0.1
if /i "%1"=="lan" set HOST=0.0.0.0
%PY% -m uvicorn server.main:app --host %HOST% --port 8791
