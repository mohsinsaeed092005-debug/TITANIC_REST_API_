@echo off
setlocal
cd /d "%~dp0"
set PYTHONPATH=%CD%\_deps
python -m uvicorn name:app --host 127.0.0.1 --port 8000
pause
