@echo off
cd /d "%~dp0"
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv || (echo Python 3.10+ is required & pause & exit /b 1)
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\pip install -r requirements.txt
)
if not exist .env copy .env.example .env >nul & echo Created .env - edit ADMIN_PASSWORD then run again. & notepad .env & exit /b 0
echo Starting PCBP on http://127.0.0.1:8000
start "" http://127.0.0.1:8000
.venv\Scripts\python -m app.main
pause
