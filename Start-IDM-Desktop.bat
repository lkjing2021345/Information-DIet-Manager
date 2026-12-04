@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "scripts\run_desktop.py" %*
    exit /b 0
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "scripts\run_desktop.py" %*
    exit /b %ERRORLEVEL%
)
python "scripts\run_desktop.py" %*
