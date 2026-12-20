@echo off
setlocal
cd /d "%~dp0"

REM 1. Standalone Portable Bundle (zero system Python or Node required)
if exist "runtime\python\pythonw.exe" (
    start "" "runtime\python\pythonw.exe" "scripts\run_desktop.py" %*
    exit /b 0
)
if exist "runtime\python\python.exe" (
    "runtime\python\python.exe" "scripts\run_desktop.py" %*
    exit /b %ERRORLEVEL%
)

REM 2. Existing local .venv with compiled frontend assets (instant launch)
if exist ".venv\Scripts\pythonw.exe" if exist "frontend\dist\index.html" (
    start "" ".venv\Scripts\pythonw.exe" "scripts\run_desktop.py" %*
    exit /b 0
)

REM 3. First-run turnkey bootstrapper (creates .venv from SHA-256 locks, builds UI if needed, self-checks & launches)
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "scripts\windows_bootstrap.ps1" %*
exit /b %ERRORLEVEL%
