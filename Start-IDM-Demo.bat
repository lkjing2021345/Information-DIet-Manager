@echo off
setlocal
cd /d "%~dp0"
call "Start-IDM-Desktop.bat" --demo %*
