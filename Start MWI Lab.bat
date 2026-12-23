@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" goto missing
start "" ".venv\Scripts\pythonw.exe" run_app.py
exit /b 0
:missing
echo MWI Lab is not installed yet in this folder.
echo.
echo Install it with these two commands, then double-click this file again:
echo   py -m venv .venv
echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
pause
