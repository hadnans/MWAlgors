@echo off
setlocal
set "ROOT_DIR=%~dp0.."
pushd "%ROOT_DIR%"

set "PY=%ROOT_DIR%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" -m pip show pyinstaller >nul 2>&1
if errorlevel 1 (
    echo Installing PyInstaller...
    "%PY%" -m pip install pyinstaller
    if errorlevel 1 exit /b %errorlevel%
)

echo Building mwi_lab.exe via packaging\mwi_lab.spec...
"%PY%" -m PyInstaller --noconfirm --clean packaging\mwi_lab.spec
if errorlevel 1 exit /b %errorlevel%

echo Done! Executable located at: %ROOT_DIR%\dist\mwi_lab\mwi_lab.exe
popd
endlocal
