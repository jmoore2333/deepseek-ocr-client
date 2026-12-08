@echo off
REM DeepSeek OCR development launcher for Windows.
REM
REM Runs start.py, which installs the pinned Python version and the locked
REM dependencies into venv\ itself, so any Python 3.9 or newer can run it.
REM Arguments are passed on (for example: start-client.bat --setup-only).
setlocal
cd /d "%~dp0"
chcp 65001 >nul 2>nul
set "PYTHONIOENCODING=utf-8"

py -3 -c "import sys; sys.exit(sys.version_info < (3, 9))" >nul 2>nul
if not errorlevel 1 (
    set "PYTHON_CMD=py -3"
    goto run
)
python -c "import sys; sys.exit(sys.version_info < (3, 9))" >nul 2>nul
if not errorlevel 1 (
    set "PYTHON_CMD=python"
    goto run
)

echo ERROR: Python 3.9 or newer is needed to run start.py.
echo Install it from https://www.python.org/downloads/windows/ and run this script again.
pause
exit /b 1

:run
%PYTHON_CMD% start.py %*
set "STATUS=%ERRORLEVEL%"
if not "%STATUS%"=="0" pause
exit /b %STATUS%
