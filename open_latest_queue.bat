@echo off
setlocal EnableExtensions
REM Open the most recent queue output folder of DeepSeek-OCR-2 Client.
REM Results live in the app's data folder: %DEEPSEEK_OCR_DATA_DIR%\outputs when that
REM variable is set, otherwise %LOCALAPPDATA%\deepseek-ocr-client\outputs.

if defined DEEPSEEK_OCR_DATA_DIR (
    set "DATA_ROOT=%DEEPSEEK_OCR_DATA_DIR%"
) else (
    set "DATA_ROOT=%LOCALAPPDATA%\deepseek-ocr-client"
)
set "OUTPUT_DIR=%DATA_ROOT%\outputs"

echo Looking for the latest queue results in:
echo   "%OUTPUT_DIR%"
echo.

if not exist "%OUTPUT_DIR%" (
    echo No output folder found.
    echo Process a queue first, then run this script.
    pause
    exit /b 1
)

REM Queue folders are named queue_YYYYMMDD_HHMMSS: the first name in descending order is the newest.
set "LATEST="
for /f "delims=" %%i in ('dir "%OUTPUT_DIR%\queue_*" /b /ad /o-n 2^>nul') do (
    if not defined LATEST set "LATEST=%%i"
)
if not defined LATEST (
    echo No queue folders found in "%OUTPUT_DIR%".
    echo Process a queue first, then run this script.
    pause
    exit /b 1
)

set "FULL_PATH=%OUTPUT_DIR%\%LATEST%"
echo Found: %LATEST%
echo Opening: "%FULL_PATH%"
echo.

explorer "%FULL_PATH%"

if exist "%FULL_PATH%\queue_summary.json" (
    echo Queue Summary:
    type "%FULL_PATH%\queue_summary.json"
    echo.
)

echo.
echo Folder opened in Explorer.
pause
