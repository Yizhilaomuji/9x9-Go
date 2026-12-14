@echo off
setlocal
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Project Python not found: "%PYTHON%"
    pause
    exit /b 1
)
cd /d "%~dp0"
"%PYTHON%" -u "%~dp0Go_training.py" %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" (
    echo Training exited with code %RESULT%.
    pause
)
exit /b %RESULT%
