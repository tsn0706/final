@echo off
setlocal
cd /d "%~dp0.."

set "PYTHON_EXE=.\.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
  echo Headtris Python not found: %PYTHON_EXE%
  echo Please create or restore the local .venv first.
  pause
  exit /b 1
)

"%PYTHON_EXE%" app.py

pause
endlocal
