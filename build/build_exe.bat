@echo off
setlocal
cd /d "%~dp0.."

set "APP_NAME=Headtris"
set "ROOT_DIR=%CD%"
set "PYTHON_EXE=C:\Users\simon\Desktop\Headtris\AI\.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
  echo Build failed: Python not found at "%PYTHON_EXE%"
  exit /b 1
)

"%PYTHON_EXE%" -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --name %APP_NAME% ^
  --onefile ^
  --specpath build ^
  --exclude-module torch ^
  --exclude-module numpy ^
  --exclude-module pandas ^
  --exclude-module matplotlib ^
  launcher.py

if errorlevel 1 (
  echo Build failed.
  exit /b 1
)

echo Built dist\%APP_NAME%.exe
echo This is a launcher exe. Keep .venv, app.py, frontend, backend, tools, and models next to the project root.
if exist build\%APP_NAME% rmdir /s /q build\%APP_NAME%
endlocal
