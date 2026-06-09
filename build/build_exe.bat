@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0.."

set "APP_NAME=Headtris"
set "ROOT_DIR=%CD%"
set "ADD_DATA="

if exist frontend set "ADD_DATA=!ADD_DATA! --add-data %ROOT_DIR%\frontend;frontend"
if exist templates set "ADD_DATA=!ADD_DATA! --add-data %ROOT_DIR%\templates;templates"
if exist backend\cold_clear\cold_clear.dll set "ADD_DATA=!ADD_DATA! --add-binary %ROOT_DIR%\backend\cold_clear\cold_clear.dll;backend\cold_clear"

python -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --name %APP_NAME% ^
  --onefile ^
  --specpath build ^
  --collect-submodules flask_socketio ^
  --hidden-import engineio.async_drivers.threading ^
  --exclude-module torch ^
  --exclude-module numpy ^
  --exclude-module pandas ^
  --exclude-module matplotlib ^
  !ADD_DATA! ^
  launcher.py

if errorlevel 1 (
  echo Build failed.
  exit /b 1
)

echo Built dist\%APP_NAME%.exe
if exist build\%APP_NAME% rmdir /s /q build\%APP_NAME%
endlocal
