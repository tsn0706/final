@echo off
setlocal enabledelayedexpansion

set "APP_NAME=Headtris"
set "ADD_DATA=--add-data index.html;."

if exist js set "ADD_DATA=!ADD_DATA! --add-data js;js"
if exist css set "ADD_DATA=!ADD_DATA! --add-data css;css"
if exist assets set "ADD_DATA=!ADD_DATA! --add-data assets;assets"
if exist templates set "ADD_DATA=!ADD_DATA! --add-data templates;templates"
if exist cold_clear.dll set "ADD_DATA=!ADD_DATA! --add-binary cold_clear.dll;."

python -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --name %APP_NAME% ^
  --onefile ^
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
endlocal
