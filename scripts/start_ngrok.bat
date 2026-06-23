@echo off
setlocal

where ngrok >nul 2>nul
if errorlevel 1 (
  echo ngrok was not found.
  echo Install ngrok and make sure ngrok.exe is available in PATH.
  echo Download: https://ngrok.com/download
  pause
  exit /b 1
)

ngrok http 5000

pause
endlocal
