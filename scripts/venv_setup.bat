@echo off
setlocal

cd /d "%~dp0.."

echo [Headtris Venv] Creating/updating .venv...

py -3.11 -m venv .venv
if errorlevel 1 (
    echo [Headtris Venv] Python 3.11 was not found or venv creation failed.
    exit /b 1
)

call .venv\Scripts\activate.bat
if errorlevel 1 exit /b 1

python -m pip install --upgrade pip
if errorlevel 1 exit /b 1

python -m pip install -r requirements-headtris.txt
if errorlevel 1 exit /b 1

python -c "import flask, flask_socketio, socketio, engineio; print('[Headtris Venv] Runtime imports OK')"
if errorlevel 1 exit /b 1

echo.
echo [Headtris Venv] Ready.
echo Run:
echo   .venv\Scripts\activate
echo   python app.py

endlocal
