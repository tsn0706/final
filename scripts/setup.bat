@echo off
setlocal

cd /d "%~dp0.."

echo [Headtris Setup] Project root: %CD%
echo [Headtris Setup] Checking Python 3.11...

py -3.11 --version >nul 2>nul
if errorlevel 1 (
    echo [Headtris Setup] Python 3.11 was not found.
    echo Install Python 3.11.x from https://www.python.org/downloads/windows/
    echo Make sure "Add Python to PATH" is enabled.
    exit /b 1
)

py -3.11 -m venv .venv
if errorlevel 1 (
    echo [Headtris Setup] Failed to create .venv.
    exit /b 1
)

call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo [Headtris Setup] Failed to activate .venv.
    exit /b 1
)

python -m pip install --upgrade pip
if errorlevel 1 exit /b 1

python -m pip install -r requirements-headtris.txt
if errorlevel 1 exit /b 1

python -c "import flask, flask_socketio, socketio, engineio; print('[Headtris Setup] Runtime imports OK')"
if errorlevel 1 (
    echo [Headtris Setup] Runtime import check failed.
    exit /b 1
)

python -c "import importlib.util; print('[Headtris Setup] eventlet optional:', bool(importlib.util.find_spec('eventlet')))"

echo.
echo [Headtris Setup] Done.
echo Next:
echo   .venv\Scripts\activate
echo   python app.py
echo.
echo Open:
echo   http://127.0.0.1:5000

endlocal
