@echo off
cd /d "%~dp0.."
python -m pip install -r requirements-headtris.txt
python app.py
pause
