Set-Location (Join-Path $PSScriptRoot '..')
python -m pip install -r requirements-headtris.txt
python app.py
