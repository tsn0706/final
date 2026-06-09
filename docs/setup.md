# Setup Guide

This guide is for restoring Headtris on a new Windows computer or a fresh Codex workspace.

## Requirements

- Python 3.11.x
- Git
- Windows PowerShell or Command Prompt

Headtris runtime dependencies are intentionally kept separate from AI training dependencies. Install `requirements-headtris.txt` first when you only want to run the game.

## Fresh Clone

```bat
git clone https://github.com/tsn0706/headtris.git
cd headtris
```

## Create The Virtual Environment

Recommended one-command setup:

```bat
scripts\setup.bat
```

Manual setup:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-headtris.txt
```

## Run The Game

```bat
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

Or use the launcher:

```bat
python launcher.py
```

The launcher starts the server and opens the browser. If port `5000` is busy, it tries `5001`.

## Verify Runtime Health

Open:

```text
http://127.0.0.1:5000/api/health
```

Confirm:

- `backend` is `flask`
- `socketio` is `true`
- `cold_clear.available` is `true`
- `cold_clear.path` points to `backend/cold_clear/cold_clear.dll`

## Optional AI Environment

Only install AI dependencies when training or evaluating models:

```bat
python -m pip install -r requirements-ai.txt
```

## Common Issues

`py` is not recognized:
Install Python 3.11 from python.org and enable "Add Python to PATH".

Wrong Python version:
Run `py -0p` to list installed versions, then use `py -3.11`.

`pip` is missing:
Run `python -m ensurepip --upgrade`.

Flask import error:
Activate `.venv`, then run `python -m pip install -r requirements-headtris.txt`.

Cold Clear DLL missing:
Confirm `backend/cold_clear/cold_clear.dll` exists. The health endpoint should report the detected path.

Frontend white screen:
Confirm the server is running from the project root and that `/css/main.css` and `/js/main.js` load in the browser.
