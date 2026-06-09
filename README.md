# Headtris

Headtris is a browser-based Tetris-style player vs AI game with Cold Clear integration, visible/headless selfplay, replay output, dataset output, and early imitation-learning tooling.

## Quick Start On A New Computer

Install:

- Git
- Python 3.11.x

Clone the repo:

```bat
git clone https://github.com/tsn0706/headtris.git
cd headtris
```

Create the environment and install game dependencies:

```bat
scripts\setup.bat
```

Run the game:

```bat
.venv\Scripts\activate
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Manual Setup

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-headtris.txt
python app.py
```

## Launcher

```bat
python launcher.py
```

The launcher starts the local Flask server and opens the browser. It uses `127.0.0.1:5000` first and tries `5001` if `5000` is occupied.

## Health Check

Open:

```text
http://127.0.0.1:5000/api/health
```

Check that:

- `socketio` is `true`
- `cold_clear.available` is `true`
- `cold_clear.path` points to `backend/cold_clear/cold_clear.dll`

## Project Layout

```text
app.py                         Flask app entry point
launcher.py                    Local launcher
backend/cold_clear/            Cold Clear adapter and DLL
frontend/pages/game/index.html Game page
frontend/css/                  CSS files
frontend/js/                   JavaScript modules
frontend/assets/               Images, audio, and static assets
tools/                         Dataset, training, evaluation, and report tools
docs/                          Documentation
scripts/                       Setup and run scripts
build/                         Windows exe packaging scripts
```

## Requirements Files

- `requirements-headtris.txt`: game runtime dependencies
- `requirements-ai.txt`: AI training and experiment dependencies
- `requirements-dev.txt`: development, testing, and packaging tools
- `requirements.txt`: compatibility file that installs runtime dependencies

Install AI dependencies only when training models:

```bat
python -m pip install -r requirements-ai.txt
```

Install dev dependencies only when testing or packaging:

```bat
python -m pip install -r requirements-dev.txt
```

## Windows EXE Build

Install dev dependencies:

```bat
python -m pip install -r requirements-dev.txt
```

Build:

```bat
build\build_exe.bat
```

Output is written to `dist/`. Generated build output is local-only and should not be committed.

## Generated Data

These directories are local artifacts and are not expected to be in GitHub:

```text
.venv/
dataset/
replays/
runs/
models/
reports/
logs/
dist/
```

Regenerate them by running selfplay, training tools, or report tools.

## Common Problems

`py` is not recognized:
Install Python 3.11 from python.org and enable "Add Python to PATH".

Wrong Python version:
Run `py -0p` to list installed Python versions, then use `py -3.11`.

`pip` is missing:
Run `python -m ensurepip --upgrade`.

Flask cannot import:
Activate `.venv`, then run `python -m pip install -r requirements-headtris.txt`.

Socket.IO import error:
Reinstall runtime dependencies with `python -m pip install -r requirements-headtris.txt`.

Cold Clear DLL missing:
Confirm `backend/cold_clear/cold_clear.dll` exists and check `/api/health`.

Frontend white screen:
Confirm the server is running from the project root. Then check that `/css/main.css` and `/js/main.js` load in the browser.

Port 5000 is busy:
Use `python launcher.py`, or set another port with `PORT=5001 python app.py` in a shell that supports environment variables.

## More Docs

- `docs/setup.md`
- `docs/project_structure.md`
- `docs/build_exe.md`
- `docs/cold_clear_integration.md`
- `docs/dataset.md`
- `docs/imitation_learning.md`
- `docs/ai_plan.md`
