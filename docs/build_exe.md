# Windows Launcher EXE

Headtris uses a lightweight launcher exe for local Windows builds.

This is not a standalone application bundle. The exe only starts the existing
project runtime:

```bat
.\.venv\Scripts\python.exe app.py
```

Torch, CUDA, Policy V3, and the model checkpoint stay outside the exe.

## Required Files Next To The Launcher

Run the launcher from the Headtris project root, or keep these files next to the
launcher:

```text
.venv\Scripts\python.exe
app.py
frontend\
backend\
tools\
models\policy_v3_full_e20.pt
```

The launcher checks these paths before starting Flask. If any required path is
missing, it prints a clear error and exits.

## Build

The build script uses the AI worktree virtual environment directly. It does not
use `python` from `PATH`, and it does not install packages.

```bat
build\build_exe.bat
```

The build script runs:

```bat
C:\Users\simon\Desktop\Headtris\AI\.venv\Scripts\python.exe -m PyInstaller ...
```

The output is:

```text
dist\Headtris.exe
```

For normal use, place `Headtris.exe` in the project root so the external
`.venv`, `app.py`, `frontend`, `backend`, `tools`, and `models` paths are found.
The `dist\Headtris.exe` artifact can also be used for build smoke testing from
this repo checkout.

## What Is Packaged

The exe packages only the launcher code.

It does not package:

- `torch`
- `numpy`
- `pandas`
- `matplotlib`
- `frontend/`
- `backend/`
- `tools/`
- `models/`
- `dataset/`
- `dataset_cache/`
- `replays/`
- `runs/`
- `logs/`

Policy V3 works because the launcher starts the external `.venv` Python, which
loads the normal project files and `models\policy_v3_full_e20.pt`.

## Run

From the project root:

```bat
Headtris.exe
```

Or in development mode:

```bat
.\.venv\Scripts\python.exe app.py
```

The Flask app then serves the frontend at:

```text
http://127.0.0.1:5000
```

## Notes

- Do not delete `.venv` if you want the launcher exe to run Policy V3.
- Do not move `models\policy_v3_full_e20.pt` unless the backend model path is
  updated too.
- This launcher avoids PyInstaller CUDA/Torch packaging issues by keeping the AI
  runtime external.
