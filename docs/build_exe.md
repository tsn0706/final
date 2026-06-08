# Windows EXE Packaging

Headtris can be packaged as a Windows executable with PyInstaller. The EXE starts the local Flask server and opens the browser at `http://127.0.0.1:5000`.

## Build

Install runtime dependencies first:

```bat
pip install -r requirements.txt
pip install pyinstaller
```

Then build:

```bat
build_exe.bat
```

The output is:

```text
dist\Headtris.exe
```

## Runtime Behavior

Double-click `Headtris.exe`.

The launcher:

- starts the Flask app on `127.0.0.1:5000`
- opens the default browser automatically
- uses `127.0.0.1:5001` if port `5000` is already occupied
- prints a message and exits if both `5000` and `5001` are occupied

## Packaged Files

The build includes:

- `index.html`
- `js/`
- `css/`
- `assets/` if present
- `templates/` if present
- `cold_clear.dll`

The build does not include training or generated data folders:

- `dataset/`
- `replays/`
- `runs/`
- `models/`
- `reports/`

At runtime, new `replays/`, `dataset/`, and `cold_clear_debug.log` files are written next to `Headtris.exe`.

## Development Mode

Development mode is unchanged:

```bat
python app.py
```

This still serves the project from the repository folder and uses the normal development paths.
