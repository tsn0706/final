# Project Structure

Headtris keeps source files, generated data, and packaging output separated so the repo can be restored quickly on a new machine.

## Root

```text
app.py                         Flask entry point
launcher.py                    Starts the server and opens the browser
README.md                      Quick start and project overview
AGENTS.md                      Codex working rules for this project
requirements-headtris.txt      Game runtime dependencies
requirements-ai.txt            AI training and experiment dependencies
requirements-dev.txt           Development and packaging dependencies
requirements.txt               Compatibility file for runtime dependencies
```

## Source Directories

```text
backend/
  cold_clear/                  Cold Clear adapter and bundled DLL

frontend/
  pages/game/index.html        Game HTML entry page
  css/                         Stylesheets
  js/                          Browser ES modules
  assets/                      Images, audio, and other static assets

tools/                         Dataset, training, evaluation, and report tools
docs/                          Project documentation
scripts/                       Setup and run scripts
build/                         Packaging scripts and spec files
```

## Generated Or Local-Only Directories

These are local artifacts and should not be committed:

```text
.venv/
dataset/
replays/
runs/
models/
reports/
logs/
dist/
build/output/
```

## Path Rules

- Flask serves static assets from `frontend/`.
- The game page is `frontend/pages/game/index.html`.
- Cold Clear lives in `backend/cold_clear/`.
- Logs are written to `logs/`.
- Replay and dataset output are written to `replays/` and `dataset/`.

When moving files, update imports, Flask paths, HTML references, and packaging paths in the same change.
