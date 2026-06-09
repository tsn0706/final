# AGENTS.md

This file is the working guide for Codex agents entering the Headtris repo.

## Project Goal

Headtris is a browser-based Tetris game focused on player vs AI matches, visible selfplay, headless selfplay, replay/dataset capture, and future AI training workflows.

- Frontend: HTML, CSS, JavaScript ES modules in `frontend/`
- Backend: Python Flask + Flask-SocketIO in `app.py`
- Main local launcher: `launcher.py`
- Cold Clear integration: `backend/cold_clear/`
- AI and dataset tools: `tools/`

## AI Direction

Current and planned AI work includes:

- Cold Clear as the reference AI
- No T-Spin AI
- Cheese Digger / downstack AI
- Dataset generation from selfplay
- Imitation learning from Cold Clear data
- Future reinforcement learning
- Future FP32 / FP16 / INT8 / pruning model comparisons

Do not connect experimental AI models into live gameplay unless explicitly requested.

## Development Principles

- Preserve existing player vs AI, visible selfplay, headless selfplay, replay/dataset saving, death animations, scoring, and restart behavior.
- Avoid large destructive refactors.
- Analyze dependent files before moving anything.
- When changing paths, update Python imports, Flask static/template paths, HTML references, JS imports, CSS imports, packaging paths, and documentation together.
- Prefer small, reversible changes.
- If multiple approaches are realistic, list the tradeoffs before major work.

## UI And Animation Principles

Keep the current Headtris visual identity and interaction quality.

- Preserve trail effects, transparency, depth, glow, mouse interaction, and screen shake.
- Preserve Attack FX, ALL CLEAR, background blocks, menu I-piece animation, toolbar button feedback, match start effects, and match end effects.
- If rendering is moved toward Canvas, keep behavior visually consistent with the existing DOM/CSS version.
- Do not sacrifice the art direction only for performance.

## Performance Principles

- Avoid creating many DOM nodes or short-lived objects every frame.
- Prefer Canvas, object pools, and a dedicated FX manager for high-frequency effects.
- Effects Quality should be able to control particle count, lifetime, update FPS, shake strength, and grid density.
- Large rendering changes should be split into phases.

## File Organization

- `app.py`: Flask app entry point
- `launcher.py`: starts the server and opens the browser
- `backend/cold_clear/`: Cold Clear adapter and DLL
- `frontend/pages/game/index.html`: game page
- `frontend/css/`: styles
- `frontend/js/`: browser modules
- `frontend/assets/`: images, audio, and static assets
- `tools/`: dataset, training, evaluation, plotting, and report scripts
- `docs/`: project documentation
- `scripts/`: setup and run scripts
- `build/`: packaging scripts and spec files

Generated data, build output, logs, virtual environments, tokens, and large model files must not be committed.

## Modification Protocol

After each change, report:

- Change summary
- Modified files
- Risks
- Test commands and results
- Rollback method

Do not commit generated artifacts such as `dist/`, `logs/`, `.venv/`, `dataset/`, `replays/`, `runs/`, large model files, or private `.env` files.

## Basic Test Flow

Create the environment:

```bat
scripts\setup.bat
```

Run the backend:

```bat
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

Health check:

```text
http://127.0.0.1:5000/api/health
```

Expected:

- Flask responds
- Socket.IO is available
- Cold Clear reports available
- CSS and JS load from `frontend/`

Visible selfplay smoke URL:

```text
http://127.0.0.1:5000/?selfplay=1&visible=1&autoRestart=0&stepDelayMs=200
```

Headless selfplay smoke URL:

```text
http://127.0.0.1:5000/?selfplay=1&visible=0&autoRestart=1&workers=1&speedMultiplier=10&seed=1000
```
