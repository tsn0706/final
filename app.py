from __future__ import annotations

import json
import os
import re
import sys
import uuid
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
FRONTEND_DIR = BASE_DIR / "frontend"
GAME_PAGE_DIR = FRONTEND_DIR / "pages" / "game"
OUTPUT_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else BASE_DIR
REPLAYS_DIR = OUTPUT_DIR / "replays"
DATASET_DIR = OUTPUT_DIR / "dataset"
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

try:
    from backend.cold_clear import cold_clear_adapter
except Exception:
    cold_clear_adapter = None

try:
    from backend import policy_v2_adapter
except Exception:
    policy_v2_adapter = None

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")

try:
    from flask_socketio import SocketIO, emit
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")
except Exception:
    socketio = None


@app.get("/")
def index():
    return send_from_directory(GAME_PAGE_DIR, "index.html")


@app.get("/api/health")
def health():
    cold_clear = cold_clear_adapter.status() if cold_clear_adapter else {"available": False, "error": "backend/cold_clear/cold_clear_adapter.py not found"}
    policy_v2 = policy_v2_adapter.status() if policy_v2_adapter else {"available": False, "error": "backend/policy_v2_adapter.py not found"}
    return jsonify({
        "ok": True,
        "backend": "flask",
        "socketio": socketio is not None,
        "ai_ready": bool(cold_clear.get("available")),
        "cold_clear": cold_clear,
        "policy_v2": policy_v2,
        "message": "Backend is running."
    })


@app.post("/api/ai/decide")
def ai_decide():
    data = request.get_json(silent=True) or {}
    kind = data.get("kind", "cold-clear")
    snapshot = data.get("snapshot") or data
    if kind == "policy-v2":
        if policy_v2_adapter is None:
            return jsonify({"ok": False, "error": "backend/policy_v2_adapter.py not found"}), 500
        try:
            return jsonify(policy_v2_adapter.decide(snapshot))
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Policy v2 adapter error: {exc}"}), 500

    if kind != "cold-clear":
        return jsonify({"ok": False, "error": f"Unsupported backend AI kind: {kind}"}), 400
    if cold_clear_adapter is None:
        return jsonify({"ok": False, "error": "backend/cold_clear/cold_clear_adapter.py not found"}), 500
    try:
        return jsonify(cold_clear_adapter.decide(snapshot))
    except FileNotFoundError as exc:
        return jsonify({
            "ok": False,
            "error": str(exc),
            "hint": "Install Rust, then run: cd cold-clear-master && cargo build --release -p c-api"
        }), 503
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Cold Clear adapter error: {exc}"}), 500


@app.post("/api/save_training_match")
def save_training_match():
    data = request.get_json(silent=True) or {}
    replay = data.get("replay") or {}
    dataset_steps = data.get("dataset_steps") or []
    meta = replay.get("meta") or {}
    match_id = str(meta.get("id") or uuid.uuid4())
    if not SAFE_ID_RE.match(match_id):
        return jsonify({"ok": False, "error": "Invalid replay id."}), 400
    if replay.get("format") != "headtris-replay-dataset":
        return jsonify({"ok": False, "error": "Unsupported replay format."}), 400
    if not isinstance(dataset_steps, list):
        return jsonify({"ok": False, "error": "dataset_steps must be a list."}), 400

    REPLAYS_DIR.mkdir(exist_ok=True)
    DATASET_DIR.mkdir(exist_ok=True)

    replay_path = REPLAYS_DIR / f"{match_id}.htrm"
    dataset_path = DATASET_DIR / f"{match_id}.jsonl"

    replay_path.write_text(
        json.dumps(replay, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8"
    )
    dataset_path.write_text(
        "\n".join(json.dumps(step, ensure_ascii=False, separators=(",", ":")) for step in dataset_steps) + ("\n" if dataset_steps else ""),
        encoding="utf-8"
    )

    return jsonify({
        "ok": True,
        "id": match_id,
        "replay_path": str(replay_path.relative_to(OUTPUT_DIR)),
        "dataset_path": str(dataset_path.relative_to(OUTPUT_DIR)),
        "steps": len(dataset_steps),
    })


if socketio:
    @socketio.on("connect")
    def on_connect():
        emit("backend_status", {"ok": True, "message": "Socket.IO connected"})

    @socketio.on("ai_decide")
    def on_ai_decide(data):
        emit("ai_decision", {"ok": False, "error": "AI socket adapter is not implemented yet."})


def main():
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    print(f"Open: http://{host}:{port}")
    if socketio:
        socketio.run(app, host=host, port=port, debug=debug, allow_unsafe_werkzeug=True)
    else:
        app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
