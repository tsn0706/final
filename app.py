from __future__ import annotations

import json
import os
import re
import sys
import traceback
import uuid
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
FRONTEND_DIR = BASE_DIR / "frontend"
GAME_PAGE_DIR = FRONTEND_DIR / "pages" / "game"
OUTPUT_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else BASE_DIR
REPLAYS_DIR = OUTPUT_DIR / "replays"
DATASET_DIR = OUTPUT_DIR / "dataset"
LOGS_DIR = OUTPUT_DIR / "logs"
POLICY_V3_FAILURE_LOG = LOGS_DIR / "policy_v3_failures.jsonl"
V3_BAD_DECISIONS_LOG = LOGS_DIR / "v3_bad_decisions.jsonl"
V3_DECISION_PATHS_LOG = LOGS_DIR / "v3_decision_paths.jsonl"
V3_RECENT_DECISIONS_LOG = LOGS_DIR / "v3_recent_decisions.jsonl"
DECISION_RING_BUFFER_SIZE = 1000
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

try:
    from backend.cold_clear import cold_clear_adapter
except Exception:
    cold_clear_adapter = None

try:
    from backend import policy_v2_adapter
except Exception:
    policy_v2_adapter = None

try:
    from backend import policy_v3_adapter
except Exception:
    policy_v3_adapter = None

try:
    from backend import policy_v4_adapter
except Exception:
    policy_v4_adapter = None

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
    policy_v3 = policy_v3_adapter.status() if policy_v3_adapter else {"available": False, "error": "backend/policy_v3_adapter.py not found"}
    policy_v4 = policy_v4_adapter.status() if policy_v4_adapter else {"available": False, "error": "backend/policy_v4_adapter.py not found"}
    return jsonify({
        "ok": True,
        "backend": "flask",
        "socketio": socketio is not None,
        "ai_ready": bool(cold_clear.get("available")),
        "cold_clear": cold_clear,
        "policy_v2": policy_v2,
        "policy_v3": policy_v3,
        "policy_v4": policy_v4,
        "message": "Backend is running."
    })


def ai_debug_enabled(data):
    if os.getenv("HEADTRIS_DEBUG_AI_MOVES", "0") == "1" or os.getenv("HEADTRIS_DEBUG_AI", "0") == "1":
        return True
    debug = data.get("debug")
    if isinstance(debug, dict) and debug.get("aiMoves") is True:
        return True
    headtris = data.get("headtris")
    if isinstance(headtris, dict):
        headtris_debug = headtris.get("debug")
        if isinstance(headtris_debug, dict) and headtris_debug.get("aiMoves") is True:
            return True
    return False


def v3_capture_enabled(data):
    if os.getenv("HEADTRIS_V3_CAPTURE", "0") == "1":
        return True
    debug = data.get("debug")
    if isinstance(debug, dict) and debug.get("v3Capture") is True:
        return True
    headtris = data.get("headtris")
    if isinstance(headtris, dict):
        headtris_debug = headtris.get("debug")
        if isinstance(headtris_debug, dict) and headtris_debug.get("v3Capture") is True:
            return True
    return False


def v3_decision_capture_enabled(data):
    if os.getenv("HEADTRIS_V3_DECISION_CAPTURE", "0") == "1":
        return True
    debug = data.get("debug")
    if isinstance(debug, dict) and debug.get("v3DecisionCapture") is True:
        return True
    headtris = data.get("headtris")
    if isinstance(headtris, dict):
        headtris_debug = headtris.get("debug")
        if isinstance(headtris_debug, dict) and headtris_debug.get("v3DecisionCapture") is True:
            return True
    return False


def append_jsonl(path: Path, data: dict) -> None:
    LOGS_DIR.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


def append_ring_jsonl(path: Path, data: dict, max_lines: int = DECISION_RING_BUFFER_SIZE) -> None:
    LOGS_DIR.mkdir(exist_ok=True)
    lines = []
    if path.exists():
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines.append(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


@app.post("/api/ai/decide")
def ai_decide():
    data = request.get_json(silent=True) or {}
    requested_ai = data.get("ai")
    kind = data.get("kind") or requested_ai or "cold-clear"
    if kind == "policy-v3-api":
        kind = "policy-v3"
    if kind == "policy-v4-api":
        kind = "policy-v4"
    snapshot = data.get("snapshot") or data
    debug_ai = ai_debug_enabled(data)
    v3_capture = v3_capture_enabled(data)
    v3_decision_capture = v3_decision_capture_enabled(data)
    if kind == "policy-v2":
        if policy_v2_adapter is None:
            return jsonify({"ok": False, "error": "backend/policy_v2_adapter.py not found"}), 500
        try:
            return jsonify(policy_v2_adapter.decide(snapshot))
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"ok": False, "error": f"Policy v2 adapter error: {exc}"}), 500

    if kind in {"policy-v3", "policy-v3-api"}:
        if policy_v3_adapter is None:
            return jsonify({"ok": False, "error": "backend/policy_v3_adapter.py not found"}), 500
        try:
            return jsonify(policy_v3_adapter.decide(
                snapshot,
                debug=debug_ai,
                v3_capture=v3_capture,
                v3_decision_capture=v3_decision_capture,
            ))
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"ok": False, "error": f"Policy v3 adapter error: {exc}"}), 500

    if kind == "policy-v4":
        if policy_v4_adapter is None:
            return jsonify({"ok": False, "error": "backend/policy_v4_adapter.py not found"}), 500
        try:
            return jsonify(policy_v4_adapter.decide(snapshot, debug=debug_ai))
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"ok": False, "error": f"Policy v4 adapter error: {exc}"}), 500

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
        traceback.print_exc()
        return jsonify({"ok": False, "error": f"Cold Clear adapter error: {exc}"}), 500


@app.post("/api/debug/policy_failure")
def debug_policy_failure():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "Expected JSON object."}), 400
    append_jsonl(POLICY_V3_FAILURE_LOG, data)
    return jsonify({
        "ok": True,
        "path": str(POLICY_V3_FAILURE_LOG.relative_to(OUTPUT_DIR)),
    })


@app.post("/api/debug/policy_v3_path")
def debug_policy_v3_path():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "Expected JSON object."}), 400
    append_jsonl(V3_DECISION_PATHS_LOG, data)
    return jsonify({
        "ok": True,
        "path": str(V3_DECISION_PATHS_LOG.relative_to(OUTPUT_DIR)),
    })


@app.post("/api/debug/policy_v3_decision")
def debug_policy_v3_decision():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "Expected JSON object."}), 400
    append_ring_jsonl(V3_RECENT_DECISIONS_LOG, data)
    return jsonify({
        "ok": True,
        "path": str(V3_RECENT_DECISIONS_LOG.relative_to(OUTPUT_DIR)),
        "max_lines": DECISION_RING_BUFFER_SIZE,
    })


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
