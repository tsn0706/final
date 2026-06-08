from __future__ import annotations

import os
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent

try:
    import cold_clear_adapter
except Exception:
    cold_clear_adapter = None

app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")

try:
    from flask_socketio import SocketIO, emit
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")
except Exception:
    socketio = None


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/api/health")
def health():
    cold_clear = cold_clear_adapter.status() if cold_clear_adapter else {"available": False, "error": "cold_clear_adapter.py not found"}
    return jsonify({
        "ok": True,
        "backend": "flask",
        "socketio": socketio is not None,
        "ai_ready": bool(cold_clear.get("available")),
        "cold_clear": cold_clear,
        "message": "Backend is running."
    })


@app.post("/api/ai/decide")
def ai_decide():
    data = request.get_json(silent=True) or {}
    kind = data.get("kind", "cold-clear")
    snapshot = data.get("snapshot") or data
    if kind != "cold-clear":
        return jsonify({"ok": False, "error": f"Unsupported backend AI kind: {kind}"}), 400
    if cold_clear_adapter is None:
        return jsonify({"ok": False, "error": "cold_clear_adapter.py not found"}), 500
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
