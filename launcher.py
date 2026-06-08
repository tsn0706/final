from __future__ import annotations

import socket
import threading
import webbrowser
import os

from app import app, socketio


HOST = "127.0.0.1"
PREFERRED_PORTS = (5000, 5001)


def port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex((host, port)) != 0


def choose_port() -> int | None:
    for port in PREFERRED_PORTS:
        if port_available(HOST, port):
            return port
    return None


def open_browser(port: int) -> None:
    webbrowser.open(f"http://{HOST}:{port}")


def main() -> int:
    port = choose_port()
    if port is None:
        print("Ports 5000 and 5001 are already in use. Close the other server and try again.")
        input("Press Enter to exit...")
        return 1

    url = f"http://{HOST}:{port}"
    if port != 5000:
        print("Port 5000 is in use; using 5001 instead.")
    print(f"Open: {url}")
    if os.getenv("HEADTRIS_NO_BROWSER") != "1":
        threading.Timer(1.0, open_browser, args=(port,)).start()

    if socketio:
        socketio.run(app, host=HOST, port=port, debug=False, allow_unsafe_werkzeug=True)
    else:
        app.run(host=HOST, port=port, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
