#!/usr/bin/env python
"""Browserless live smoke for Policy V3 frontend/API wiring.

This script intentionally does not automate or claim visual UI verification.
It only checks that Flask is reachable, the smoke URL serves HTML, and
`/api/ai/decide` accepts a Policy V3 request for a real sample snapshot.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "http://127.0.0.1:5000"
DEFAULT_SMOKE_PATH = "/?p1=policy-v3-api&p2=cold-clear-api&visible=1&stepDelayMs=500"


def request_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 20.0) -> tuple[int, dict[str, Any]]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as res:
        body = res.read().decode("utf-8", errors="replace")
        return res.status, json.loads(body or "{}")


def request_text(url: str, timeout: float = 20.0) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"Accept": "text/html,application/xhtml+xml"})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return res.status, res.read().decode("utf-8", errors="replace")


def health_ok(base_url: str, timeout: float = 3.0) -> bool:
    try:
        status, data = request_json(f"{base_url}/api/health", timeout=timeout)
        return status == 200 and bool(data.get("ok"))
    except Exception:
        return False


def start_flask(python: Path, app: Path) -> subprocess.Popen[str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    return subprocess.Popen(
        [str(python), str(app)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def wait_for_health(base_url: str, seconds: float) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if health_ok(base_url):
            return True
        time.sleep(0.5)
    return False


def first_sample_snapshot(data_dir: Path) -> dict[str, Any]:
    for path in sorted(data_dir.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                state = row.get("self_state")
                if state and not state.get("dead"):
                    return state
    raise RuntimeError(f"No usable self_state sample found under {data_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Browserless Policy V3 live smoke.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--smoke-path", default=DEFAULT_SMOKE_PATH)
    parser.add_argument("--data", default="dataset")
    parser.add_argument("--python", default=str(ROOT / ".venv" / "Scripts" / "python.exe"))
    parser.add_argument("--app", default=str(ROOT / "app.py"))
    parser.add_argument("--no-start", action="store_true", help="Only connect to an already-running Flask server.")
    parser.add_argument("--startup-timeout", type=float, default=30.0)
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    smoke_url = base_url + args.smoke_path
    python = Path(args.python)
    app = Path(args.app)
    data_dir = (ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    process: subprocess.Popen[str] | None = None
    started_server = False

    try:
      if health_ok(base_url):
          server_mode = "connected"
      else:
          if args.no_start:
              raise RuntimeError(f"Flask is not reachable at {base_url}")
          if not python.exists():
              raise RuntimeError(f"Python not found: {python}")
          if not app.exists():
              raise RuntimeError(f"app.py not found: {app}")
          process = start_flask(python, app)
          started_server = True
          server_mode = "started"
          if not wait_for_health(base_url, args.startup_timeout):
              raise RuntimeError(f"Flask did not become healthy within {args.startup_timeout:.1f}s")

      health_status, health = request_json(f"{base_url}/api/health")
      smoke_status, smoke_html = request_text(smoke_url)
      snapshot = first_sample_snapshot(data_dir)
      decide_status, decide = request_json(
          f"{base_url}/api/ai/decide",
          method="POST",
          payload={"kind": "policy-v3", "snapshot": snapshot},
          timeout=60.0,
      )

      result = {
          "ok": bool(
              health_status == 200
              and health.get("ok")
              and smoke_status == 200
              and decide_status == 200
              and decide.get("ok")
              and decide.get("source") == "policy-v3"
          ),
          "server_mode": server_mode,
          "started_server": started_server,
          "base_url": base_url,
          "health": {
              "status": health_status,
              "ok": health.get("ok"),
              "policy_v3": health.get("policy_v3"),
          },
          "smoke_url": {
              "url": smoke_url,
              "status": smoke_status,
              "content_length": len(smoke_html),
              "has_main_script": "js/main.js" in smoke_html,
          },
          "policy_v3_decide": {
              "status": decide_status,
              "ok": decide.get("ok"),
              "source": decide.get("source"),
              "piece": decide.get("piece"),
              "hold": decide.get("hold"),
              "rotation": decide.get("rotation"),
              "x": decide.get("x"),
              "y": decide.get("y"),
              "candidate_index": decide.get("candidate_index"),
              "candidate_count": decide.get("candidate_count"),
              "has_expectedCells": bool(decide.get("expectedCells")),
              "has_cells": bool(decide.get("cells")),
          },
          "visual_ui_observed": False,
      }
      print(json.dumps(result, indent=2, ensure_ascii=False))
      return 0 if result["ok"] else 1
    except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, json.JSONDecodeError) as exc:
      print(json.dumps({"ok": False, "error": str(exc), "visual_ui_observed": False}, indent=2, ensure_ascii=False))
      return 1
    finally:
      if process is not None:
          process.terminate()
          try:
              process.wait(timeout=5)
          except subprocess.TimeoutExpired:
              process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
