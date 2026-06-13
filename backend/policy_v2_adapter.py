from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.infer_policy_v2 import DEFAULT_MODEL, predict_single_state


DEFAULT_POLICY_V2_MODEL = ROOT / "models" / "policy_v2_imitation.pt"
SMOKE_POLICY_V2_MODEL = ROOT / "models" / "policy_v2_smoke.pt"
POLICY_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_path() -> Path:
    if DEFAULT_POLICY_V2_MODEL.exists():
        return DEFAULT_POLICY_V2_MODEL
    return SMOKE_POLICY_V2_MODEL


def status() -> dict[str, Any]:
    path = model_path()
    return {
        "available": path.exists(),
        "model": str(path),
        "kind": "policy-v2",
        "device": str(POLICY_DEVICE),
    }


def decide(snapshot: dict[str, Any]) -> dict[str, Any]:
    path = model_path()
    if not path.exists():
        return {"ok": False, "error": f"Policy v2 model not found: {path}"}
    action = predict_single_state(snapshot, model_path=path, device=POLICY_DEVICE)
    print(
        "[POLICY V2 BACKEND DECISION]",
        {
            "current": snapshot.get("current"),
            "hold": action.get("hold"),
            "rotation": action.get("rotation"),
            "x": action.get("x"),
            "operations": action.get("operations"),
            "value": action.get("value"),
        },
        flush=True,
    )
    return {"ok": True, **action}
