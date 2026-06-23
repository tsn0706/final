from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.infer_policy_v3 import V3_RECENT_DECISIONS_LOG, load_model, predict_single_state


DEFAULT_POLICY_V3_MODEL = ROOT / "models" / "policy_v3_full_e20.pt"
POLICY_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PolicyV3Adapter:
    def __init__(self, model_path: str | Path = DEFAULT_POLICY_V3_MODEL, device: str | torch.device = POLICY_DEVICE):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self._model = None
        self._checkpoint: dict[str, Any] | None = None

    def status(self) -> dict[str, Any]:
        return {
            "available": self.model_path.exists(),
            "model": str(self.model_path),
            "kind": "policy-v3",
            "device": str(self.device),
            "loaded": self._model is not None,
        }

    def load(self) -> None:
        if self._model is not None and self._checkpoint is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"Policy V3 model not found: {self.model_path}")
        self._model, self._checkpoint = load_model(self.model_path, device=self.device)

    def decide(
        self,
        snapshot: dict[str, Any],
        debug: bool = False,
        v3_capture: bool = False,
        v3_decision_capture: bool = False,
    ) -> dict[str, Any]:
        try:
            self.load()
            capture_enabled = v3_capture or os.getenv("HEADTRIS_V3_CAPTURE", "0") == "1"
            decision_capture_enabled = v3_decision_capture or os.getenv("HEADTRIS_V3_DECISION_CAPTURE", "0") == "1"
            action = predict_single_state(
                snapshot,
                model=self._model,
                checkpoint=self._checkpoint,
                model_path=self.model_path,
                device=self.device,
                reachable_only=True,
                capture_bad_decisions=capture_enabled,
                capture_decision=decision_capture_enabled,
                decision_capture_log_path=V3_RECENT_DECISIONS_LOG if os.getenv("HEADTRIS_V3_DECISION_CAPTURE", "0") == "1" else None,
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc), "source": "policy-v3"}
        if debug:
            print(
                "[POLICY V3 BACKEND DECISION]",
                {
                    "current": snapshot.get("current"),
                    "hold": action.get("hold"),
                    "piece": action.get("piece"),
                    "rotation": action.get("rotation"),
                    "x": action.get("x"),
                    "y": action.get("y"),
                    "score": action.get("score"),
                    "candidate_index": action.get("candidate_index"),
                    "candidate_count": action.get("candidate_count"),
                },
                flush=True,
            )
        return {"ok": True, **action}


_DEFAULT_ADAPTER = PolicyV3Adapter()


def status() -> dict[str, Any]:
    return _DEFAULT_ADAPTER.status()


def decide(
    snapshot: dict[str, Any],
    debug: bool = False,
    v3_capture: bool = False,
    v3_decision_capture: bool = False,
) -> dict[str, Any]:
    return _DEFAULT_ADAPTER.decide(
        snapshot,
        debug=debug,
        v3_capture=v3_capture,
        v3_decision_capture=v3_decision_capture,
    )
