from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.infer_policy_v4 import load_model, predict_single_state


DEFAULT_POLICY_V4_MODEL = ROOT / "models" / "policy_v4_reachable_e20.pt"
POLICY_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PolicyV4Adapter:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_POLICY_V4_MODEL,
        device: str | torch.device = POLICY_DEVICE,
        selection_mode: str = "argmax",
        top_k: int = 12,
    ):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.selection_mode = selection_mode
        self.top_k = int(top_k)
        self._model = None
        self._checkpoint: dict[str, Any] | None = None

    def status(self) -> dict[str, Any]:
        return {
            "available": self.model_path.exists(),
            "model": str(self.model_path),
            "kind": "policy-v4",
            "device": str(self.device),
            "loaded": self._model is not None,
            "selection_mode": self.selection_mode,
            "top_k": self.top_k,
        }

    def load(self) -> None:
        if self._model is not None and self._checkpoint is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"Policy V4 model not found: {self.model_path}")
        self._model, self._checkpoint = load_model(self.model_path, device=self.device)

    def decide(
        self,
        snapshot: dict[str, Any],
        selection_mode: str | None = None,
        top_k: int | None = None,
        debug: bool = False,
    ) -> dict[str, Any]:
        try:
            self.load()
            mode = selection_mode or os.getenv("HEADTRIS_POLICY_V4_SELECTION_MODE") or self.selection_mode
            k = int(top_k or os.getenv("HEADTRIS_POLICY_V4_TOP_K") or self.top_k)
            action = predict_single_state(
                snapshot,
                model=self._model,
                checkpoint=self._checkpoint,
                model_path=self.model_path,
                device=self.device,
                selection_mode=mode,
                top_k=k,
                debug=debug,
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc), "source": "policy-v4"}
        return {"ok": True, **action}


_DEFAULT_ADAPTER = PolicyV4Adapter()


def status() -> dict[str, Any]:
    return _DEFAULT_ADAPTER.status()


def decide(
    snapshot: dict[str, Any],
    selection_mode: str | None = None,
    top_k: int | None = None,
    debug: bool = False,
) -> dict[str, Any]:
    return _DEFAULT_ADAPTER.decide(snapshot, selection_mode=selection_mode, top_k=top_k, debug=debug)
