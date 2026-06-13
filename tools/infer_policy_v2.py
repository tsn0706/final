from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.model_policy_v2 import HeadtrisPolicyValueNetV2
from tools.policy_v2_features import META_DIM, X_CLASSES, X_MIN, board_channels, build_meta


DEFAULT_MODEL = ROOT / "models" / "policy_v2_imitation.pt"
PIECES = set("IOTSZJLG")


def encode_board(board: Any) -> str | None:
    if isinstance(board, str):
        return board
    if not isinstance(board, list) or len(board) != 40:
        return None
    rows: list[str] = []
    for row in board:
        if not isinstance(row, list) or len(row) != 10:
            return None
        chars = []
        for cell in row:
            if cell is None or cell is False or cell == "":
                chars.append(".")
            elif isinstance(cell, str) and cell in PIECES:
                chars.append(cell)
            else:
                chars.append("G" if cell == "G" else str(cell)[0])
        rows.append("".join(chars))
    return "/".join(rows)


def normalize_state(state: dict[str, Any]) -> dict[str, Any]:
    current = state.get("current")
    current_piece = current.get("piece") if isinstance(current, dict) else state.get("current")
    normalized = {
        "board": encode_board(state.get("board")),
        "current": current_piece,
        "current_state": current if isinstance(current, dict) else state.get("current_state"),
        "hold": state.get("hold"),
        "queue": state.get("queue") or [],
        "combo": state.get("combo", 0),
        "b2b": state.get("b2b", False),
        "pending_garbage": state.get("pending_garbage", state.get("pendingGarbage", 0)),
        "pending_garbage_queue": state.get("pending_garbage_queue", state.get("pendingGarbageQueue", [])),
        "dead": bool(state.get("dead")),
    }
    return normalized


def state_to_tensors(state: dict[str, Any], device):
    normalized = normalize_state(state)
    board = board_channels(normalized.get("board"))
    meta = build_meta(normalized)
    if board is None or meta is None:
        raise ValueError("State cannot be converted to policy v2 tensors.")
    board_tensor = torch.tensor(board, dtype=torch.float32, device=device).unsqueeze(0)
    meta_tensor = torch.tensor(meta, dtype=torch.float32, device=device).unsqueeze(0)
    return board_tensor, meta_tensor, normalized


def load_model(path: str | Path = DEFAULT_MODEL, device: str | torch.device = "cpu"):
    device = torch.device(device)
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get("config") or {}
    model = HeadtrisPolicyValueNetV2(
        board_channels=int(config.get("board_channels", 10)),
        meta_dim=int(config.get("meta_dim", META_DIM)),
        x_classes=int(config.get("x_classes", X_CLASSES)),
        trunk_type=str(config.get("trunk_type", "mlp")),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@lru_cache(maxsize=4)
def cached_model(path: str, device: str):
    return load_model(path, device=device)


def action_to_operations(state: dict[str, Any], action: dict[str, Any]) -> list[str]:
    operations: list[str] = []
    current = state.get("current_state") or {}
    start_x = int(current.get("x", 3)) if isinstance(current, dict) else 3
    start_rot = int(current.get("rot", 0)) if isinstance(current, dict) else 0
    if action["hold"]:
        operations.append("Hold")
        start_x = 3
        start_rot = 0

    target_rot = int(action["rotation"]) % 4
    target_x = int(action["x"])
    action["debug_start_x"] = start_x
    action["debug_start_rot"] = start_rot
    action["debug_target_x"] = target_x
    action["debug_target_rot"] = target_rot
    diff = (target_rot - start_rot) % 4
    if diff == 1:
        operations.append("CW")
    elif diff == 2:
        operations.extend(["CW", "CW"])
    elif diff == 3:
        operations.append("CCW")

    dx = target_x - start_x
    if dx < 0:
        operations.extend(["Left"] * abs(dx))
    elif dx > 0:
        operations.extend(["Right"] * dx)
    operations.append("HD")
    return operations


@torch.no_grad()
def predict_single_state(
    state: dict[str, Any],
    model: HeadtrisPolicyValueNetV2 | None = None,
    model_path: str | Path = DEFAULT_MODEL,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    device = torch.device(device)
    if model is None:
        model = cached_model(str(Path(model_path)), str(device))
    board, meta, normalized = state_to_tensors(state, device)
    outputs = model(board, meta)
    action = {
        "hold": bool(outputs["hold"].argmax(dim=1).item()),
        "rotation": int(outputs["rotation"].argmax(dim=1).item()),
        "x": int(outputs["x"].argmax(dim=1).item()) + X_MIN,
        "source": "policy-v2",
    }
    action["operations"] = action_to_operations(normalized, action)
    action["value"] = float(outputs["value"].item())
    return action


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one Headtris policy v2 inference from a JSON state file.")
    parser.add_argument("state_json", help="Path to a JSON file containing a Headtris state/snapshot.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    state = json.loads(Path(args.state_json).read_text(encoding="utf-8"))
    print(json.dumps(predict_single_state(state, model_path=args.model, device=args.device), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
