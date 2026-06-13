from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.evaluate_policy_v2 import load_model
from tools.policy_v2_features import X_MIN, dataset_paths, iter_steps, step_to_sample


DEFAULT_DATASET_DIR = ROOT / "dataset"
DEFAULT_MODEL = ROOT / "models" / "policy_v2_imitation.pt"
DEFAULT_OUT_DIR = ROOT / "reports" / "benchmarks"
W = 10
H = 40
SPAWN_Y = 20
V2_TOTAL_ACTION_SPACE = 2 * 4 * 16

SHAPES = {
    "I": [
        [(0, 1), (1, 1), (2, 1), (3, 1)],
        [(2, 0), (2, 1), (2, 2), (2, 3)],
        [(0, 2), (1, 2), (2, 2), (3, 2)],
        [(1, 0), (1, 1), (1, 2), (1, 3)],
    ],
    "O": [[(1, 0), (2, 0), (1, 1), (2, 1)]] * 4,
    "T": [
        [(1, 0), (0, 1), (1, 1), (2, 1)],
        [(1, 0), (1, 1), (2, 1), (1, 2)],
        [(0, 1), (1, 1), (2, 1), (1, 2)],
        [(1, 0), (0, 1), (1, 1), (1, 2)],
    ],
    "S": [
        [(1, 0), (2, 0), (0, 1), (1, 1)],
        [(1, 0), (1, 1), (2, 1), (2, 2)],
        [(1, 1), (2, 1), (0, 2), (1, 2)],
        [(0, 0), (0, 1), (1, 1), (1, 2)],
    ],
    "Z": [
        [(0, 0), (1, 0), (1, 1), (2, 1)],
        [(2, 0), (1, 1), (2, 1), (1, 2)],
        [(0, 1), (1, 1), (1, 2), (2, 2)],
        [(1, 0), (0, 1), (1, 1), (0, 2)],
    ],
    "J": [
        [(0, 0), (0, 1), (1, 1), (2, 1)],
        [(1, 0), (2, 0), (1, 1), (1, 2)],
        [(0, 1), (1, 1), (2, 1), (2, 2)],
        [(1, 0), (1, 1), (0, 2), (1, 2)],
    ],
    "L": [
        [(2, 0), (0, 1), (1, 1), (2, 1)],
        [(1, 0), (1, 1), (1, 2), (2, 2)],
        [(0, 1), (1, 1), (2, 1), (0, 2)],
        [(0, 0), (1, 0), (1, 1), (1, 2)],
    ],
}


def shape_cells(piece: str, rot: int) -> list[tuple[int, int]]:
    raw = SHAPES[piece][rot % 4]
    box_top = 3 if piece == "I" else (1 if piece == "O" else 2)
    return [(x, box_top - y) for x, y in raw]


def blocks(piece: str, x: int, y: int, rot: int) -> list[tuple[int, int]]:
    return [(x + bx, y + by) for bx, by in shape_cells(piece, rot)]


def board_rows(board: Any) -> list[str] | None:
    if not isinstance(board, str):
        return None
    rows = board.split("/")
    if len(rows) != H or any(len(row) != W for row in rows):
        return None
    return rows


def is_valid_position(board: Any, piece: str | None, x: int, y: int, rotation: int) -> bool:
    if piece not in SHAPES:
        return False
    rows = board_rows(board)
    if rows is None:
        return False
    for bx, by in blocks(piece, x, y, rotation):
        if bx < 0 or bx >= W or by < 0 or by >= H:
            return False
        if rows[by][bx] != ".":
            return False
    return True


def grounded_legal_placements(state: dict[str, Any]) -> set[tuple[int, int, int]]:
    placements: set[tuple[int, int, int]] = set()
    board = state.get("board")
    for hold in (0, 1):
        piece = action_piece(state, bool(hold))
        if piece not in SHAPES:
            continue
        for rotation in range(4):
            for x in range(X_MIN, X_MIN + 16):
                for y in range(-3, H + 3):
                    if not is_valid_position(board, piece, x, y, rotation):
                        continue
                    if is_valid_position(board, piece, x, y - 1, rotation):
                        continue
                    placements.add((hold, rotation, x))
    return placements


def action_piece(state: dict[str, Any], hold: bool) -> str | None:
    current = state.get("current_state") or {}
    current_piece = current.get("piece") if isinstance(current, dict) else state.get("current")
    if not hold:
        return current_piece if isinstance(current_piece, str) else None
    held = state.get("hold")
    if isinstance(held, str):
        return held
    queue = state.get("queue") or []
    return queue[0] if queue and isinstance(queue[0], str) else None


def is_legal_action(state: dict[str, Any], action: dict[str, Any]) -> bool:
    placement = (int(bool(action["hold"])), int(action["rotation"]), int(action["x"]))
    return placement in grounded_legal_placements(state)


def collect_samples(dataset_input: Path, max_samples: int = 0) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for path, line_no, step in iter_steps(dataset_paths(dataset_input)):
        sample = step_to_sample(step)
        if sample is None:
            continue
        board, meta, hold, rotation, x, value = sample
        samples.append(
            {
                "source": f"{path}:{line_no}",
                "step": step,
                "board": board,
                "meta": meta,
                "labels": {
                    "hold": int(hold),
                    "rotation": int(rotation),
                    "x": int(x),
                },
                "value": float(value),
            }
        )
        if max_samples and len(samples) >= max_samples:
            break
    if not samples:
        raise SystemExit(f"No usable policy samples found in {dataset_input}")
    return samples


def fixed_test_samples(samples: list[dict[str, Any]], val_ratio: float, seed: int) -> list[dict[str, Any]]:
    if len(samples) <= 1:
        return samples
    indices = list(range(len(samples)))
    random.Random(seed).shuffle(indices)
    test_size = max(1, int(len(samples) * val_ratio))
    return [samples[index] for index in sorted(indices[-test_size:])]


@torch.no_grad()
def run_benchmark(model, samples: list[dict[str, Any]], device, batch_size: int) -> dict[str, Any]:
    total = 0
    illegal = 0
    correct_hold = 0
    correct_rotation = 0
    correct_x = 0
    correct_joint = 0
    infer_ms_total = 0.0
    legal_counts: list[int] = []
    teacher_label_found = 0
    teacher_label_missing = 0
    legal_by_source: dict[str, set[tuple[int, int, int]]] = {}

    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        boards = torch.tensor([item["board"] for item in batch], dtype=torch.float32, device=device)
        metas = torch.tensor([item["meta"] for item in batch], dtype=torch.float32, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        outputs = model(boards, metas)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms_total += (time.perf_counter() - started) * 1000

        pred_hold = outputs["hold"].argmax(dim=1).cpu().tolist()
        pred_rotation = outputs["rotation"].argmax(dim=1).cpu().tolist()
        pred_x = (outputs["x"].argmax(dim=1) + X_MIN).cpu().tolist()

        for offset, item in enumerate(batch):
            total += 1
            labels = item["labels"]
            state = item["step"]["self_state"]
            source = str(item["source"])
            legal_placements = legal_by_source.get(source)
            if legal_placements is None:
                legal_placements = grounded_legal_placements(state)
                legal_by_source[source] = legal_placements
            legal_counts.append(len(legal_placements))
            teacher_label = (labels["hold"], labels["rotation"], labels["x"] + X_MIN)
            if teacher_label in legal_placements:
                teacher_label_found += 1
            else:
                teacher_label_missing += 1
            action = {
                "hold": bool(pred_hold[offset]),
                "rotation": int(pred_rotation[offset]),
                "x": int(pred_x[offset]),
            }
            predicted_label = (int(bool(action["hold"])), int(action["rotation"]), int(action["x"]))
            if predicted_label not in legal_placements:
                illegal += 1
            hold_ok = int(pred_hold[offset]) == labels["hold"]
            rot_ok = int(pred_rotation[offset]) == labels["rotation"]
            x_ok = int(pred_x[offset]) == labels["x"] + X_MIN
            correct_hold += int(hold_ok)
            correct_rotation += int(rot_ok)
            correct_x += int(x_ok)
            correct_joint += int(hold_ok and rot_ok and x_ok)

    avg_legal = sum(legal_counts) / total if total else 0.0
    return {
        "total_decisions": total,
        "illegal_actions": illegal,
        "illegal_action_rate": illegal / total if total else 0.0,
        "placement_accuracy": correct_joint / total if total else 0.0,
        "hold_accuracy": correct_hold / total if total else 0.0,
        "rotation_accuracy": correct_rotation / total if total else 0.0,
        "x_accuracy": correct_x / total if total else 0.0,
        "inference_time_ms_total": infer_ms_total,
        "inference_time_ms_per_decision": infer_ms_total / total if total else 0.0,
        "v2_total_action_space": V2_TOTAL_ACTION_SPACE,
        "avg_legal_placements": avg_legal,
        "min_legal_placements": min(legal_counts) if legal_counts else 0,
        "max_legal_placements": max(legal_counts) if legal_counts else 0,
        "avg_action_efficiency": avg_legal / V2_TOTAL_ACTION_SPACE if total else 0.0,
        "avg_invalid_action_space_rate": 1.0 - (avg_legal / V2_TOTAL_ACTION_SPACE) if total else 0.0,
        "teacher_label_found_count": teacher_label_found,
        "teacher_label_missing_count": teacher_label_missing,
        "teacher_label_missing_rate": teacher_label_missing / total if total else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Headtris policy checkpoints on a fixed test split.")
    parser.add_argument("--policy", default="policy_v2", choices=["policy_v2"])
    parser.add_argument("--data", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    device = torch.device(args.device)
    model, _ = load_model(Path(args.model), device)
    all_samples = collect_samples(Path(args.data), max_samples=args.max_samples)
    test_samples = fixed_test_samples(all_samples, val_ratio=args.val_ratio, seed=args.seed)
    metrics = run_benchmark(model, test_samples, device=device, batch_size=max(1, args.batch_size))

    result = {
        "policy": args.policy,
        "model": str(Path(args.model)),
        "data": str(Path(args.data)),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "split": {
            "type": "fixed_validation_split",
            "seed": args.seed,
            "val_ratio": args.val_ratio,
            "source_samples": len(all_samples),
            "test_samples": len(test_samples),
        },
        **metrics,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "benchmark_policy_v2.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
