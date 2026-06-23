from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.model_policy_v3 import HeadtrisPolicyV3PlacementNet
from tools.policy_v2_features import META_DIM, board_channels, build_meta
from tools.policy_v3_features import FEATURE_INDEX, PLACEMENT_FEATURE_DIM, build_placement_features
from tools.policy_v3_placements import (
    enumerate_grounded_placements,
    match_expected_cells,
    normalize_cells,
    reachable_grounded_placements,
)


DEFAULT_MODEL = ROOT / "models" / "policy_v3_full_e20.pt"
V3_BAD_DECISIONS_LOG = ROOT / "logs" / "v3_bad_decisions.jsonl"
V3_RECENT_DECISIONS_LOG = ROOT / "logs" / "v3_recent_decisions.jsonl"
DECISION_RING_BUFFER_SIZE = 1000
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
            if cell is None or cell is False or cell == "" or cell == ".":
                chars.append(".")
            elif isinstance(cell, str) and cell in PIECES:
                chars.append(cell)
            else:
                chars.append("G" if cell == "G" else str(cell)[0])
        rows.append("".join(chars))
    return "/".join(rows)


def normalize_state(state: dict[str, Any]) -> dict[str, Any]:
    current = state.get("current")
    current_state = state.get("current_state")
    if isinstance(current, dict):
        current_state = current
        current_piece = current.get("piece")
    else:
        current_piece = current or (current_state.get("piece") if isinstance(current_state, dict) else None)
    return {
        "board": encode_board(state.get("board")),
        "current": current_piece,
        "current_state": current_state if isinstance(current_state, dict) else {"piece": current_piece},
        "hold": state.get("hold"),
        "queue": state.get("queue") or state.get("nextQueue") or [],
        "combo": state.get("combo", 0),
        "b2b": state.get("b2b", False),
        "can_hold": state.get("can_hold", state.get("canHold", True)),
        "pending_garbage": state.get("pending_garbage", state.get("pendingGarbage", 0)),
        "pending_garbage_queue": state.get("pending_garbage_queue", state.get("pendingGarbageQueue", [])),
        "dead": bool(state.get("dead")),
    }


def checkpoint_max_placements(checkpoint: dict[str, Any]) -> int:
    cache_meta = checkpoint.get("cache_meta") or {}
    config = checkpoint.get("config") or {}
    return int(cache_meta.get("max_placements") or config.get("max_placements") or 96)


def load_model(path: str | Path = DEFAULT_MODEL, device: str | torch.device = "cpu"):
    device = torch.device(device)
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get("config") or {}
    cache_meta = checkpoint.get("cache_meta") or {}
    board_shape = cache_meta.get("board_shape") or [int(config.get("board_channels", 10)), 40, 10]
    meta_shape = cache_meta.get("meta_shape") or [int(config.get("meta_dim", META_DIM))]
    model = HeadtrisPolicyV3PlacementNet(
        board_channels=int(config.get("board_channels", board_shape[0])),
        meta_dim=int(config.get("meta_dim", meta_shape[0])),
        placement_dim=int(config.get("placement_dim", cache_meta.get("placement_feature_dim", PLACEMENT_FEATURE_DIM))),
        dropout=float(config.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@lru_cache(maxsize=4)
def cached_model(path: str, device: str):
    return load_model(path, device=device)


def state_to_base_tensors(state: dict[str, Any], device: torch.device):
    normalized = normalize_state(state)
    board = board_channels(normalized.get("board"))
    meta = build_meta(normalized)
    if board is None or meta is None:
        raise ValueError("State cannot be converted to Policy V3 board/meta tensors.")
    board_tensor = torch.tensor(board, dtype=torch.float32, device=device).unsqueeze(0)
    meta_tensor = torch.tensor(meta, dtype=torch.float32, device=device).unsqueeze(0)
    return board_tensor, meta_tensor, normalized


def build_candidate_tensors(
    state: dict[str, Any],
    candidates: list[dict[str, Any]],
    max_placements: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(candidates) > max_placements:
        raise ValueError(f"candidate_count {len(candidates)} exceeds max_placements {max_placements}")
    placements = np.zeros((max_placements, PLACEMENT_FEATURE_DIM), dtype=np.float32)
    masks = np.zeros((max_placements,), dtype=np.uint8)
    for index, candidate in enumerate(candidates):
        placements[index] = build_placement_features(state, candidate)
        masks[index] = 1
    placement_tensor = torch.tensor(placements, dtype=torch.float32, device=device).unsqueeze(0)
    mask_tensor = torch.tensor(masks, dtype=torch.bool, device=device).unsqueeze(0)
    return placement_tensor, mask_tensor


def candidate_feature_rows(state: dict[str, Any], candidates: list[dict[str, Any]]) -> np.ndarray:
    return np.stack([build_placement_features(state, candidate) for candidate in candidates]).astype(np.float32)


def tensors_from_feature_rows(
    feature_rows: np.ndarray,
    max_placements: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if feature_rows.shape[0] > max_placements:
        raise ValueError(f"candidate_count {feature_rows.shape[0]} exceeds max_placements {max_placements}")
    placements = np.zeros((max_placements, PLACEMENT_FEATURE_DIM), dtype=np.float32)
    masks = np.zeros((max_placements,), dtype=np.uint8)
    placements[: feature_rows.shape[0]] = feature_rows
    masks[: feature_rows.shape[0]] = 1
    placement_tensor = torch.tensor(placements, dtype=torch.float32, device=device).unsqueeze(0)
    mask_tensor = torch.tensor(masks, dtype=torch.bool, device=device).unsqueeze(0)
    return placement_tensor, mask_tensor


def action_from_candidate(candidate: dict[str, Any], score: float) -> dict[str, Any]:
    cells = [[int(x), int(y)] for x, y in candidate.get("cells") or []]
    reachable_path = list(candidate.get("reachable_path") or [])
    return {
        "hold": bool(candidate.get("hold")),
        "piece": candidate.get("piece"),
        "rotation": int(candidate.get("rotation")),
        "x": int(candidate.get("x")),
        "y": int(candidate.get("y")),
        "cells": cells,
        "expectedCells": cells,
        "score": float(score),
        "source": "policy-v3",
        "reachable_path": reachable_path,
        "reachable_path_length": len(reachable_path),
        "reachable_path_last_state": candidate.get("reachable_path_last_state"),
    }


def board_text(state: dict[str, Any]) -> str | None:
    board = state.get("board")
    if isinstance(board, str):
        return board
    return encode_board(board)


def feature_summary(features: np.ndarray | list[float]) -> dict[str, Any]:
    arr = np.asarray(features, dtype=np.float32)
    lines = int(np.argmax(arr[0:5])) if arr.shape[0] >= 5 else 0
    return {
        "lines_cleared": lines,
        "tspin_mini": float(arr[FEATURE_INDEX["tspin_mini"]]),
        "tspin_full": float(arr[FEATURE_INDEX["tspin_full"]]),
        "attack_sent_after_table": float(arr[FEATURE_INDEX["attack_sent_after_table"]]),
        "raw": [float(x) for x in arr.tolist()],
    }


def placement_summary(candidate: dict[str, Any], score: float | None = None) -> dict[str, Any]:
    out = {
        "hold": bool(candidate.get("hold")),
        "piece": candidate.get("piece"),
        "rotation": int(candidate.get("rotation")),
        "x": int(candidate.get("x")),
        "y": int(candidate.get("y")),
        "cells": [[int(x), int(y)] for x, y in candidate.get("cells") or []],
    }
    if score is not None:
        out["score"] = float(score)
    if "reachable_path" in candidate:
        out["reachable_path_length"] = len(candidate.get("reachable_path") or [])
        out["reachable_path_last_state"] = candidate.get("reachable_path_last_state")
    return out


def candidate_with_features(candidate: dict[str, Any], features: np.ndarray, score: float | None = None) -> dict[str, Any]:
    return {
        "placement": placement_summary(candidate, score=score),
        "features": feature_summary(features),
    }


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def append_ring_jsonl(path: Path, payload: dict[str, Any], max_lines: int = DECISION_RING_BUFFER_SIZE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[str] = []
    if path.exists():
        existing = path.read_text(encoding="utf-8", errors="replace").splitlines()
    existing.append(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    if len(existing) > max_lines:
        existing = existing[-max_lines:]
    path.write_text("\n".join(existing) + ("\n" if existing else ""), encoding="utf-8")


def analyze_bad_decision(
    *,
    state: dict[str, Any],
    candidates: list[dict[str, Any]],
    feature_rows: np.ndarray,
    scores: np.ndarray,
    selected_index: int,
    grounded_candidate_count: int,
    reachable_candidate_count: int,
    model_path: str | Path,
) -> dict[str, Any]:
    selected_features = feature_rows[selected_index]
    selected_summary = feature_summary(selected_features)
    selected_attack = selected_summary["attack_sent_after_table"]
    selected_lines = selected_summary["lines_cleared"]
    selected_high_tspin = (
        (selected_summary["tspin_full"] > 0 or selected_summary["tspin_mini"] > 0)
        and selected_attack >= 4
    )

    attack_idx = FEATURE_INDEX["attack_sent_after_table"]
    quad_idx = FEATURE_INDEX["lines_cleared_quad"]
    tspin_full_idx = FEATURE_INDEX["tspin_full"]
    tspin_mini_idx = FEATURE_INDEX["tspin_mini"]

    best_attack_index = int(np.argmax(feature_rows[:, attack_idx]))
    quad_indices = np.where(feature_rows[:, quad_idx] > 0.5)[0]
    tspin_indices = np.where(((feature_rows[:, tspin_full_idx] > 0.5) | (feature_rows[:, tspin_mini_idx] > 0.5)) & (feature_rows[:, attack_idx] >= 4))[0]
    best_quad_index = int(quad_indices[np.argmax(scores[quad_indices])]) if quad_indices.size else None
    best_tspin_index = int(tspin_indices[np.argmax(feature_rows[tspin_indices, attack_idx])]) if tspin_indices.size else None
    best_attack = float(feature_rows[best_attack_index, attack_idx])

    reasons: list[str] = []
    if quad_indices.size and selected_lines != 4:
        reasons.append("missed_quad")
    if tspin_indices.size and not selected_high_tspin:
        reasons.append("missed_tspin")
    if best_attack - float(selected_attack) >= 4:
        reasons.append("low_attack_choice")

    if not reasons:
        return {"reasons": []}

    top_indices = np.argsort(scores)[::-1][:10]
    current_state = state.get("current_state") or {}
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reasons": reasons,
        "board_before": board_text(state),
        "current_piece": state.get("current") or current_state.get("piece"),
        "hold": state.get("hold"),
        "next": list(state.get("queue") or [])[:5],
        "combo": state.get("combo"),
        "b2b": state.get("b2b"),
        "pending_garbage": state.get("pending_garbage", state.get("pendingGarbage", 0)),
        "selected": placement_summary(candidates[selected_index], score=float(scores[selected_index])),
        "selected_features": feature_summary(selected_features),
        "best_attack": placement_summary(candidates[best_attack_index], score=float(scores[best_attack_index])),
        "best_attack_features": feature_summary(feature_rows[best_attack_index]),
        "best_quad": placement_summary(candidates[best_quad_index], score=float(scores[best_quad_index])) if best_quad_index is not None else None,
        "best_quad_features": feature_summary(feature_rows[best_quad_index]) if best_quad_index is not None else None,
        "best_tspin": placement_summary(candidates[best_tspin_index], score=float(scores[best_tspin_index])) if best_tspin_index is not None else None,
        "best_tspin_features": feature_summary(feature_rows[best_tspin_index]) if best_tspin_index is not None else None,
        "top_10": [
            candidate_with_features(candidates[int(index)], feature_rows[int(index)], score=float(scores[int(index)]))
            for index in top_indices
        ],
        "grounded_candidate_count": grounded_candidate_count,
        "reachable_candidate_count": reachable_candidate_count,
        "model_checkpoint_path": str(model_path),
    }


def build_decision_capture_payload(
    *,
    state: dict[str, Any],
    candidates: list[dict[str, Any]],
    feature_rows: np.ndarray,
    scores: np.ndarray,
    selected_index: int,
    grounded_candidate_count: int,
    reachable_candidate_count: int,
    model_path: str | Path,
) -> dict[str, Any]:
    selected = candidates[selected_index]
    selected_features = feature_rows[selected_index]
    current_state = state.get("current_state") or {}
    top_indices = np.argsort(scores)[::-1][:10]
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "turn": state.get("turn", state.get("pieces_placed", state.get("piecesPlaced"))),
        "piece": selected.get("piece"),
        "current_piece": state.get("current") or current_state.get("piece"),
        "hold": state.get("hold"),
        "next": list(state.get("queue") or [])[:5],
        "combo": state.get("combo"),
        "b2b": state.get("b2b"),
        "pending_garbage": state.get("pending_garbage", state.get("pendingGarbage", 0)),
        "selected": placement_summary(selected, score=float(scores[selected_index])),
        "selected_score": float(scores[selected_index]),
        "selected_features": feature_summary(selected_features),
        "top_10": [
            candidate_with_features(candidates[int(index)], feature_rows[int(index)], score=float(scores[int(index)]))
            for index in top_indices
        ],
        "reachable_candidate_count": reachable_candidate_count,
        "grounded_candidate_count": grounded_candidate_count,
        "reachable_path": list(selected.get("reachable_path") or []),
        "reachable_path_length": len(selected.get("reachable_path") or []),
        "candidate_source": "reachable",
        "reachable_verified": True,
        "board_before": board_text(state),
        "model_checkpoint_path": str(model_path),
    }


@torch.no_grad()
def predict_single_state(
    state: dict[str, Any],
    model: HeadtrisPolicyV3PlacementNet | None = None,
    checkpoint: dict[str, Any] | None = None,
    model_path: str | Path = DEFAULT_MODEL,
    device: str | torch.device = "cpu",
    reachable_only: bool = True,
    capture_bad_decisions: bool = False,
    capture_log_path: str | Path = V3_BAD_DECISIONS_LOG,
    capture_decision: bool = False,
    decision_capture_log_path: str | Path | None = None,
) -> dict[str, Any]:
    device = torch.device(device)
    if model is None or checkpoint is None:
        model, checkpoint = cached_model(str(Path(model_path)), str(device))
    max_placements = checkpoint_max_placements(checkpoint)
    board, meta, normalized = state_to_base_tensors(state, device)
    grounded_candidates = enumerate_grounded_placements(normalized)
    reachable_candidates = reachable_grounded_placements(normalized, hold=None, include_path=True)
    candidates = reachable_candidates if reachable_only else grounded_candidates
    if not candidates:
        mode = "reachable" if reachable_only else "grounded"
        raise ValueError(f"No {mode} Policy V3 placement candidates for state.")
    feature_rows = candidate_feature_rows(normalized, candidates)
    placements, masks = tensors_from_feature_rows(feature_rows, max_placements, device)
    started = time.perf_counter()
    logits = model(board, meta, placements, masks)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_ms = (time.perf_counter() - started) * 1000.0
    best_index = int(torch.argmax(logits, dim=1).item())
    scores = logits[0, : len(candidates)].detach().float().cpu().numpy()
    action = action_from_candidate(candidates[best_index], float(logits[0, best_index].item()))
    action["candidate_index"] = best_index
    action["candidate_count"] = len(candidates)
    action["grounded_candidate_count"] = len(grounded_candidates)
    action["reachable_candidate_count"] = len(reachable_candidates)
    action["candidate_source"] = "reachable" if reachable_only else "grounded"
    action["reachable_only"] = bool(reachable_only)
    action["reachable_verified"] = bool(reachable_only and action["candidate_source"] == "reachable")
    action["inference_ms"] = inference_ms
    if capture_bad_decisions:
        capture = analyze_bad_decision(
            state=normalized,
            candidates=candidates,
            feature_rows=feature_rows,
            scores=scores,
            selected_index=best_index,
            grounded_candidate_count=len(grounded_candidates),
            reachable_candidate_count=len(reachable_candidates),
            model_path=model_path,
        )
        reasons = capture.get("reasons") or []
        action["capture_reasons"] = reasons
        if reasons:
            append_jsonl(Path(capture_log_path), capture)
    if capture_decision:
        decision_capture = build_decision_capture_payload(
            state=normalized,
            candidates=candidates,
            feature_rows=feature_rows,
            scores=scores,
            selected_index=best_index,
            grounded_candidate_count=len(grounded_candidates),
            reachable_candidate_count=len(reachable_candidates),
            model_path=model_path,
        )
        action["decision_capture"] = decision_capture
        if decision_capture_log_path is not None:
            append_ring_jsonl(Path(decision_capture_log_path), decision_capture)
    return action


def dataset_paths(dataset_input: Path) -> list[Path]:
    if dataset_input.is_file():
        return [dataset_input]
    return sorted(path for path in dataset_input.glob("*.jsonl") if path.name != "interesting.jsonl")


def iter_steps(paths: Iterable[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    yield path, line_no, json.loads(text)
                except json.JSONDecodeError:
                    continue


def usable_step(step: Any) -> bool:
    return isinstance(step, dict) and isinstance(step.get("self_state"), dict)


def sample_steps(dataset_input: Path, samples: int, seed: int) -> list[tuple[Path, int, dict[str, Any]]]:
    paths = dataset_paths(dataset_input)
    if not paths:
        raise SystemExit(f"No dataset .jsonl files found in {dataset_input}")
    rng = random.Random(seed)
    reservoir: list[tuple[Path, int, dict[str, Any]]] = []
    usable_seen = 0
    for path, line_no, step in iter_steps(paths):
        if not usable_step(step):
            continue
        usable_seen += 1
        item = (path, line_no, step)
        if len(reservoir) < samples:
            reservoir.append(item)
            continue
        replace_index = rng.randrange(usable_seen)
        if replace_index < samples:
            reservoir[replace_index] = item
    return reservoir


def smoke_infer(model_path: Path, dataset_input: Path, samples: int, seed: int, device: str, reachable_only: bool, capture_bad_decisions: bool = False) -> dict[str, Any]:
    device_obj = torch.device(device)
    model, checkpoint = load_model(model_path, device=device_obj)
    items = sample_steps(dataset_input, samples, seed)
    predictions = []
    legal_predictions = 0
    grounded_candidate_total = 0
    reachable_candidate_total = 0
    inference_total = 0.0
    reachable_teacher_matches = 0
    teacher_rows = 0
    missing_reachable_teacher_count = 0
    reachable_counts: list[int] = []
    capture_count = 0
    for path, line_no, step in items:
        state = step["self_state"]
        normalized = normalize_state(state)
        grounded_candidates = enumerate_grounded_placements(normalized)
        reachable_candidates = reachable_grounded_placements(normalized, hold=None, include_path=True)
        prediction = predict_single_state(
            state,
            model=model,
            checkpoint=checkpoint,
            model_path=model_path,
            device=device_obj,
            reachable_only=reachable_only,
            capture_bad_decisions=capture_bad_decisions,
        )
        if prediction.get("capture_reasons"):
            capture_count += 1
        candidates = reachable_candidates if reachable_only else grounded_candidates
        legal = any(normalize_cells(candidate.get("cells")) == normalize_cells(prediction.get("cells")) for candidate in candidates)
        legal_predictions += int(legal)
        grounded_candidate_total += len(grounded_candidates)
        reachable_candidate_total += len(reachable_candidates)
        reachable_counts.append(len(reachable_candidates))
        inference_total += float(prediction.get("inference_ms") or 0.0)
        action = step.get("action") or {}
        if action.get("expectedCells"):
            teacher_rows += 1
            if match_expected_cells(reachable_candidates, action.get("expectedCells")) is None:
                missing_reachable_teacher_count += 1
            else:
                reachable_teacher_matches += 1
        if len(predictions) < 5:
            predictions.append({"source_row": f"{path}:{line_no}", "legal": legal, "prediction": prediction})
    count = len(items)
    return {
        "model": str(model_path),
        "dataset": str(dataset_input),
        "samples": count,
        "reachable_only": reachable_only,
        "legal_prediction_count": legal_predictions,
        "legal_prediction_rate": legal_predictions / count if count else 0.0,
        "avg_grounded_candidates": grounded_candidate_total / count if count else 0.0,
        "avg_reachable_candidates": reachable_candidate_total / count if count else 0.0,
        "min_reachable_candidates": min(reachable_counts) if reachable_counts else 0,
        "max_reachable_candidates": max(reachable_counts) if reachable_counts else 0,
        "teacher_rows": teacher_rows,
        "reachable_teacher_matches": reachable_teacher_matches,
        "reachable_teacher_match_rate": reachable_teacher_matches / teacher_rows if teacher_rows else 0.0,
        "missing_reachable_teacher_count": missing_reachable_teacher_count,
        "capture_bad_decisions": capture_bad_decisions,
        "captured_bad_decision_count": capture_count,
        "capture_log_path": str(V3_BAD_DECISIONS_LOG) if capture_bad_decisions else None,
        "avg_inference_ms": inference_total / count if count else 0.0,
        "prediction_examples": predictions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline Policy V3 placement inference on dataset self_state samples.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--data", default="dataset")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reachable-only", action="store_true", help="Use SRS+ reachable placements only. This is the live inference default.")
    parser.add_argument("--grounded-only", action="store_true", help="Debug only: use old grounded placement enumeration.")
    parser.add_argument("--capture-bad-decisions", action="store_true", help="Analyze and log missed high-value Policy V3 decisions.")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    reachable_only = not args.grounded_only
    result = smoke_infer(Path(args.model), Path(args.data), max(1, args.samples), args.seed, args.device, reachable_only, args.capture_bad_decisions)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["legal_prediction_count"] == result["samples"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
