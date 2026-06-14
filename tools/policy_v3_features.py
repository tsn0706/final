from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_v3_placements import H, W, enumerate_grounded_placements


PLACEMENT_FEATURE_DIM = 19
FEATURE_INDEX = {
    "lines_cleared_none": 0,
    "lines_cleared_single": 1,
    "lines_cleared_double": 2,
    "lines_cleared_triple": 3,
    "lines_cleared_quad": 4,
    "holes_created": 5,
    "holes_removed": 6,
    "height_change": 7,
    "aggregate_height": 8,
    "bumpiness": 9,
    "well_depth": 10,
    "tspin_possible": 11,
    "tspin_mini": 12,
    "tspin_full": 13,
    "b2b_result": 14,
    "combo_continue": 15,
    "combo_bonus": 16,
    "b2b_bonus": 17,
    "attack_sent_after_table": 18,
}


def feature_index_mapping() -> dict[str, int]:
    return dict(FEATURE_INDEX)


def _board_rows(board: Any) -> list[list[str]] | None:
    if isinstance(board, str):
        rows = board.split("/")
        if len(rows) != H or any(len(row) != W for row in rows):
            return None
        return [list(row) for row in rows]

    if not isinstance(board, list) or len(board) != H:
        return None
    rows: list[list[str]] = []
    for row in board:
        if not isinstance(row, list) or len(row) != W:
            return None
        parsed: list[str] = []
        for cell in row:
            if cell is None or cell is False or cell == "" or cell == ".":
                parsed.append(".")
            elif isinstance(cell, str):
                parsed.append(cell[0])
            else:
                parsed.append("G")
        rows.append(parsed)
    return rows


def _column_heights(rows: list[list[str]]) -> list[int]:
    heights = [0] * W
    for x in range(W):
        for y in range(H - 1, -1, -1):
            if rows[y][x] != ".":
                heights[x] = y + 1
                break
    return heights


def _count_holes(rows: list[list[str]], heights: list[int] | None = None) -> int:
    if heights is None:
        heights = _column_heights(rows)
    holes = 0
    for x, height in enumerate(heights):
        for y in range(height):
            if rows[y][x] == ".":
                holes += 1
    return holes


def _bumpiness(heights: list[int]) -> int:
    return sum(abs(heights[i] - heights[i + 1]) for i in range(W - 1))


def _well_depth(heights: list[int]) -> int:
    total = 0
    for x, height in enumerate(heights):
        left = heights[x - 1] if x > 0 else H
        right = heights[x + 1] if x < W - 1 else H
        rim = min(left, right)
        if rim > height:
            total += rim - height
    return total


def _place_and_clear(rows: list[list[str]], candidate: dict[str, Any]) -> tuple[list[list[str]], int]:
    out = [row[:] for row in rows]
    piece = str(candidate.get("piece") or "G")
    for x, y in candidate.get("cells") or []:
        x_int = int(x)
        y_int = int(y)
        if 0 <= x_int < W and 0 <= y_int < H:
            out[y_int][x_int] = piece

    kept: list[list[str]] = []
    cleared = 0
    for row in out:
        if all(cell != "." for cell in row):
            cleared += 1
        else:
            kept.append(row)
    while len(kept) < H:
        kept.append(["."] * W)
    return kept[:H], cleared


def _line_clear_onehot(lines_cleared: int) -> list[float]:
    values = [0.0] * 5
    values[max(0, min(4, int(lines_cleared)))] = 1.0
    return values


def _combo_bonus(state: dict[str, Any], lines_cleared: int) -> float:
    if lines_cleared <= 0:
        return 0.0
    combo = int(state.get("combo") or 0)
    return float(max(0, combo + 1))


def _b2b_bonus(state: dict[str, Any], lines_cleared: int) -> float:
    if lines_cleared < 4:
        return 0.0
    return 1.0 if state.get("b2b") else 0.0


def _attack_estimate(state: dict[str, Any], lines_cleared: int) -> float:
    line_attack = {0: 0, 1: 0, 2: 1, 3: 2, 4: 4}.get(max(0, min(4, int(lines_cleared))), 0)
    return float(line_attack) + _combo_bonus(state, lines_cleared) + _b2b_bonus(state, lines_cleared)


def build_placement_features(state: dict[str, Any], candidate: dict[str, Any]) -> np.ndarray:
    rows = _board_rows(state.get("board"))
    if rows is None:
        raise ValueError("State board cannot be converted to V3 placement features.")

    before_heights = _column_heights(rows)
    before_holes = _count_holes(rows, before_heights)
    before_max_height = max(before_heights) if before_heights else 0

    after_rows, lines_cleared = _place_and_clear(rows, candidate)
    after_heights = _column_heights(after_rows)
    after_holes = _count_holes(after_rows, after_heights)
    after_max_height = max(after_heights) if after_heights else 0

    holes_delta = after_holes - before_holes
    height_change = after_max_height - before_max_height
    aggregate_height = sum(after_heights)
    bumpiness = _bumpiness(after_heights)
    well_depth = _well_depth(after_heights)

    # T-spin detection is intentionally disabled until Python rules match Headtris live rules.
    tspin_possible = 0.0
    tspin_mini = 0.0
    tspin_full = 0.0

    b2b_result = 1.0 if lines_cleared >= 4 and state.get("b2b") else 0.0
    combo_continue = 1.0 if lines_cleared > 0 else 0.0
    combo_bonus = _combo_bonus(state, lines_cleared)
    b2b_bonus = _b2b_bonus(state, lines_cleared)
    attack_sent_after_table = _attack_estimate(state, lines_cleared)

    features = np.array(
        [
            *_line_clear_onehot(lines_cleared),
            float(max(0, holes_delta)),
            float(max(0, -holes_delta)),
            float(height_change),
            float(aggregate_height),
            float(bumpiness),
            float(well_depth),
            tspin_possible,
            tspin_mini,
            tspin_full,
            b2b_result,
            combo_continue,
            combo_bonus,
            b2b_bonus,
            attack_sent_after_table,
        ],
        dtype=np.float32,
    )
    validate_feature_dim(features)
    return features


def validate_feature_dim(features: np.ndarray) -> None:
    if features.shape != (PLACEMENT_FEATURE_DIM,):
        raise ValueError(f"Expected placement feature shape {(PLACEMENT_FEATURE_DIM,)}, got {features.shape}")
    if features.dtype != np.float32:
        raise ValueError(f"Expected placement feature dtype float32, got {features.dtype}")


def _dataset_paths(dataset_input: Path) -> list[Path]:
    if dataset_input.is_file():
        return [dataset_input]
    return sorted(path for path in dataset_input.glob("*.jsonl") if path.name != "interesting.jsonl")


def _iter_steps(paths: Iterable[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    yield path, line_no, json.loads(text)
                except json.JSONDecodeError:
                    yield path, line_no, None


def _usable_step(step: Any) -> bool:
    return isinstance(step, dict) and isinstance(step.get("self_state"), dict)


def smoke_validate(dataset_input: Path, samples: int, seed: int) -> dict[str, Any]:
    paths = _dataset_paths(dataset_input)
    if not paths:
        raise SystemExit(f"No dataset .jsonl files found in {dataset_input}")

    rng = random.Random(seed)
    reservoir: list[tuple[Path, int, dict[str, Any]]] = []
    usable_seen = 0
    total_rows_seen = 0
    for path, line_no, step in _iter_steps(paths):
        total_rows_seen += 1
        if not _usable_step(step):
            continue
        usable_seen += 1
        item = (path, line_no, step)
        if len(reservoir) < samples:
            reservoir.append(item)
            continue
        replace_index = rng.randrange(usable_seen)
        if replace_index < samples:
            reservoir[replace_index] = item

    nan_count = 0
    inf_count = 0
    feature_rows = 0
    states_without_candidates = 0
    for _, _, step in reservoir:
        state = step["self_state"]
        candidates = enumerate_grounded_placements(state)
        if not candidates:
            states_without_candidates += 1
            continue
        for candidate in candidates:
            features = build_placement_features(state, candidate)
            nan_count += int(np.isnan(features).sum())
            inf_count += int(np.isinf(features).sum())
            feature_rows += 1

    return {
        "dataset": str(dataset_input),
        "seed": seed,
        "requested_samples": samples,
        "sampled": len(reservoir),
        "total_rows_seen": total_rows_seen,
        "usable_rows_seen": usable_seen,
        "feature_dim": PLACEMENT_FEATURE_DIM,
        "feature_rows": feature_rows,
        "states_without_candidates": states_without_candidates,
        "nan_count": nan_count,
        "inf_count": inf_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Policy V3 placement feature builder.")
    parser.add_argument("--data", default="dataset", help="Dataset directory or one .jsonl file.")
    parser.add_argument("--samples", type=int, default=1000, help="Random dataset states to validate.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--mapping", action="store_true", help="Print the feature index mapping before smoke results.")
    args = parser.parse_args()

    if args.mapping:
        print(json.dumps(feature_index_mapping(), ensure_ascii=False, indent=2))
    result = smoke_validate(Path(args.data), max(1, args.samples), args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["nan_count"] == 0 and result["inf_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
