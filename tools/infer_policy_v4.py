from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.evaluate_policy_v4 import load_model as load_checkpoint_model
from tools.policy_v2_features import dataset_paths, iter_steps
from tools.policy_v3_features import FEATURE_INDEX, PLACEMENT_FEATURE_DIM, build_placement_features
from tools.policy_v3_placements import match_expected_cells, reachable_grounded_placements
from tools.policy_v4_features import BOARD_HEIGHT, BOARD_WIDTH, board_channels, build_meta, board_rows
from tools.train_policy_v4 import DEFAULT_CACHE, MemmapPolicyV4Dataset, deterministic_split_indices, topk_correct


DEFAULT_MODEL = ROOT / "models" / "policy_v4_reachable_e20.pt"
PIECES = set("IOTSZJLG")
SELECTION_MODES = {"argmax", "rerank", "cc-eval-rerank"}


def policy_v4_danger_height(default: float = 16.0) -> float:
    raw = os.getenv("HEADTRIS_POLICY_V4_DANGER_HEIGHT")
    if raw is None or raw.strip() == "":
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        return float(default)
    return max(1.0, min(float(BOARD_HEIGHT), value))


def is_policy_v4_danger_height(max_height: float, default: float = 16.0) -> bool:
    return float(max_height) >= policy_v4_danger_height(default)


def _rows_as_lists(board: Any) -> list[list[str]] | None:
    rows = board_rows(board)
    if rows is None:
        return None
    return [list(row) for row in rows]


def _column_heights(rows: list[list[str]]) -> list[int]:
    heights = [0] * BOARD_WIDTH
    for x in range(BOARD_WIDTH):
        for y in range(BOARD_HEIGHT - 1, -1, -1):
            if rows[y][x] != ".":
                heights[x] = y + 1
                break
    return heights


def _count_holes(rows: list[list[str]], heights: list[int] | None = None) -> int:
    heights = heights or _column_heights(rows)
    holes = 0
    for x, height in enumerate(heights):
        for y in range(height):
            if rows[y][x] == ".":
                holes += 1
    return holes


def _covered_holes(rows: list[list[str]], heights: list[int] | None = None) -> int:
    heights = heights or _column_heights(rows)
    covered = 0
    for x, height in enumerate(heights):
        for y in range(height):
            if rows[y][x] == ".":
                covered += sum(1 for yy in range(y + 1, height) if rows[yy][x] != ".")
    return covered


def _lowest_hole_depth(rows: list[list[str]], heights: list[int] | None = None) -> int:
    heights = heights or _column_heights(rows)
    lowest_y: int | None = None
    for x, height in enumerate(heights):
        for y in range(height):
            if rows[y][x] == ".":
                lowest_y = y if lowest_y is None else min(lowest_y, y)
    if lowest_y is None:
        return 0
    return BOARD_HEIGHT - lowest_y


def _lowest_hole_access_score(rows: list[list[str]], heights: list[int] | None = None) -> float:
    heights = heights or _column_heights(rows)
    best = 0.0
    for x, height in enumerate(heights):
        for y in range(height):
            if rows[y][x] != ".":
                continue
            cover = sum(1 for yy in range(y + 1, height) if rows[yy][x] != ".")
            neighbor_gap = 0
            for nx in (x - 1, x + 1):
                if 0 <= nx < BOARD_WIDTH:
                    neighbor_gap = max(neighbor_gap, max(0, heights[nx] - y))
            score = -float(cover) + 0.15 * float(neighbor_gap)
            best = min(best, score)
    return best


def _bumpiness(heights: list[int]) -> int:
    return sum(abs(heights[i] - heights[i + 1]) for i in range(BOARD_WIDTH - 1))


def _well_depth(heights: list[int]) -> int:
    total = 0
    for x, height in enumerate(heights):
        left = heights[x - 1] if x > 0 else BOARD_HEIGHT
        right = heights[x + 1] if x < BOARD_WIDTH - 1 else BOARD_HEIGHT
        rim = min(left, right)
        if rim > height:
            total += rim - height
    return total


def _row_transitions(rows: list[list[str]]) -> int:
    transitions = 0
    for row in rows:
        prev = True
        for cell in row:
            occupied = cell != "."
            transitions += int(occupied != prev)
            prev = occupied
        transitions += int(prev is False)
    return transitions


def _column_transitions(rows: list[list[str]]) -> int:
    transitions = 0
    for x in range(BOARD_WIDTH):
        prev = True
        for y in range(BOARD_HEIGHT):
            occupied = rows[y][x] != "."
            transitions += int(occupied != prev)
            prev = occupied
        transitions += int(prev is False)
    return transitions


def _checkerboard_roughness(heights: list[int]) -> int:
    return sum(abs((heights[i] % 2) - (heights[i + 1] % 2)) for i in range(BOARD_WIDTH - 1))


def _i_dependency_count(rows: list[list[str]], heights: list[int] | None = None) -> int:
    heights = heights or _column_heights(rows)
    count = 0
    for x, height in enumerate(heights):
        left = heights[x - 1] if x > 0 else BOARD_HEIGHT
        right = heights[x + 1] if x < BOARD_WIDTH - 1 else BOARD_HEIGHT
        rim = min(left, right)
        depth = rim - height
        if depth >= 4:
            count += 1
        if depth >= 8:
            count += 1
    # Side wells are real I dependencies too, but only when they are long enough.
    for x in (0, BOARD_WIDTH - 1):
        neighbor = heights[1] if x == 0 else heights[BOARD_WIDTH - 2]
        depth = neighbor - heights[x]
        if depth >= 4:
            count += 1
    return count


def _place_and_clear(rows: list[list[str]], candidate: dict[str, Any]) -> tuple[list[list[str]], int]:
    out = [row[:] for row in rows]
    piece = str(candidate.get("piece") or "G")
    for x, y in candidate.get("cells") or []:
        xi, yi = int(x), int(y)
        if 0 <= xi < BOARD_WIDTH and 0 <= yi < BOARD_HEIGHT:
            out[yi][xi] = piece
    kept: list[list[str]] = []
    cleared = 0
    for row in out:
        if all(cell != "." for cell in row):
            cleared += 1
        else:
            kept.append(row)
    while len(kept) < BOARD_HEIGHT:
        kept.append(["."] * BOARD_WIDTH)
    return kept[:BOARD_HEIGHT], cleared


def _detect_t_slot(rows: list[list[str]]) -> bool:
    heights = _column_heights(rows)
    if max(heights, default=0) < 4:
        return False
    for x in range(1, BOARD_WIDTH - 1):
        for y in range(1, min(BOARD_HEIGHT - 2, heights[x] + 3)):
            center_open = rows[y][x] == "."
            shoulder_left = rows[y][x - 1] != "."
            shoulder_right = rows[y][x + 1] != "."
            roofish = rows[y + 1][x - 1] != "." or rows[y + 1][x + 1] != "."
            floorish = rows[y - 1][x] != "." or rows[y - 1][x - 1] != "." or rows[y - 1][x + 1] != "."
            entrance = rows[y + 1][x] == "." or (y + 2 < BOARD_HEIGHT and rows[y + 2][x] == ".")
            if center_open and shoulder_left and shoulder_right and roofish and floorish and entrance:
                return True
    for x in range(1, BOARD_WIDTH - 1):
        left = heights[x - 1]
        mid = heights[x]
        right = heights[x + 1]
        if left >= mid + 2 and right >= mid + 2 and min(left, right) >= 4:
            return True
    return False


def board_metrics_after(state: dict[str, Any], candidate: dict[str, Any]) -> dict[str, float]:
    rows = _rows_as_lists(state.get("board"))
    if rows is None:
        raise ValueError("State board cannot be converted for Policy V4 rerank.")
    before_heights = _column_heights(rows)
    before_holes = _count_holes(rows, before_heights)
    before_covered_holes = _covered_holes(rows, before_heights)
    before_lowest_hole_depth = _lowest_hole_depth(rows, before_heights)
    before_access = _lowest_hole_access_score(rows, before_heights)
    before_t_slot = _detect_t_slot(rows)
    before_i_dependency_count = _i_dependency_count(rows, before_heights)
    before_max_height = max(before_heights) if before_heights else 0
    after_rows, lines_cleared = _place_and_clear(rows, candidate)
    heights = _column_heights(after_rows)
    holes = _count_holes(after_rows, heights)
    covered_holes = _covered_holes(after_rows, heights)
    after_lowest_hole_depth = _lowest_hole_depth(after_rows, heights)
    after_access = _lowest_hole_access_score(after_rows, heights)
    after_t_slot = _detect_t_slot(after_rows)
    after_i_dependency_count = _i_dependency_count(after_rows, heights)
    max_height = max(heights) if heights else 0
    aggregate_height = sum(heights)
    danger_start = int(policy_v4_danger_height(16.0))
    danger_rows_occupied = sum(1 for y in range(danger_start, BOARD_HEIGHT) for x in range(BOARD_WIDTH) if after_rows[y][x] != ".")
    return {
        "lines_cleared": float(lines_cleared),
        "aggregate_height": float(aggregate_height),
        "max_height": float(max_height),
        "max_height_before": float(before_max_height),
        "max_height_delta": float(max_height - before_max_height),
        "bumpiness": float(_bumpiness(heights)),
        "holes": float(holes),
        "holes_delta": float(holes - before_holes),
        "wells": float(_well_depth(heights)),
        "covered_holes": float(covered_holes),
        "covered_holes_delta": float(covered_holes - before_covered_holes),
        "row_transitions": float(_row_transitions(after_rows)),
        "column_transitions": float(_column_transitions(after_rows)),
        "danger_rows_occupied": float(danger_rows_occupied),
        "checkerboard_roughness": float(_checkerboard_roughness(heights)),
        "lowest_hole_depth_before": float(before_lowest_hole_depth),
        "lowest_hole_depth_after": float(after_lowest_hole_depth),
        "dig_access_delta": float(after_access - before_access),
        "t_slot_detected": float(before_t_slot),
        "t_slot_after": float(after_t_slot),
        "i_dependency_count_before": float(before_i_dependency_count),
        "i_dependency_count_after": float(after_i_dependency_count),
        "i_dependency_delta": float(after_i_dependency_count - before_i_dependency_count),
    }


def t_reservation_guard(state: dict[str, Any], candidate: dict[str, Any], metrics: dict[str, float]) -> tuple[float, bool, bool]:
    current = state.get("current")
    hold = state.get("hold") if isinstance(state.get("hold"), str) else None
    queue = [p for p in (state.get("queue") or [])[:3] if isinstance(p, str)]
    t_available = "T" in set(queue + ([hold] if hold else []))
    t_slot_detected = bool(metrics.get("t_slot_detected"))
    t_reserved = bool(t_slot_detected and (t_available or current == "T"))
    if not t_reserved:
        return 0.0, t_slot_detected, False
    high_value_t = (
        metrics.get("lines_cleared", 0.0) >= 2
        or metrics.get("holes_delta", 0.0) < 0
        or metrics.get("max_height", 0.0) <= 10
        or bool(metrics.get("t_slot_after"))
    )
    penalty = 0.0
    if current == "T" and candidate.get("piece") == "T" and not high_value_t:
        penalty -= 2.1
    if candidate.get("piece") != "T" and t_slot_detected and not bool(metrics.get("t_slot_after")):
        penalty -= 1.4
    if bool(metrics.get("t_slot_after")) and t_available:
        penalty += 0.45
    return penalty, t_slot_detected, True


def dig_access_guard(metrics: dict[str, float]) -> tuple[float, bool]:
    penalty = 0.0
    triggered = False
    covered_delta = metrics.get("covered_holes_delta", 0.0)
    dig_delta = metrics.get("dig_access_delta", 0.0)
    before_depth = metrics.get("lowest_hole_depth_before", 0.0)
    after_depth = metrics.get("lowest_hole_depth_after", 0.0)
    if metrics.get("lines_cleared", 0.0) > 0 and (covered_delta > 0 or dig_delta < -0.5):
        penalty -= 1.1 * max(0.0, covered_delta) + 0.7 * max(0.0, -dig_delta)
        triggered = True
    if after_depth > before_depth and covered_delta > 0:
        penalty -= 0.35 * (after_depth - before_depth)
        triggered = True
    if dig_delta > 0.4 or (before_depth > 0 and after_depth < before_depth):
        penalty += 0.55 + 0.08 * max(0.0, before_depth - after_depth)
    return penalty, triggered


def i_dependency_guard(state: dict[str, Any], candidate: dict[str, Any], metrics: dict[str, float]) -> tuple[float, bool, dict[str, Any]]:
    current = state.get("current")
    hold = state.get("hold") if isinstance(state.get("hold"), str) else None
    queue = [p for p in (state.get("queue") or [])[:3] if isinstance(p, str)]
    i_in_hold_or_next3 = "I" in set(queue + ([hold] if hold else []))
    before = metrics.get("i_dependency_count_before", 0.0)
    after = metrics.get("i_dependency_count_after", 0.0)
    delta = metrics.get("i_dependency_delta", 0.0)
    duplicated_penalty = 0.0
    current_i_misuse_penalty = 0.0
    triggered = False

    if before >= 1 and after >= 2 and delta > 0:
        duplicated_penalty -= (2.2 if not i_in_hold_or_next3 else 1.0) * delta
        triggered = True
    elif delta > 0:
        duplicated_penalty -= (1.4 if not i_in_hold_or_next3 else 0.55) * delta
        triggered = True
    if after >= 2 and not i_in_hold_or_next3:
        duplicated_penalty -= 1.2
        triggered = True

    current_is_i = current == "I" and candidate.get("piece") == "I"
    resolves_i_dependency = after < before
    high_value_i = (
        metrics.get("lines_cleared", 0.0) >= 4
        or metrics.get("dig_access_delta", 0.0) > 0.5
        or metrics.get("max_height_delta", 0.0) <= -2
        or resolves_i_dependency
    )
    if current_is_i and before > 0 and not high_value_i:
        current_i_misuse_penalty -= 1.8 if not i_in_hold_or_next3 else 0.85
        triggered = True
    if current_is_i and resolves_i_dependency:
        current_i_misuse_penalty += 0.9

    details = {
        "i_dependency_count_before": before,
        "i_dependency_count_after": after,
        "i_dependency_delta": delta,
        "duplicated_i_demand_penalty": duplicated_penalty,
        "i_in_hold_or_next3": i_in_hold_or_next3,
        "current_i_misuse_penalty": current_i_misuse_penalty,
        "i_dependency_guard_triggered": triggered,
    }
    return duplicated_penalty + current_i_misuse_penalty, triggered, details


def queue_support_score(state: dict[str, Any], candidate: dict[str, Any], metrics: dict[str, float]) -> float:
    queue = [p for p in (state.get("queue") or [])[:3] if isinstance(p, str)]
    hold = state.get("hold") if isinstance(state.get("hold"), str) else None
    available = set(queue + ([hold] if hold else []))
    piece = candidate.get("piece")
    holes_delta = metrics.get("holes_delta", 0.0)
    danger = is_policy_v4_danger_height(metrics.get("max_height", 0.0), 16.0) or metrics.get("danger_rows_occupied", 0.0) > 0
    score = 0.0
    if holes_delta > 0:
        if "T" in available:
            score += 0.8
        if piece in available:
            score += 0.3
        if not available:
            score -= 1.0
        if danger:
            score -= 1.2 * holes_delta
        else:
            score -= 0.6 * holes_delta
    return score


def heuristic_score(state: dict[str, Any], candidate: dict[str, Any], metrics: dict[str, float]) -> float:
    pending = float(state.get("pending_garbage") or 0)
    danger_height = policy_v4_danger_height(15.0)
    high_stack = metrics["max_height"] >= danger_height or metrics["danger_rows_occupied"] > 0 or pending > 0
    low_stack = metrics["max_height"] <= min(10.0, danger_height - 1.0) and pending <= 0
    line_weight = 2.2 if high_stack else 1.15
    if low_stack and metrics["lines_cleared"] == 1:
        line_weight = 0.35
    score = 0.0
    score += line_weight * metrics["lines_cleared"]
    score -= 0.46 * metrics["holes"]
    score -= 0.18 * metrics["covered_holes"]
    score -= 0.055 * metrics["aggregate_height"]
    score -= 0.13 * metrics["max_height"]
    score -= 0.06 * metrics["bumpiness"]
    score -= 0.035 * metrics["row_transitions"]
    score -= 0.025 * metrics["column_transitions"]
    score -= 0.16 * metrics["danger_rows_occupied"]
    score -= 0.04 * metrics["checkerboard_roughness"]
    if metrics["holes_delta"] > 0:
        score -= (1.3 if high_stack else 0.75) * metrics["holes_delta"]
    if metrics["wells"] >= 5 and "I" not in set((state.get("queue") or [])[:3] + ([state.get("hold")] if state.get("hold") else [])):
        score -= 0.35 * metrics["wells"]
    # Overhang / fake setup guard: holes increased but no immediate T support.
    if metrics["holes_delta"] > 0 and candidate.get("piece") != "T":
        has_t = "T" in set((state.get("queue") or [])[:3] + ([state.get("hold")] if state.get("hold") else []))
        score -= 0.9 if not has_t else 0.25
    t_penalty, _t_slot_detected, _t_reserved = t_reservation_guard(state, candidate, metrics)
    dig_penalty, _dig_triggered = dig_access_guard(metrics)
    i_penalty, _i_triggered, _i_details = i_dependency_guard(state, candidate, metrics)
    score += t_penalty + dig_penalty + i_penalty
    score += queue_support_score(state, candidate, metrics)
    return float(score)


def select_candidate(
    state: dict[str, Any],
    candidates: list[dict[str, Any]],
    scores: np.ndarray,
    *,
    selection_mode: str = "argmax",
    top_k: int = 12,
    debug: bool = False,
) -> tuple[int, dict[str, Any]]:
    argmax_index = int(np.argmax(scores))
    if selection_mode == "argmax":
        return argmax_index, {
            "selection_mode": "argmax",
            "argmax_index": argmax_index,
            "selected_index": argmax_index,
            "changed": False,
        }
    if selection_mode != "rerank":
        raise ValueError(f"Unsupported Policy V4 selection_mode: {selection_mode}")
    candidate_indices = np.argsort(scores)[::-1][: max(1, int(top_k))]
    logit_scale = max(1.0, float(np.std(scores[candidate_indices])) or 1.0)
    rows: list[dict[str, Any]] = []
    best_index = argmax_index
    best_final = -float("inf")
    for index in candidate_indices:
        idx = int(index)
        metrics = board_metrics_after(state, candidates[idx])
        h_score = heuristic_score(state, candidates[idx], metrics)
        t_penalty, t_slot_detected, t_reserved = t_reservation_guard(state, candidates[idx], metrics)
        dig_penalty, dig_triggered = dig_access_guard(metrics)
        i_penalty, i_triggered, i_details = i_dependency_guard(state, candidates[idx], metrics)
        final_score = float(scores[idx]) + 0.22 * logit_scale * h_score
        item = {
            "index": idx,
            "logit_score": float(scores[idx]),
            "heuristic_score": h_score,
            "final_score": final_score,
            "t_slot_detected": t_slot_detected,
            "t_reserved": t_reserved,
            "t_misuse_penalty": t_penalty,
            "dig_access_penalty": dig_penalty,
            "dig_access_guard_triggered": dig_triggered,
            "i_dependency_penalty": i_penalty,
            **i_details,
            **metrics,
        }
        rows.append(item)
        if final_score > best_final:
            best_final = final_score
            best_index = idx
    debug_payload = {
        "selection_mode": "rerank",
        "top_k": int(top_k),
        "argmax_index": argmax_index,
        "selected_index": best_index,
        "changed": best_index != argmax_index,
        "top_candidates": rows,
    }
    if debug:
        print(json.dumps({"policy_v4_rerank": debug_payload}, ensure_ascii=False, indent=2), flush=True)
    return best_index, debug_payload


def metrics_from_feature_row(features: np.ndarray) -> dict[str, float]:
    arr = np.asarray(features, dtype=np.float32)
    well_depth = float(arr[FEATURE_INDEX["well_depth"]])
    i_dependency_proxy = float(2 if well_depth >= 8 else (1 if well_depth >= 4 else 0))
    return {
        "lines_cleared": float(np.argmax(arr[0:5])),
        "holes": float(max(0.0, arr[FEATURE_INDEX["holes_created"]] - arr[FEATURE_INDEX["holes_removed"]])),
        "holes_delta": float(arr[FEATURE_INDEX["holes_created"]] - arr[FEATURE_INDEX["holes_removed"]]),
        "max_height": float(arr[FEATURE_INDEX["height_change"]]),
        "aggregate_height": float(arr[FEATURE_INDEX["aggregate_height"]]),
        "bumpiness": float(arr[FEATURE_INDEX["bumpiness"]]),
        "wells": well_depth,
        "covered_holes": float(max(0.0, arr[FEATURE_INDEX["holes_created"]])),
        "covered_holes_delta": float(arr[FEATURE_INDEX["holes_created"]]),
        "t_misuse_guard_triggered": float(
            arr[FEATURE_INDEX["holes_created"]] > 0
            and arr[FEATURE_INDEX["lines_cleared_double"]] < 0.5
            and arr[FEATURE_INDEX["lines_cleared_triple"]] < 0.5
            and arr[FEATURE_INDEX["lines_cleared_quad"]] < 0.5
        ),
        "dig_access_guard_triggered": float(
            np.argmax(arr[0:5]) > 0 and arr[FEATURE_INDEX["holes_created"]] > arr[FEATURE_INDEX["holes_removed"]]
        ),
        "i_dependency_count_before": 0.0,
        "i_dependency_count_after": i_dependency_proxy,
        "i_dependency_delta": i_dependency_proxy,
        "i_dependency_guard_triggered": float(i_dependency_proxy >= 2 or (i_dependency_proxy >= 1 and arr[FEATURE_INDEX["lines_cleared_quad"]] < 0.5)),
    }


def feature_row_heuristic_score(features: np.ndarray) -> float:
    m = metrics_from_feature_row(features)
    score = 0.0
    score += 1.25 * m["lines_cleared"]
    score -= 0.7 * max(0.0, m["holes_delta"])
    score -= 0.025 * m["aggregate_height"]
    score -= 0.05 * m["bumpiness"]
    score -= 0.03 * m["wells"]
    if m["lines_cleared"] >= 2:
        score += 0.45 * m["lines_cleared"]
    if m["t_misuse_guard_triggered"]:
        score -= 0.35
    if m["dig_access_guard_triggered"]:
        score -= 0.55
    if m["i_dependency_guard_triggered"]:
        score -= 0.45 * max(1.0, m["i_dependency_delta"])
    return float(score)


def select_cache_candidate(
    logits: torch.Tensor,
    placements: torch.Tensor,
    valid_count: int,
    *,
    selection_mode: str,
    top_k: int,
) -> tuple[int, bool]:
    scores = logits[0, :valid_count].detach().cpu().numpy()
    argmax_index = int(np.argmax(scores))
    if selection_mode == "argmax":
        return argmax_index, False
    candidate_indices = np.argsort(scores)[::-1][: max(1, int(top_k))]
    logit_scale = max(1.0, float(np.std(scores[candidate_indices])) or 1.0)
    placement_rows = placements[0, :valid_count].detach().cpu().numpy()
    best_index = argmax_index
    best_final = -float("inf")
    for index in candidate_indices:
        idx = int(index)
        final_score = float(scores[idx]) + 0.18 * logit_scale * feature_row_heuristic_score(placement_rows[idx])
        if final_score > best_final:
            best_final = final_score
            best_index = idx
    return best_index, best_index != argmax_index


def _normalize_values(values: list[float]) -> list[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float32)
    spread = float(arr.max() - arr.min())
    if spread <= 1e-6:
        return [0.0 for _ in values]
    return ((arr - float(arr.mean())) / spread).astype(np.float32).tolist()


def select_cache_candidate_cc_eval(
    logits: torch.Tensor,
    valid_count: int,
    state: dict[str, Any],
    candidates: list[dict[str, Any]],
    evaluator: Any,
    *,
    top_k: int,
    cc_alpha: float,
) -> tuple[int, dict[str, Any]]:
    scores = logits[0, :valid_count].detach().cpu().numpy()
    argmax_index = int(np.argmax(scores))
    candidate_indices = [int(index) for index in np.argsort(scores)[::-1][: max(1, int(top_k))]]
    cc_results: list[dict[str, Any]] = []
    logits_top = [float(scores[index]) for index in candidate_indices]
    cc_scores: list[float] = []

    for index in candidate_indices:
        if index >= len(candidates):
            result = {"ok": False, "returned": False, "error": "candidate_index_missing"}
        else:
            result = evaluator.score_candidate(state, candidates[index])
        result["index"] = index
        result["logit_score"] = float(scores[index])
        cc_results.append(result)
        cc_scores.append(float(result.get("total_value", 0.0)) if result.get("ok") else 0.0)

    normalized_logits = _normalize_values(logits_top)
    normalized_cc = _normalize_values(cc_scores)
    best_index = argmax_index
    best_final = -float("inf")
    for pos, result in enumerate(cc_results):
        final_score = float(normalized_logits[pos]) + float(cc_alpha) * float(normalized_cc[pos])
        result["normalized_v4_logit"] = float(normalized_logits[pos])
        result["normalized_cc_score"] = float(normalized_cc[pos])
        result["final_score"] = final_score
        if result.get("ok") and final_score > best_final:
            best_final = final_score
            best_index = int(result["index"])

    if best_final == -float("inf"):
        best_index = argmax_index

    return best_index, {
        "selection_mode": "cc-eval-rerank",
        "top_k": int(top_k),
        "cc_alpha": float(cc_alpha),
        "argmax_index": argmax_index,
        "selected_index": best_index,
        "changed": best_index != argmax_index,
        "cc_results": cc_results,
    }


def encode_board(board: Any) -> str | None:
    if isinstance(board, str):
        return board
    if not isinstance(board, list) or len(board) != 40:
        return None
    rows: list[str] = []
    for row in board:
        if not isinstance(row, list) or len(row) != 10:
            return None
        chars: list[str] = []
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
        "b2b_count": state.get("b2b_count", state.get("b2bCount")),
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
    dataset = MemmapPolicyV4Dataset(DEFAULT_CACHE, max_samples=1) if Path(DEFAULT_CACHE).exists() else None
    if dataset is not None:
        return load_checkpoint_model(path, dataset, torch.device(device))
    device = torch.device(device)
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get("config") or {}
    from tools.model_policy_v4 import HeadtrisPolicyV4PlacementNet

    model = HeadtrisPolicyV4PlacementNet(
        board_channels=int(config.get("board_channels", 8)),
        meta_dim=int(config.get("meta_dim", 57)),
        placement_dim=int(config.get("placement_dim", PLACEMENT_FEATURE_DIM)),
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
    board = board_channels(normalized.get("board"), normalized)
    meta = build_meta(normalized)
    if board is None or meta is None:
        raise ValueError("State cannot be converted to Policy V4 board/meta tensors.")
    board_tensor = torch.tensor(board, dtype=torch.float32, device=device).unsqueeze(0)
    meta_tensor = torch.tensor(meta, dtype=torch.float32, device=device).unsqueeze(0)
    return board_tensor, meta_tensor, normalized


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
        "source": "policy-v4",
        "candidate_source": "reachable",
        "reachable_only": True,
        "reachable_verified": True,
        "reachable_path": reachable_path,
        "reachable_path_length": len(reachable_path),
        "reachable_path_last_state": candidate.get("reachable_path_last_state"),
    }


@torch.no_grad()
def predict_single_state(
    state: dict[str, Any],
    model=None,
    checkpoint: dict[str, Any] | None = None,
    model_path: str | Path = DEFAULT_MODEL,
    device: str | torch.device = "cpu",
    selection_mode: str = "argmax",
    top_k: int = 12,
    debug: bool = False,
) -> dict[str, Any]:
    device = torch.device(device)
    if model is None or checkpoint is None:
        model, checkpoint = cached_model(str(Path(model_path)), str(device))
    board_tensor, meta_tensor, normalized = state_to_base_tensors(state, device)
    candidates = reachable_grounded_placements(normalized, hold=None, include_path=True)
    if not candidates:
        raise ValueError("Policy V4 found no reachable candidates.")
    max_placements = checkpoint_max_placements(checkpoint)
    feature_rows = candidate_feature_rows(normalized, candidates)
    placement_tensor, mask_tensor = tensors_from_feature_rows(feature_rows, max_placements, device)

    started = time.perf_counter()
    logits = model(board_tensor, meta_tensor, placement_tensor, mask_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_ms = (time.perf_counter() - started) * 1000
    scores = logits[0, : len(candidates)].detach().cpu().numpy()
    selected_index, selection_debug = select_candidate(
        normalized,
        candidates,
        scores,
        selection_mode=selection_mode,
        top_k=top_k,
        debug=debug,
    )
    if selected_index >= len(candidates):
        raise ValueError(f"Policy V4 selected padded candidate index: {selected_index}")
    action = action_from_candidate(candidates[selected_index], float(scores[selected_index]))
    action.update(
        {
            "candidate_index": selected_index,
            "candidate_count": len(candidates),
            "reachable_candidate_count": len(candidates),
            "grounded_candidate_count": None,
            "inference_ms": inference_ms,
            "selection_mode": selection_mode,
            "argmax_candidate_index": selection_debug.get("argmax_index"),
            "rerank_changed": selection_debug.get("changed", False),
        }
    )
    if debug or selection_mode == "rerank":
        action["selection_debug"] = selection_debug
    return action


def load_cache_row(dataset: MemmapPolicyV4Dataset, index: int):
    board, meta, placements, placement_mask, target, placement_count = dataset[index]
    return (
        board.unsqueeze(0),
        meta.unsqueeze(0),
        placements.unsqueeze(0),
        placement_mask.unsqueeze(0),
        target.unsqueeze(0),
        placement_count.unsqueeze(0),
    )


def _resolve_source_data_path(cache_meta: dict[str, Any]) -> Path:
    raw = Path(str(cache_meta.get("source_data") or "dataset"))
    return raw if raw.is_absolute() else ROOT / raw


def _valid_cache_source_sample(
    step: Any,
    *,
    max_placements: int,
    reachable_only: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    if not isinstance(step, dict):
        return None
    state = step.get("self_state")
    action = step.get("action")
    if not isinstance(state, dict) or not isinstance(action, dict):
        return None
    expected_cells = action.get("expectedCells")
    if not expected_cells:
        return None
    if board_channels(state.get("board"), state) is None or build_meta(state) is None:
        return None
    if not reachable_only:
        return None
    normalized = normalize_state(state)
    candidates = reachable_grounded_placements(normalized, hold=None, include_path=True)
    if not candidates or len(candidates) > max_placements:
        return None
    if match_expected_cells(candidates, expected_cells) is None:
        return None
    return normalized, candidates


def load_cache_source_contexts(
    dataset: MemmapPolicyV4Dataset,
    indices: list[int],
) -> dict[int, tuple[dict[str, Any], list[dict[str, Any]]]]:
    wanted = set(int(index) for index in indices)
    if not wanted:
        return {}
    reachable_only = bool(dataset.meta.get("reachable_only", True))
    if not reachable_only:
        raise SystemExit("cc-eval-rerank currently supports reachable Policy V4 caches only.")
    source_data = _resolve_source_data_path(dataset.meta)
    paths = dataset_paths(source_data)
    if not paths:
        raise SystemExit(f"Cannot rebuild cc-eval contexts; no source dataset files found: {source_data}")

    contexts: dict[int, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    max_needed = max(wanted)
    usable_index = 0
    iterator = iter_steps(paths)
    progress = tqdm(total=max_needed + 1, desc="Rebuilding cc-eval sample contexts", unit="usable", dynamic_ncols=True) if tqdm else None
    try:
        for _path, _line_no, step in iterator:
            sample = _valid_cache_source_sample(
                step,
                max_placements=int(dataset.max_placements),
                reachable_only=reachable_only,
            )
            if sample is None:
                continue
            if usable_index in wanted:
                contexts[usable_index] = sample
                if len(contexts) == len(wanted):
                    break
            usable_index += 1
            if progress is not None:
                progress.n = min(usable_index, max_needed + 1)
                progress.refresh()
            if usable_index > max_needed:
                break
    finally:
        if progress is not None:
            progress.close()
    missing = sorted(wanted - set(contexts))
    if missing:
        raise SystemExit(f"Failed to rebuild cc-eval contexts for cache indices: {missing[:10]}")
    return contexts


@torch.no_grad()
def smoke_cache(args) -> dict[str, Any]:
    device = torch.device(args.device)
    dataset = MemmapPolicyV4Dataset(args.cache)
    splits = deterministic_split_indices(len(dataset), seed=args.seed)
    indices = splits[args.split] if args.split != "all" else list(range(len(dataset)))
    if args.samples and args.samples > 0:
        indices = indices[: int(args.samples)]
    model, checkpoint = load_checkpoint_model(args.model, dataset, device)
    cc_evaluator = None
    cc_contexts: dict[int, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    if args.selection_mode == "cc-eval-rerank":
        from backend.cold_clear.cold_clear_eval import ColdClearEvaluator

        cc_evaluator = ColdClearEvaluator(args.cold_clear_lib)
        cc_contexts = load_cache_source_contexts(dataset, indices)

    total = 0
    legal_prediction_count = 0
    correct1 = 0
    correct5 = 0
    rerank_correct1 = 0
    rerank_correct5 = 0
    candidate_total = 0
    latency_total = 0.0
    rerank_changed = 0
    cc_eval_call_count = 0
    cc_eval_call_success_count = 0
    cc_eval_invalid_count = 0
    lines_argmax_total = 0.0
    lines_rerank_total = 0.0
    holes_argmax_total = 0.0
    holes_rerank_total = 0.0
    max_height_argmax_total = 0.0
    max_height_rerank_total = 0.0
    covered_holes_argmax_total = 0.0
    covered_holes_rerank_total = 0.0
    t_misuse_guard_triggers = 0
    dig_access_guard_triggers = 0
    i_dependency_guard_triggers = 0
    i_dependency_delta_argmax_total = 0.0
    i_dependency_delta_rerank_total = 0.0
    examples: list[dict[str, Any]] = []
    iterator = tqdm(indices, desc="Policy V4 offline inference", unit="sample", dynamic_ncols=True) if tqdm else indices
    for row_number, index in enumerate(iterator, 1):
        board, meta, placements, placement_mask, target, placement_count = load_cache_row(dataset, index)
        board = board.to(device)
        meta = meta.to(device)
        placements = placements.to(device)
        placement_mask = placement_mask.to(device)
        target = target.to(device)
        started = time.perf_counter()
        logits = model(board, meta, placements, placement_mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - started) * 1000
        valid_count = int(placement_count.item())
        argmax_pred = int(logits.argmax(dim=1).item())
        selection_debug: dict[str, Any] = {}
        if args.selection_mode == "cc-eval-rerank":
            if cc_evaluator is None:
                raise RuntimeError("cc-eval-rerank requested without a Cold Clear evaluator.")
            state, candidates = cc_contexts[int(index)]
            pred, selection_debug = select_cache_candidate_cc_eval(
                logits,
                valid_count,
                state,
                candidates,
                cc_evaluator,
                top_k=args.top_k,
                cc_alpha=args.cc_alpha,
            )
            changed = bool(selection_debug.get("changed"))
            for item in selection_debug.get("cc_results") or []:
                cc_eval_call_count += 1
                if item.get("ok"):
                    cc_eval_call_success_count += 1
                else:
                    cc_eval_invalid_count += 1
        else:
            pred, changed = select_cache_candidate(
                logits,
                placements,
                valid_count,
                selection_mode=args.selection_mode,
                top_k=args.top_k,
            )
        is_legal = bool(placement_mask[0, pred].item())
        legal_prediction_count += int(is_legal)
        correct1 += topk_correct(logits, target, 1)
        correct5 += topk_correct(logits, target, 5)
        rerank_correct1 += int(pred == int(target.item()))
        top_indices = logits[0, :valid_count].topk(min(5, valid_count), dim=0).indices.detach().cpu().numpy().tolist()
        rerank_correct5 += int(int(target.item()) in top_indices or pred == int(target.item()))
        total += 1
        candidate_total += valid_count
        latency_total += latency_ms
        rerank_changed += int(changed)
        argmax_metrics = metrics_from_feature_row(placements[0, argmax_pred].detach().cpu().numpy())
        rerank_metrics = metrics_from_feature_row(placements[0, pred].detach().cpu().numpy())
        lines_argmax_total += argmax_metrics["lines_cleared"]
        lines_rerank_total += rerank_metrics["lines_cleared"]
        holes_argmax_total += argmax_metrics["holes"]
        holes_rerank_total += rerank_metrics["holes"]
        max_height_argmax_total += argmax_metrics["max_height"]
        max_height_rerank_total += rerank_metrics["max_height"]
        covered_holes_argmax_total += argmax_metrics["covered_holes"]
        covered_holes_rerank_total += rerank_metrics["covered_holes"]
        t_misuse_guard_triggers += int(rerank_metrics["t_misuse_guard_triggered"])
        dig_access_guard_triggers += int(rerank_metrics["dig_access_guard_triggered"])
        i_dependency_guard_triggers += int(rerank_metrics["i_dependency_guard_triggered"])
        i_dependency_delta_argmax_total += argmax_metrics["i_dependency_delta"]
        i_dependency_delta_rerank_total += rerank_metrics["i_dependency_delta"]
        if len(examples) < 3:
            examples.append(
                {
                    "sample_index": int(index),
                    "target": int(target.item()),
                    "argmax_prediction": argmax_pred,
                    "prediction": pred,
                    "rerank_changed": changed,
                    "legal": is_legal,
                    "candidate_count": valid_count,
                    "score": float(logits[0, pred].detach().cpu().item()),
                }
            )
        if args.debug_sample_limit > 0 and row_number <= args.debug_sample_limit:
            print(
                json.dumps(
                    {
                        "debug_sample": row_number,
                        "sample_index": int(index),
                        "target": int(target.item()),
                        "argmax_prediction": argmax_pred,
                        "prediction": pred,
                    "rerank_changed": changed,
                    "argmax_metrics": argmax_metrics,
                    "rerank_metrics": rerank_metrics,
                    "cc_eval": selection_debug if args.selection_mode == "cc-eval-rerank" else None,
                },
                ensure_ascii=False,
                indent=2,
                ),
                flush=True,
            )
        if tqdm:
            iterator.set_postfix(legal=f"{legal_prediction_count / max(1, total):.4f}", top1=f"{rerank_correct1 / max(1, total):.4f}")
        elif row_number % 100 == 0:
            print(f"samples={total} legal_rate={legal_prediction_count / max(1, total):.4f} top1={rerank_correct1 / max(1, total):.4f}", flush=True)

    return {
        "model": str(Path(args.model)),
        "cache": str(Path(args.cache)),
        "split": args.split,
        "selection_mode": args.selection_mode,
        "top_k": args.top_k,
        "samples": total,
        "legal_prediction_count": legal_prediction_count,
        "legal_prediction_rate": legal_prediction_count / max(1, total),
        "avg_candidates": candidate_total / max(1, total),
        "avg_inference_ms": latency_total / max(1, total),
        "argmax_top1_acc": correct1 / max(1, total),
        "argmax_top5_acc": correct5 / max(1, total),
        "top1_acc": rerank_correct1 / max(1, total),
        "top5_acc": rerank_correct5 / max(1, total),
        "cc_eval_top1_acc": rerank_correct1 / max(1, total),
        "cc_eval_call_success_rate": cc_eval_call_success_count / max(1, cc_eval_call_count),
        "cc_eval_invalid_count": cc_eval_invalid_count,
        "rerank_changed_rate": rerank_changed / max(1, total),
        "avg_lines_cleared_argmax": lines_argmax_total / max(1, total),
        "avg_lines_cleared_rerank": lines_rerank_total / max(1, total),
        "avg_lines_cleared_cc_eval": lines_rerank_total / max(1, total),
        "avg_holes_argmax": holes_argmax_total / max(1, total),
        "avg_holes_rerank": holes_rerank_total / max(1, total),
        "avg_holes_cc_eval": holes_rerank_total / max(1, total),
        "avg_covered_holes_argmax": covered_holes_argmax_total / max(1, total),
        "avg_covered_holes_rerank": covered_holes_rerank_total / max(1, total),
        "avg_max_height_argmax": max_height_argmax_total / max(1, total),
        "avg_max_height_rerank": max_height_rerank_total / max(1, total),
        "t_misuse_guard_trigger_rate": t_misuse_guard_triggers / max(1, total),
        "dig_access_guard_trigger_rate": dig_access_guard_triggers / max(1, total),
        "i_dependency_guard_trigger_rate": i_dependency_guard_triggers / max(1, total),
        "avg_i_dependency_delta_argmax": i_dependency_delta_argmax_total / max(1, total),
        "avg_i_dependency_delta_rerank": i_dependency_delta_rerank_total / max(1, total),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "examples": examples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline smoke inference for Headtris Policy V4.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--split", choices=["val", "test", "all"], default="test")
    parser.add_argument("--selection-mode", choices=sorted(SELECTION_MODES), default="argmax")
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--cc-alpha", type=float, default=0.5)
    parser.add_argument("--cold-clear-lib", default="")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug-sample-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    result = smoke_cache(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
