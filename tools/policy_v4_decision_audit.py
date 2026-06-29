from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.infer_policy_v4 import board_metrics_after
from tools.placement_coordinate_systems import normalize_cells


DEFAULT_AUDIT_DIR = ROOT / "runs_report" / "policy_v4_audit"
DEFAULT_AUDIT_JSONL = DEFAULT_AUDIT_DIR / "decisions.jsonl"
DEFAULT_AUDIT_RUNS_DIR = ROOT / "runs_report" / "policy_v4_audit_v1_stricter"
AUDIT_LEVEL_REASONS = {
    "v1": {
        "holes_increase",
        "covered_holes_increase",
        "i_dependency_increase",
        "high_stack_without_clear",
    },
    "v2": {
        "holes_increase",
        "covered_holes_increase",
        "i_dependency_increase",
        "high_stack_without_clear",
        "t_slot_destruction",
        "dig_access_reduction",
        "reachable_holes_loss",
        "b2b_broken",
    },
    "v3": {
        "holes_increase",
        "covered_holes_increase",
        "i_dependency_increase",
        "high_stack_without_clear",
        "t_slot_destruction",
        "dig_access_reduction",
        "reachable_holes_loss",
        "b2b_broken",
        "hold_misuse",
        "queue_blindness",
        "parity_problem",
        "surface_trap",
    },
}
BASE_REASON_WEIGHTS = {
    "holes_increase": 25.0,
    "covered_holes_increase": 15.0,
    "i_dependency_increase": 30.0,
    "high_stack_without_clear": 25.0,
    "t_slot_destruction": 15.0,
    "dig_access_reduction": 15.0,
    "reachable_holes_loss": 25.0,
    "b2b_broken": 15.0,
}
V2_REASON_WEIGHTS = {
    **BASE_REASON_WEIGHTS,
    "covered_holes_increase": 5.0,
    "dig_access_reduction": 30.0,
    "reachable_holes_loss": 25.0,
}


def policy_v4_danger_height(default: float = 16.0) -> float:
    raw = os.getenv("HEADTRIS_POLICY_V4_DANGER_HEIGHT")
    if raw is None or raw.strip() == "":
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        return float(default)
    return max(1.0, min(40.0, value))


def is_policy_v4_danger_height(max_height: float, default: float = 16.0) -> bool:
    return float(max_height) >= policy_v4_danger_height(default)


def audit_enabled() -> bool:
    return os.getenv("HEADTRIS_POLICY_V4_AUDIT", "0") == "1"


def audit_path(path: str | Path | None = None) -> Path:
    raw = path or os.getenv("HEADTRIS_POLICY_V4_AUDIT_PATH")
    if not raw:
        run_id = os.getenv("HEADTRIS_POLICY_V4_AUDIT_RUN_ID")
        if not run_id:
            run_id = time.strftime("%Y%m%d_%H%M%S", time.localtime())
            os.environ["HEADTRIS_POLICY_V4_AUDIT_RUN_ID"] = run_id
        raw = DEFAULT_AUDIT_RUNS_DIR / run_id / "decisions.jsonl"
    resolved = Path(raw)
    return resolved if resolved.is_absolute() else ROOT / resolved


def audit_event_path(path: str | Path | None = None) -> Path:
    decisions = audit_path(path)
    return decisions.with_name("decision_events.jsonl")


def audit_level() -> str:
    level = os.getenv("HEADTRIS_POLICY_V4_AUDIT_LEVEL", "v1").strip().lower()
    return level if level in AUDIT_LEVEL_REASONS else "v1"


def audit_min_severity() -> float:
    raw = os.getenv("HEADTRIS_POLICY_V4_AUDIT_MIN_SEVERITY", "50")
    try:
        return float(raw)
    except ValueError:
        return 40.0


def _jsonable_board(board: Any) -> Any:
    if isinstance(board, str):
        return board
    if isinstance(board, list):
        return board
    return None


def board_hash(board: Any) -> str | None:
    rows = _rows_as_lists(board)
    if rows is None:
        return None
    payload = "/".join("".join(row) for row in rows)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _traceability_fields(state: dict[str, Any], audit_context: dict[str, Any] | None) -> dict[str, Any]:
    context = audit_context or {}
    source_sample_index = context.get("source_sample_index")
    cache_shard_id = context.get("cache_shard_id", context.get("shard_id"))
    cache_row_index = context.get("cache_row_index", context.get("row_id"))
    return {
        "source_sample_index": source_sample_index,
        "cache_shard_id": cache_shard_id,
        "cache_row_index": cache_row_index,
        "source_replay_row": context.get("source_replay_row", context.get("replay_row_id")),
        "board_hash": context.get("board_hash") or board_hash(state.get("board")),
        "current_piece": state.get("current") or (state.get("current_state") or {}).get("piece"),
        "hold_piece": state.get("hold"),
        "next_queue": list(state.get("queue") or []),
    }


def _candidate_summary(
    candidate: dict[str, Any],
    *,
    score: float | None = None,
    metrics: dict[str, float] | None = None,
    cc_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cells = normalize_cells(candidate.get("cells"))
    summary = {
        "hold": bool(candidate.get("hold")),
        "piece": candidate.get("piece"),
        "rotation": int(candidate.get("rotation", 0)),
        "x": int(candidate.get("x", 0)),
        "y": int(candidate.get("y", 0)),
        "cells": [list(cell) for cell in cells],
    }
    if score is not None:
        summary["score"] = float(score)
    if metrics is not None:
        summary.update(
            {
                "lines_cleared": float(metrics.get("lines_cleared", 0.0)),
                "holes_after": float(metrics.get("holes", 0.0)),
                "holes_delta": float(metrics.get("holes_delta", 0.0)),
                "covered_holes_after": float(metrics.get("covered_holes", 0.0)),
                "covered_holes_delta": float(metrics.get("covered_holes_delta", 0.0)),
                "i_dependency_after": float(metrics.get("i_dependency_count_after", 0.0)),
                "i_dependency_delta": float(metrics.get("i_dependency_delta", 0.0)),
                "t_slot_after": bool(metrics.get("t_slot_after", 0.0)),
                "dig_access_delta": float(metrics.get("dig_access_delta", 0.0)),
                "reachable_holes_before": float(metrics.get("reachable_holes_before", 0.0)),
                "reachable_holes_after": float(metrics.get("reachable_holes_after", 0.0)),
                "reachable_holes_loss": float(metrics.get("reachable_holes_loss", 0.0)),
                "dig_access_score_before": float(metrics.get("dig_access_score_before", 0.0)),
                "dig_access_score_after": float(metrics.get("dig_access_score_after", 0.0)),
                "dig_access_reduction": float(metrics.get("dig_access_reduction", 0.0)),
                "max_height_after": float(metrics.get("max_height", 0.0)),
            }
        )
    if cc_eval is not None:
        summary["cc_eval"] = {
            "ok": bool(cc_eval.get("ok")),
            "total_value": int(cc_eval.get("total_value", 0) or 0),
            "reward": int(cc_eval.get("reward", 0) or 0),
            "attack": int(cc_eval.get("attack", 0) or 0),
            "cleared_count": int(cc_eval.get("cleared_count", 0) or 0),
        }
    return summary


def _metric_before_after(metrics: dict[str, float]) -> dict[str, float | bool]:
    holes_after = float(metrics.get("holes", 0.0))
    holes_delta = float(metrics.get("holes_delta", 0.0))
    covered_after = float(metrics.get("covered_holes", 0.0))
    covered_delta = float(metrics.get("covered_holes_delta", 0.0))
    i_before = float(metrics.get("i_dependency_count_before", 0.0))
    i_after = float(metrics.get("i_dependency_count_after", 0.0))
    return {
        "lines_cleared": float(metrics.get("lines_cleared", 0.0)),
        "holes_before": holes_after - holes_delta,
        "holes_after": holes_after,
        "covered_holes_before": covered_after - covered_delta,
        "covered_holes_after": covered_after,
        "i_dependency_before": i_before,
        "i_dependency_after": i_after,
        "t_slot_before": bool(metrics.get("t_slot_detected", 0.0)),
        "t_slot_after": bool(metrics.get("t_slot_after", 0.0)),
        "dig_access_delta": float(metrics.get("dig_access_delta", 0.0)),
        "max_height_before": float(metrics.get("max_height_before", 0.0)),
        "max_height_after": float(metrics.get("max_height", 0.0)),
    }


def _rows_as_lists(board: Any) -> list[list[str]] | None:
    if isinstance(board, str):
        rows = board.split("/")
        if len(rows) != 40 or any(len(row) != 10 for row in rows):
            return None
        return [list(row) for row in rows]
    if not isinstance(board, list) or len(board) != 40:
        return None
    out: list[list[str]] = []
    for row in board:
        if not isinstance(row, list) or len(row) != 10:
            return None
        parsed: list[str] = []
        for cell in row:
            if cell is None or cell is False or cell == "" or cell == ".":
                parsed.append(".")
            elif isinstance(cell, str):
                parsed.append(cell[0])
            else:
                parsed.append("G")
        out.append(parsed)
    return out


def _column_heights(rows: list[list[str]]) -> list[int]:
    heights = [0] * 10
    for x in range(10):
        for y in range(39, -1, -1):
            if rows[y][x] != ".":
                heights[x] = y + 1
                break
    return heights


def _place_and_clear_rows(rows: list[list[str]], candidate: dict[str, Any]) -> list[list[str]]:
    out = [row[:] for row in rows]
    piece = str(candidate.get("piece") or "G")
    for x, y in normalize_cells(candidate.get("cells")):
        if 0 <= x < 10 and 0 <= y < 40:
            out[y][x] = piece
    kept: list[list[str]] = []
    for row in out:
        if all(cell != "." for cell in row):
            continue
        kept.append(row)
    while len(kept) < 40:
        kept.append(["."] * 10)
    return kept[:40]


def _dig_access_metrics(rows: list[list[str]]) -> dict[str, float]:
    heights = _column_heights(rows)
    hole_cells = {
        (x, y)
        for x, height in enumerate(heights)
        for y in range(height)
        if rows[y][x] == "."
    }
    if not hole_cells:
        return {
            "reachable_holes": 0.0,
            "blocked_holes": 0.0,
            "dig_access_score": 0.0,
        }

    visited: set[tuple[int, int]] = set()
    stack: list[tuple[int, int]] = []
    for x in range(10):
        if rows[39][x] == ".":
            stack.append((x, 39))
    while stack:
        x, y = stack.pop()
        if (x, y) in visited:
            continue
        if x < 0 or x >= 10 or y < 0 or y >= 40 or rows[y][x] != ".":
            continue
        visited.add((x, y))
        stack.extend(((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)))

    reachable_holes = len(hole_cells & visited)
    blocked_holes = len(hole_cells) - reachable_holes
    # Higher is better: reachable holes can still be dug; blocked holes are buried.
    return {
        "reachable_holes": float(reachable_holes),
        "blocked_holes": float(blocked_holes),
        "dig_access_score": float(reachable_holes - blocked_holes),
    }


def dig_access_before_after(state: dict[str, Any], candidate: dict[str, Any]) -> dict[str, float]:
    before_rows = _rows_as_lists(state.get("board"))
    if before_rows is None:
        return {
            "reachable_holes_before": 0.0,
            "reachable_holes_after": 0.0,
            "reachable_holes_delta": 0.0,
            "dig_access_score_before": 0.0,
            "dig_access_score_after": 0.0,
            "dig_access_reduction": 0.0,
        }
    after_rows = _place_and_clear_rows(before_rows, candidate)
    before = _dig_access_metrics(before_rows)
    after = _dig_access_metrics(after_rows)
    reachable_delta = after["reachable_holes"] - before["reachable_holes"]
    score_delta = after["dig_access_score"] - before["dig_access_score"]
    return {
        "reachable_holes_before": before["reachable_holes"],
        "reachable_holes_after": after["reachable_holes"],
        "reachable_holes_delta": reachable_delta,
        "reachable_holes_loss": max(0.0, -reachable_delta),
        "blocked_holes_before": before["blocked_holes"],
        "blocked_holes_after": after["blocked_holes"],
        "dig_access_score_before": before["dig_access_score"],
        "dig_access_score_after": after["dig_access_score"],
        "dig_access_score_delta": score_delta,
        "dig_access_reduction": max(0.0, -score_delta),
    }


def detect_reasons(metrics: dict[str, float]) -> list[str]:
    reasons: list[str] = []
    holes_increase = float(metrics.get("holes_delta", 0.0)) > 0
    covered_delta = float(metrics.get("covered_holes_delta", 0.0))
    i_dependency_increase = float(metrics.get("i_dependency_delta", 0.0)) > 0
    high_stack_without_clear = is_policy_v4_danger_height(float(metrics.get("max_height", 0.0)), 16.0) and float(metrics.get("lines_cleared", 0.0)) <= 0.0

    if holes_increase:
        reasons.append("holes_increase")
    if covered_delta > 0 and (
        holes_increase
        or i_dependency_increase
        or high_stack_without_clear
        or covered_delta >= 2
    ):
        reasons.append("covered_holes_increase")
    if i_dependency_increase:
        reasons.append("i_dependency_increase")
    if bool(metrics.get("t_slot_detected", 0.0)) and not bool(metrics.get("t_slot_after", 0.0)):
        reasons.append("t_slot_destruction")
    if high_stack_without_clear:
        reasons.append("high_stack_without_clear")
    if float(metrics.get("dig_access_reduction", 0.0)) > 0:
        reasons.append("dig_access_reduction")
    if float(metrics.get("reachable_holes_loss", 0.0)) > 0:
        reasons.append("reachable_holes_loss")
    return reasons


def _weights_for_level(level: str | None) -> dict[str, float]:
    return V2_REASON_WEIGHTS if level in {"v2", "v3"} else BASE_REASON_WEIGHTS


def severity_discount(metrics: dict[str, float], candidate: dict[str, Any] | None = None, action: dict[str, Any] | None = None) -> tuple[float, list[str]]:
    discount_reasons: list[str] = []
    if float(metrics.get("lines_cleared", 0.0)) >= 2:
        discount_reasons.append("lines_cleared>=2")
    cc_eval = (candidate or {}).get("cc_eval") or (action or {}).get("cc_eval")
    if isinstance(cc_eval, dict) and int(cc_eval.get("placement_kind", 0) or 0) > 1:
        discount_reasons.append("tspin_detected")
    if bool(metrics.get("b2b_maintained", False)):
        discount_reasons.append("b2b_maintained")
    return (0.5, discount_reasons) if discount_reasons else (1.0, [])


def severity_for_reasons(
    reasons: list[str],
    metrics: dict[str, float],
    *,
    level: str | None = None,
    candidate: dict[str, Any] | None = None,
    action: dict[str, Any] | None = None,
) -> tuple[float, dict[str, float], float, list[str]]:
    weights = _weights_for_level(level)
    scores: dict[str, float] = {}
    if "holes_increase" in reasons:
        scores["holes_increase"] = weights["holes_increase"] * max(1.0, float(metrics.get("holes_delta", 0.0)))
    if "covered_holes_increase" in reasons:
        scores["covered_holes_increase"] = weights["covered_holes_increase"] * max(1.0, float(metrics.get("covered_holes_delta", 0.0)))
    if "i_dependency_increase" in reasons:
        scores["i_dependency_increase"] = weights["i_dependency_increase"] * max(1.0, float(metrics.get("i_dependency_delta", 0.0)))
    if "high_stack_without_clear" in reasons:
        scores["high_stack_without_clear"] = weights["high_stack_without_clear"]
    if "t_slot_destruction" in reasons:
        scores["t_slot_destruction"] = weights["t_slot_destruction"]
    if "dig_access_reduction" in reasons:
        scores["dig_access_reduction"] = weights["dig_access_reduction"] * max(1.0, float(metrics.get("dig_access_reduction", 0.0)))
    if "reachable_holes_loss" in reasons:
        scores["reachable_holes_loss"] = weights["reachable_holes_loss"] * max(1.0, float(metrics.get("reachable_holes_loss", 0.0)))
    if "b2b_broken" in reasons:
        scores["b2b_broken"] = weights["b2b_broken"]
    discount, discount_reasons = severity_discount(metrics, candidate=candidate, action=action)
    return min(100.0, float(sum(scores.values()))) * discount, scores, discount, discount_reasons


def build_audit_record(
    *,
    state: dict[str, Any],
    candidates: list[dict[str, Any]],
    scores: np.ndarray,
    selected_index: int,
    selection_mode: str,
    action: dict[str, Any] | None = None,
    selection_debug: dict[str, Any] | None = None,
    audit_context: dict[str, Any] | None = None,
    top_n: int = 5,
    level: str | None = None,
    min_severity: float | None = None,
) -> dict[str, Any] | None:
    if selected_index < 0 or selected_index >= len(candidates):
        return None

    selected_candidate = candidates[selected_index]
    selected_metrics = board_metrics_after(state, selected_candidate)
    selected_metrics.update(dig_access_before_after(state, selected_candidate))
    resolved_level = level or audit_level()
    allowed_reasons = AUDIT_LEVEL_REASONS.get(resolved_level, AUDIT_LEVEL_REASONS["v1"])
    reasons = [reason for reason in detect_reasons(selected_metrics) if reason in allowed_reasons]
    if not reasons:
        return None
    severity, severity_reasons, discount, discount_reasons = severity_for_reasons(
        reasons,
        selected_metrics,
        level=resolved_level,
        candidate=selected_candidate,
        action=action,
    )
    threshold = audit_min_severity() if min_severity is None else float(min_severity)
    if severity < threshold:
        return None

    top_indices = [int(index) for index in np.argsort(scores)[::-1][: max(1, int(top_n))]]
    cc_by_index = {
        int(item.get("index")): item
        for item in (selection_debug or {}).get("cc_results", [])
        if isinstance(item, dict) and item.get("index") is not None
    }
    top5: list[dict[str, Any]] = []
    for index in top_indices:
        if index >= len(candidates):
            continue
        candidate = candidates[index]
        try:
            metrics = board_metrics_after(state, candidate)
            metrics.update(dig_access_before_after(state, candidate))
        except Exception:
            metrics = None
        top5.append(
            {
                "candidate_index": index,
                **_candidate_summary(
                    candidate,
                    score=float(scores[index]),
                    metrics=metrics,
                    cc_eval=cc_by_index.get(index),
                ),
            }
        )

    before_after = _metric_before_after(selected_metrics)
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "audit_level": resolved_level,
        "severity": severity,
        "severity_discount": discount,
        "severity_discount_reasons": discount_reasons,
        "min_severity": threshold,
        "severity_reasons": severity_reasons,
        "reasons": reasons,
        "board": _jsonable_board(state.get("board")),
        "piece": selected_candidate.get("piece") or state.get("current"),
        "hold": state.get("hold"),
        "queue": list(state.get("queue") or []),
        "selected_candidate": {
            "candidate_index": int(selected_index),
            **_candidate_summary(selected_candidate, score=float(scores[selected_index]), metrics=selected_metrics),
        },
        "top5_candidates": top5,
        "selection_mode": selection_mode,
        "argmax_candidate_index": (selection_debug or {}).get("argmax_index"),
        "rerank_changed": bool((selection_debug or {}).get("changed", False)),
        **before_after,
        "reachable_holes_before": float(selected_metrics.get("reachable_holes_before", 0.0)),
        "reachable_holes_after": float(selected_metrics.get("reachable_holes_after", 0.0)),
        "reachable_holes_loss": float(selected_metrics.get("reachable_holes_loss", 0.0)),
        "dig_access_score_before": float(selected_metrics.get("dig_access_score_before", 0.0)),
        "dig_access_score_after": float(selected_metrics.get("dig_access_score_after", 0.0)),
        "dig_access_reduction": float(selected_metrics.get("dig_access_reduction", 0.0)),
        **_traceability_fields(state, audit_context),
    }
    if audit_context:
        record.update(
            {
                "game_id": audit_context.get("game_id"),
                "session_game_index": audit_context.get("session_game_index"),
                "decision_index": audit_context.get("decision_index"),
                "placement_index": audit_context.get("placement_index"),
                "move_count": audit_context.get("move_count"),
                "piece_index": audit_context.get("piece_index"),
                "placement_count": audit_context.get("placement_count"),
                "selected_piece": audit_context.get("selected_piece"),
                "target_candidate_index": audit_context.get("target_candidate_index"),
            }
        )
    if action is not None:
        record["action"] = {
            "source": action.get("source"),
            "selection_mode": action.get("selection_mode"),
            "selection_mode_requested": action.get("selection_mode_requested"),
            "selection_mode_fallback": action.get("selection_mode_fallback"),
            "cc_eval_error": action.get("cc_eval_error"),
            "candidate_index": action.get("candidate_index"),
            "candidate_count": action.get("candidate_count"),
        }
    return record


def append_audit_record(record: dict[str, Any], path: str | Path | None = None) -> Path:
    out = audit_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    return out


def audit_decision(
    *,
    state: dict[str, Any],
    candidates: list[dict[str, Any]],
    scores: np.ndarray,
    selected_index: int,
    selection_mode: str,
    action: dict[str, Any] | None = None,
    selection_debug: dict[str, Any] | None = None,
    audit_context: dict[str, Any] | None = None,
    path: str | Path | None = None,
    level: str | None = None,
    min_severity: float | None = None,
) -> dict[str, Any] | None:
    record = build_audit_record(
        state=state,
        candidates=candidates,
        scores=scores,
        selected_index=selected_index,
        selection_mode=selection_mode,
        action=action,
        selection_debug=selection_debug,
        audit_context=audit_context,
        level=level,
        min_severity=min_severity,
    )
    if record is not None:
        append_audit_record(record, path=path)
    return record


def append_decision_event(
    *,
    audit_recorded: bool,
    selection_mode: str,
    audit_context: dict[str, Any] | None = None,
    action: dict[str, Any] | None = None,
    path: str | Path | None = None,
) -> Path:
    out = audit_event_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "audit_recorded": bool(audit_recorded),
        "selection_mode": selection_mode,
    }
    if audit_context:
        payload.update(
            {
                "game_id": audit_context.get("game_id"),
                "session_game_index": audit_context.get("session_game_index"),
                "decision_index": audit_context.get("decision_index"),
                "placement_index": audit_context.get("placement_index"),
                "move_count": audit_context.get("move_count"),
                "piece_index": audit_context.get("piece_index"),
                "placement_count": audit_context.get("placement_count"),
                "selected_piece": audit_context.get("selected_piece"),
            }
        )
    if action:
        payload.update(
            {
                "candidate_index": action.get("candidate_index"),
                "candidate_count": action.get("candidate_count"),
                "selection_mode_requested": action.get("selection_mode_requested"),
                "selection_mode_fallback": action.get("selection_mode_fallback"),
                "cc_eval_error": action.get("cc_eval_error"),
            }
        )
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    return out


def severity_bucket(severity: float) -> str:
    if severity < 40:
        return "0-39"
    if severity < 60:
        return "40-59"
    if severity < 80:
        return "60-79"
    return "80-100"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                record["_line_no"] = line_no
                records.append(record)
    return records


def _game_key(row: dict[str, Any]) -> str | None:
    game_id = row.get("game_id")
    if game_id not in (None, ""):
        return f"game:{game_id}"
    session_game_index = row.get("session_game_index")
    if session_game_index is not None:
        return f"session_game:{session_game_index}"
    return None


def summarize_jsonl(path: Path) -> dict[str, Any]:
    records = _load_jsonl(path)
    event_path = path.with_name("decision_events.jsonl")
    events = _load_jsonl(event_path)

    reason_counts: Counter[str] = Counter()
    combo_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter({"40-59": 0, "60-79": 0, "80-100": 0})
    dig_reduction_counts: Counter[str] = Counter()
    severities: list[float] = []
    dig_reductions: list[float] = []
    for record in records:
        reasons = sorted(str(reason) for reason in record.get("reasons", []))
        severity = float(record.get("severity", 0.0) or 0.0)
        reason_counts.update(reasons)
        combo_counts.update(["+".join(reasons) if reasons else "(none)"])
        bucket = severity_bucket(severity)
        if bucket in {"40-59", "60-79", "80-100"}:
            bucket_counts[bucket] += 1
        severities.append(severity)
        dig_reduction = float(record.get("dig_access_reduction", 0.0) or 0.0)
        dig_reductions.append(dig_reduction)
        if dig_reduction > 0:
            dig_reduction_counts.update([f"{dig_reduction:g}"])

    missing_denominator_fields = []
    old_record_keys = set().union(*(record.keys() for record in records)) if records else set()
    for key in ("game_id", "round_id", "decision_index", "placement_index", "move_count", "total_placements", "timestamp"):
        if key not in old_record_keys:
            missing_denominator_fields.append(key)

    total_placements: int | None = len(events) if events else None
    games: int | None = None
    per_game_audit_counts: dict[str, int] = {}
    per_game_max_severity: dict[str, float] = {}
    per_game_top3_severity: dict[str, list[float]] = {}
    if events:
        game_keys = [_game_key(event) for event in events]
        known_game_keys = [key for key in game_keys if key is not None]
        if known_game_keys:
            games = len(set(known_game_keys))
        event_game_keys = set(known_game_keys)
        for key in event_game_keys:
            per_game_audit_counts[key] = 0
            per_game_max_severity[key] = 0.0
            per_game_top3_severity[key] = []
        for record in records:
            key = _game_key(record)
            if key is None:
                continue
            per_game_audit_counts[key] = per_game_audit_counts.get(key, 0) + 1
            severity = float(record.get("severity", 0.0) or 0.0)
            per_game_max_severity[key] = max(float(per_game_max_severity.get(key, 0.0)), severity)
            top = per_game_top3_severity.setdefault(key, [])
            top.append(severity)
            top.sort(reverse=True)
            del top[3:]
    elif records:
        record_game_keys = [_game_key(record) for record in records]
        known_record_game_keys = [key for key in record_game_keys if key is not None]
        if known_record_game_keys:
            games = len(set(known_record_game_keys))
            for key in sorted(set(known_record_game_keys)):
                game_records = [record for record in records if _game_key(record) == key]
                severities_for_game = sorted((float(record.get("severity", 0.0) or 0.0) for record in game_records), reverse=True)
                per_game_audit_counts[key] = len(game_records)
                per_game_max_severity[key] = severities_for_game[0] if severities_for_game else 0.0
                per_game_top3_severity[key] = severities_for_game[:3]

    severity_80_plus_count = sum(1 for severity in severities if severity >= 80.0)
    audit_rate = (len(records) / total_placements) if total_placements else None
    severity_80_plus_rate = (severity_80_plus_count / total_placements) if total_placements else None
    records_per_game = (len(records) / games) if games else None
    placements_per_game = (total_placements / games) if total_placements and games else None

    top20 = sorted(
        records,
        key=lambda record: float(record.get("severity", 0.0) or 0.0),
        reverse=True,
    )[:20]
    top20_dig = sorted(
        records,
        key=lambda record: float(record.get("dig_access_reduction", 0.0) or 0.0),
        reverse=True,
    )[:20]
    def compact_record(record: dict[str, Any]) -> dict[str, Any]:
        return {
            "line_no": int(record.get("_line_no", 0)),
            "severity": float(record.get("severity", 0.0) or 0.0),
            "reasons": record.get("reasons", []),
            "piece": record.get("piece"),
            "selection_mode": record.get("selection_mode"),
            "holes_before": record.get("holes_before"),
            "holes_after": record.get("holes_after"),
            "covered_holes_before": record.get("covered_holes_before"),
            "covered_holes_after": record.get("covered_holes_after"),
            "reachable_holes_before": record.get("reachable_holes_before"),
            "reachable_holes_after": record.get("reachable_holes_after"),
            "dig_access_score_before": record.get("dig_access_score_before"),
            "dig_access_score_after": record.get("dig_access_score_after"),
            "dig_access_reduction": record.get("dig_access_reduction"),
            "i_dependency_before": record.get("i_dependency_before"),
            "i_dependency_after": record.get("i_dependency_after"),
            "selected_candidate": record.get("selected_candidate"),
        }
    return {
        "path": str(path),
        "event_path": str(event_path),
        "event_log_exists": event_path.exists(),
        "exists": path.exists(),
        "games": games,
        "total_placements": total_placements,
        "records": len(records),
        "audit_rate": audit_rate,
        "severity_80_plus_count": severity_80_plus_count,
        "severity_80_plus_rate": severity_80_plus_rate,
        "records_per_game": records_per_game,
        "placements_per_game": placements_per_game,
        "per_game_audit_counts": per_game_audit_counts,
        "per_game_max_severity": per_game_max_severity,
        "per_game_top3_severity": per_game_top3_severity,
        "missing_denominator_fields": missing_denominator_fields,
        "avg_severity": sum(severities) / max(1, len(severities)),
        "max_severity": max(severities) if severities else 0.0,
        "severity_buckets": {key: int(bucket_counts[key]) for key in ("40-59", "60-79", "80-100")},
        "records_by_reason": dict(reason_counts.most_common()),
        "records_by_reason_combination": dict(combo_counts.most_common()),
        "records_by_dig_access_reduction": dict(dig_reduction_counts.most_common()),
        "avg_dig_access_reduction": sum(dig_reductions) / max(1, len(dig_reductions)),
        "top20_highest_severity": [compact_record(record) for record in top20],
        "top20_dig_access_losses": [compact_record(record) for record in top20_dig if float(record.get("dig_access_reduction", 0.0) or 0.0) > 0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Policy V4 live decision audit output.")
    parser.add_argument("--path", default="")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    path = audit_path(args.path or None)
    if args.summary:
        print(json.dumps(summarize_jsonl(path), ensure_ascii=False, indent=2))
        return 0
    print(
        json.dumps(
            {
                "audit_enabled_env": audit_enabled(),
                "audit_level": audit_level(),
                "min_severity": audit_min_severity(),
                "path": str(path),
                "legacy_path": str(DEFAULT_AUDIT_JSONL),
                "exists": path.exists(),
                "records": sum(1 for _ in path.open("r", encoding="utf-8")) if path.exists() else 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
