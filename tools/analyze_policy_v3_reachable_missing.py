from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_v3_placements import (  # noqa: E402
    candidate_spawn_info,
    enumerate_grounded_placements,
    match_expected_cells,
    normalize_cells,
    reachable_grounded_placements,
)


SOURCE_RE = re.compile(r"^(?P<path>.+):(?P<line>\d+)$")


def normalized_cells_text(cells: Any) -> str:
    return ";".join(f"{x},{y}" for x, y in normalize_cells(cells))


def cell_diff_score(a: Any, b: Any) -> int:
    return len(set(normalize_cells(a)) ^ set(normalize_cells(b)))


def candidate_summary(candidate: dict[str, Any] | None, expected_cells: Any = None) -> dict[str, Any] | None:
    if candidate is None:
        return None
    cells = candidate.get("cells") or []
    result = {
        "hold": bool(candidate.get("hold")),
        "piece": candidate.get("piece"),
        "rotation": candidate.get("rotation"),
        "x": candidate.get("x"),
        "y": candidate.get("y"),
        "cells": cells,
        "normalized": normalized_cells_text(cells),
        "reachable_path": candidate.get("reachable_path"),
        "reachable_path_length": len(candidate.get("reachable_path") or []),
        "reachable_path_last_state": candidate.get("reachable_path_last_state"),
    }
    if expected_cells is not None:
        result["cellDiffScore"] = cell_diff_score(cells, expected_cells)
    return result


def nearest_candidates(
    candidates: list[dict[str, Any]],
    expected_cells: Any,
    *,
    limit: int = 10,
    hold: bool | None = None,
    piece: str | None = None,
    rotation: int | None = None,
) -> list[dict[str, Any]]:
    filtered = []
    for candidate in candidates:
        if hold is not None and bool(candidate.get("hold")) != hold:
            continue
        if piece is not None and candidate.get("piece") != piece:
            continue
        if rotation is not None and int(candidate.get("rotation", -1)) != int(rotation):
            continue
        filtered.append(candidate)

    summaries = [candidate_summary(candidate, expected_cells) for candidate in filtered]
    summaries = [item for item in summaries if item is not None]
    summaries.sort(
        key=lambda item: (
            item["cellDiffScore"],
            str(item.get("piece")),
            int(item.get("rotation") or 0),
            int(item.get("x") or 0),
            int(item.get("y") or 0),
        )
    )
    return summaries[:limit]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise SystemExit(f"Missing log file: {path}")
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
        if isinstance(row, dict):
            rows.append(row)
    return rows


def load_step_from_source(source_file: str) -> dict[str, Any] | None:
    match = SOURCE_RE.match(source_file)
    if not match:
        return None
    path = Path(match.group("path"))
    line_no = int(match.group("line"))
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as fh:
        for current_line_no, line in enumerate(fh, 1):
            if current_line_no == line_no:
                return json.loads(line)
    return None


def analyze_row(row: dict[str, Any]) -> dict[str, Any]:
    source_file = str(row.get("source_file") or "")
    step = load_step_from_source(source_file)
    if not isinstance(step, dict):
        return {
            "source_file": source_file,
            "sample_index": row.get("sample_index"),
            "error": "source_step_not_found",
        }

    state = step.get("self_state") or {}
    action = step.get("action") or {}
    expected_cells = action.get("expectedCells")
    grounded = enumerate_grounded_placements(state)
    reachable = reachable_grounded_placements(state, hold=None, include_path=True)
    grounded_match = match_expected_cells(grounded, expected_cells)
    reachable_match = match_expected_cells(reachable, expected_cells)
    grounded_candidate = grounded_match[1] if grounded_match else None
    teacher_hold = bool(grounded_candidate.get("hold")) if grounded_candidate else bool(action.get("hold"))
    teacher_piece = grounded_candidate.get("piece") if grounded_candidate else action.get("piece")
    teacher_rotation = grounded_candidate.get("rotation") if grounded_candidate else action.get("rotation")

    same_hold_piece = [
        candidate for candidate in reachable
        if bool(candidate.get("hold")) == teacher_hold and candidate.get("piece") == teacher_piece
    ]
    same_hold_piece_rotation = [
        candidate for candidate in same_hold_piece
        if int(candidate.get("rotation", -1)) == int(teacher_rotation if teacher_rotation is not None else -2)
    ]

    return {
        "source_file": source_file,
        "sample_index": row.get("sample_index"),
        "current_piece": row.get("current_piece"),
        "hold_piece": row.get("hold_piece"),
        "queue_head": (row.get("queue") or [])[:5],
        "missing_reason": row.get("missing_reason"),
        "teacher_expected_cells": expected_cells,
        "teacher_normalized": normalized_cells_text(expected_cells),
        "action": {
            "source": action.get("source"),
            "hold": bool(action.get("hold")),
            "piece": action.get("piece"),
            "rotation": action.get("rotation"),
            "x": action.get("x"),
            "y": action.get("y"),
        },
        "current_spawn_info": candidate_spawn_info(state, hold=False),
        "hold_spawn_info": candidate_spawn_info(state, hold=True),
        "grounded_candidate_count": len(grounded),
        "reachable_candidate_count": len(reachable),
        "grounded_contains_teacher": grounded_match is not None,
        "reachable_contains_teacher": reachable_match is not None,
        "grounded_teacher": candidate_summary(grounded_candidate, expected_cells),
        "reachable_same_hold_piece_count": len(same_hold_piece),
        "reachable_same_hold_piece_rotation_count": len(same_hold_piece_rotation),
        "nearest_reachable": nearest_candidates(reachable, expected_cells),
        "nearest_reachable_same_hold_piece": nearest_candidates(
            reachable,
            expected_cells,
            hold=teacher_hold,
            piece=teacher_piece,
        ),
        "nearest_reachable_same_hold_piece_rotation": nearest_candidates(
            reachable,
            expected_cells,
            hold=teacher_hold,
            piece=teacher_piece,
            rotation=teacher_rotation,
        ),
    }


def summarize(cases: list[dict[str, Any]], all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "input_rows": len(all_rows),
        "analyzed_teacher_label_missing": len(cases),
        "all_missing_reason_counts": dict(Counter(row.get("missing_reason") for row in all_rows)),
        "analyzed_current_piece_counts": dict(Counter(case.get("current_piece") for case in cases)),
        "analyzed_hold_piece_counts": dict(Counter(case.get("hold_piece") for case in cases)),
        "grounded_contains_teacher_counts": dict(Counter(str(case.get("grounded_contains_teacher")) for case in cases)),
        "reachable_contains_teacher_counts": dict(Counter(str(case.get("reachable_contains_teacher")) for case in cases)),
        "hold_spawn_valid_counts": dict(Counter(str((case.get("hold_spawn_info") or {}).get("valid")) for case in cases)),
        "same_hold_piece_reachable_counts": dict(Counter(str(case.get("reachable_same_hold_piece_count", 0) > 0) for case in cases)),
        "same_hold_piece_rotation_reachable_counts": dict(
            Counter(str(case.get("reachable_same_hold_piece_rotation_count", 0) > 0) for case in cases)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Policy V3 reachable teacher-missing cases.")
    parser.add_argument("--missing-log", default="logs/policy_v3_reachable_missing.jsonl")
    parser.add_argument("--out", default="reports/benchmarks/policy_v3_reachable_missing_analysis.json")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.missing_log))
    teacher_missing_rows = [row for row in rows if row.get("missing_reason") == "teacher_label_missing"]
    cases = [analyze_row(row) for row in teacher_missing_rows]
    report = {
        "missing_log": args.missing_log,
        "summary": summarize(cases, rows),
        "cases": cases,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"output: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
