from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_v3_placements import (  # noqa: E402
    _board_rows,
    _is_valid_position,
    _rotation_transition,
    candidate_from_hold_state,
    enumerate_grounded_placements,
    match_expected_cells,
    normalize_cells,
    placement_cells,
)


SOURCE_RE = re.compile(r"^(?P<path>.+):(?P<line>\d+)$")
SPAWN_X = 3
SPAWN_Y = 20


def normalized_cells_text(cells: Any) -> str:
    return ";".join(f"{x},{y}" for x, y in normalize_cells(cells))


def cell_diff_score(a: Any, b: Any) -> int:
    return len(set(normalize_cells(a)) ^ set(normalize_cells(b)))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            rows.append(json.loads(text))
    return rows


def load_step(source_file: str) -> dict[str, Any] | None:
    match = SOURCE_RE.match(source_file)
    if not match:
        return None
    path = Path(match.group("path"))
    if not path.is_absolute():
        path = ROOT / path
    line_no = int(match.group("line"))
    with path.open("r", encoding="utf-8") as fh:
        for current_line, line in enumerate(fh, 1):
            if current_line == line_no:
                return json.loads(line)
    return None


def reconstruct_path(
    parents: dict[tuple[int, int, int], tuple[tuple[int, int, int], str] | None],
    key: tuple[int, int, int],
) -> list[str]:
    path: list[str] = []
    current = key
    while parents.get(current) is not None:
        previous, action = parents[current]  # type: ignore[misc]
        path.append(action)
        current = previous
    path.reverse()
    return path


def bfs_states(rows: list[str], piece: str) -> tuple[set[tuple[int, int, int]], dict[tuple[int, int, int], tuple[tuple[int, int, int], str] | None]]:
    start = (SPAWN_X, SPAWN_Y, 0)
    if not _is_valid_position(rows, piece, *start):
        return set(), {}

    queue: deque[tuple[int, int, int]] = deque([start])
    visited = {start}
    parents: dict[tuple[int, int, int], tuple[tuple[int, int, int], str] | None] = {start: None}
    while queue:
        x, y, rotation = queue.popleft()
        transitions: list[tuple[str, tuple[int, int, int] | None]] = [
            ("LEFT", (x - 1, y, rotation)),
            ("RIGHT", (x + 1, y, rotation)),
            ("SOFT_DROP", (x, y - 1, rotation)),
            ("CW", _rotation_transition(rows, piece, x, y, rotation, 1)),
            ("CCW", _rotation_transition(rows, piece, x, y, rotation, -1)),
            ("ROT_180", _rotation_transition(rows, piece, x, y, rotation, 2)),
        ]
        for action, nxt in transitions:
            if nxt is None:
                continue
            nx, ny, nr = nxt
            key = (nx, ny, nr)
            if key in visited:
                continue
            if not _is_valid_position(rows, piece, nx, ny, nr):
                continue
            visited.add(key)
            parents[key] = ((x, y, rotation), action)
            queue.append(key)
    return visited, parents


def state_summary(piece: str, key: tuple[int, int, int], expected_cells: Any, parents: dict[tuple[int, int, int], tuple[tuple[int, int, int], str] | None] | None = None) -> dict[str, Any]:
    x, y, rotation = key
    cells = placement_cells(piece, x, y, rotation)
    result = {
        "x": x,
        "y": y,
        "rotation": rotation,
        "cells": cells,
        "normalized": normalized_cells_text(cells),
        "cellDiffScore": cell_diff_score(cells, expected_cells),
    }
    if parents is not None and key in parents:
        path = reconstruct_path(parents, key)
        result["path_length"] = len(path)
        result["path"] = path
    return result


def incoming_move_checks(rows: list[str], piece: str, target: tuple[int, int, int]) -> dict[str, Any]:
    x, y, rotation = target
    checks = {
        "from_left_via_right": (x - 1, y, rotation),
        "from_right_via_left": (x + 1, y, rotation),
        "from_above_via_soft_drop": (x, y + 1, rotation),
    }
    result: dict[str, Any] = {}
    for name, key in checks.items():
        result[name] = {
            "state": {"x": key[0], "y": key[1], "rotation": key[2]},
            "valid": _is_valid_position(rows, piece, *key),
        }
    return result


def analyze_case(row: dict[str, Any]) -> dict[str, Any]:
    step = load_step(str(row.get("source_file") or ""))
    if not isinstance(step, dict):
        return {"source_file": row.get("source_file"), "error": "source_step_not_found"}

    state = step.get("self_state") or {}
    action = step.get("action") or {}
    expected_cells = action.get("expectedCells")
    grounded = enumerate_grounded_placements(state)
    match = match_expected_cells(grounded, expected_cells)
    if match is None:
        return {"source_file": row.get("source_file"), "error": "grounded_teacher_not_found"}

    _index, teacher = match
    teacher_hold = bool(teacher.get("hold"))
    base = candidate_from_hold_state(state, teacher_hold)
    rows = _board_rows(state.get("board"))
    if rows is None or base is None:
        return {"source_file": row.get("source_file"), "error": "invalid_state_or_piece"}

    piece = base["piece"]
    target = (int(teacher["x"]), int(teacher["y"]), int(teacher["rotation"]))
    visited, parents = bfs_states(rows, piece)
    same_rotation = [key for key in visited if key[2] == target[2]]
    same_x_rotation = [key for key in same_rotation if key[0] == target[0]]
    closest = sorted(
        (state_summary(piece, key, expected_cells, parents) for key in visited),
        key=lambda item: (item["cellDiffScore"], item["path_length"], item["x"], item["y"]),
    )[:10]
    closest_same_rotation = sorted(
        (state_summary(piece, key, expected_cells, parents) for key in same_rotation),
        key=lambda item: (item["cellDiffScore"], item["path_length"], item["x"], item["y"]),
    )[:10]

    return {
        "source_file": row.get("source_file"),
        "sample_index": row.get("sample_index"),
        "current_piece": row.get("current_piece"),
        "hold_piece": row.get("hold_piece"),
        "action": {
            "source": action.get("source"),
            "hold": bool(action.get("hold")),
            "piece": action.get("piece"),
            "rotation": action.get("rotation"),
            "x": action.get("x"),
            "y": action.get("y"),
        },
        "teacher": {
            "hold": teacher_hold,
            "piece": piece,
            "x": target[0],
            "y": target[1],
            "rotation": target[2],
            "cells": teacher.get("cells"),
            "normalized": normalized_cells_text(expected_cells),
        },
        "spawn_valid": _is_valid_position(rows, piece, SPAWN_X, SPAWN_Y, 0),
        "target_position_valid": _is_valid_position(rows, piece, *target),
        "target_is_grounded": not _is_valid_position(rows, piece, target[0], target[1] - 1, target[2]),
        "target_state_visited": target in visited,
        "visited_state_count": len(visited),
        "same_rotation_visited_count": len(same_rotation),
        "same_x_rotation_visited_y_values": sorted(key[1] for key in same_x_rotation),
        "incoming_move_checks": incoming_move_checks(rows, piece, target),
        "closest_visited": closest,
        "closest_visited_same_rotation": closest_same_rotation,
    }


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cases": len(cases),
        "target_state_visited": dict(Counter(str(case.get("target_state_visited")) for case in cases)),
        "spawn_valid": dict(Counter(str(case.get("spawn_valid")) for case in cases)),
        "target_position_valid": dict(Counter(str(case.get("target_position_valid")) for case in cases)),
        "target_is_grounded": dict(Counter(str(case.get("target_is_grounded")) for case in cases)),
        "current_piece_counts": dict(Counter(case.get("current_piece") for case in cases)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze BFS frontier for Policy V3 reachable teacher mismatches.")
    parser.add_argument("--missing-log", default="logs/policy_v3_reachable_missing.jsonl")
    parser.add_argument("--out", default="reports/benchmarks/policy_v3_bfs_frontier_analysis.json")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.missing_log))
    rows = [row for row in rows if row.get("missing_reason") == "teacher_label_missing"]
    cases = [analyze_case(row) for row in rows]
    report = {
        "missing_log": args.missing_log,
        "summary": summarize(cases),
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
