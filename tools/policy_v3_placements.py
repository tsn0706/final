from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterable


W = 10
H = 40
X_MIN = -3
X_MAX = 12
Y_MIN = -3
Y_MAX = H + 2
SPAWN_X = 3
SPAWN_Y = 20

PIECES = {"I", "O", "T", "S", "Z", "J", "L"}
BOARD_CELLS = set(".IOTSZJLG")

SHAPES: dict[str, list[list[tuple[int, int]]]] = {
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

JLSTZ_CW_CCW_KICKS: dict[str, list[tuple[int, int]]] = {
    "0>1": [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
    "1>0": [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
    "1>2": [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
    "2>1": [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
    "2>3": [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
    "3>2": [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
    "3>0": [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
    "0>3": [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
}

I_SRS_PLUS_KICKS: dict[str, list[tuple[int, int]]] = {
    "0>1": [(0, 0), (-2, 0), (1, 0), (-2, -1), (1, 2)],
    "1>0": [(0, 0), (0, 1), (0, 2), (2, 0), (-1, 0), (2, 1), (-1, -2)],
    "1>2": [(0, 0), (0, -1), (0, -2), (-1, 0), (2, 0), (-1, 2), (2, -1)],
    "2>1": [(0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)],
    "2>3": [(0, 0), (2, 0), (-1, 0), (2, 1), (-1, -2)],
    "3>2": [(0, 0), (0, -1), (0, -2), (-2, 0), (1, 0), (-2, -1), (1, 2)],
    "3>0": [(0, 0), (0, 1), (0, 2), (1, 0), (-2, 0), (1, -2), (-2, 1)],
    "0>3": [(0, 0), (-1, 0), (2, 0), (-1, 2), (2, -1)],
}

JLSTZ_180_KICKS: dict[str, list[tuple[int, int]]] = {
    "0>2": [(0, 0), (0, 1), (1, 1), (-1, 1), (1, 0), (-1, 0)],
    "2>0": [(0, 0), (0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0)],
    "1>3": [(0, 0), (1, 0), (1, 2), (1, 1), (0, 2), (0, 1)],
    "3>1": [(0, 0), (-1, 0), (-1, 2), (-1, 1), (0, 2), (0, 1)],
}

I_180_KICKS: dict[str, list[tuple[int, int]]] = {
    "0>2": [(0, 0), (0, 1), (1, 1), (-1, 1), (1, 0), (-1, 0), (2, 0), (-2, 0)],
    "2>0": [(0, 0), (0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0), (-2, 0), (2, 0)],
    "1>3": [(0, 0), (1, 0), (1, 2), (1, 1), (0, 2), (0, 1), (2, 0)],
    "3>1": [(0, 0), (-1, 0), (-1, 2), (-1, 1), (0, 2), (0, 1), (-2, 0)],
}

O_KICKS: dict[str, list[tuple[int, int]]] = {
    "0>1": [(0, 0)], "1>2": [(0, 0)], "2>3": [(0, 0)], "3>0": [(0, 0)],
    "1>0": [(0, 0)], "2>1": [(0, 0)], "3>2": [(0, 0)], "0>3": [(0, 0)],
    "0>2": [(0, 0)], "2>0": [(0, 0)], "1>3": [(0, 0)], "3>1": [(0, 0)],
}


def normalize_cells(cells: Iterable[Iterable[Any]] | None) -> tuple[tuple[int, int], ...]:
    """Return a deterministic target/candidate cell key."""
    if cells is None:
        return tuple()
    normalized: list[tuple[int, int]] = []
    for cell in cells:
        pair = list(cell)
        if len(pair) != 2:
            raise ValueError(f"Cell must have exactly 2 coordinates: {cell!r}")
        x, y = pair
        normalized.append((int(x), int(y)))
    return tuple(sorted(normalized))


def _shape_cells(piece: str, rotation: int) -> list[tuple[int, int]]:
    if piece not in SHAPES:
        raise ValueError(f"Unsupported piece: {piece!r}")
    raw = SHAPES[piece][rotation % 4]
    box_top = 3 if piece == "I" else (1 if piece == "O" else 2)
    return [(x, box_top - y) for x, y in raw]


def placement_cells(piece: str, x: int, y: int, rotation: int) -> list[tuple[int, int]]:
    return [(x + bx, y + by) for bx, by in _shape_cells(piece, rotation)]


def _board_rows(board: Any) -> list[str] | None:
    if isinstance(board, str):
        rows = board.split("/")
        if len(rows) != H:
            return None
        for row in rows:
            if len(row) != W or set(row) - BOARD_CELLS:
                return None
        return rows

    if not isinstance(board, list) or len(board) != H:
        return None
    rows: list[str] = []
    for row in board:
        if not isinstance(row, list) or len(row) != W:
            return None
        chars: list[str] = []
        for cell in row:
            if cell is None or cell is False or cell == "" or cell == ".":
                chars.append(".")
            elif isinstance(cell, str) and cell in BOARD_CELLS:
                chars.append(cell)
            else:
                chars.append("G")
        rows.append("".join(chars))
    return rows


def _is_valid_position(rows: list[str], piece: str, x: int, y: int, rotation: int) -> bool:
    for bx, by in placement_cells(piece, x, y, rotation):
        if bx < 0 or bx >= W or by < 0 or by >= H:
            return False
        if rows[by][bx] != ".":
            return False
    return True


def _norm_rot(rotation: int) -> int:
    return rotation % 4


def _kick_table(piece: str, from_rotation: int, to_rotation: int) -> list[tuple[int, int]]:
    from_rotation = _norm_rot(from_rotation)
    to_rotation = _norm_rot(to_rotation)
    key = f"{from_rotation}>{to_rotation}"
    delta = (to_rotation - from_rotation + 4) % 4
    if piece == "O":
        return O_KICKS.get(key, [(0, 0)])
    if delta == 2:
        return (I_180_KICKS if piece == "I" else JLSTZ_180_KICKS).get(key, [(0, 0)])
    if piece == "I":
        return I_SRS_PLUS_KICKS.get(key, [(0, 0)])
    return JLSTZ_CW_CCW_KICKS.get(key, [(0, 0)])


def candidate_from_hold_state(state: dict[str, Any], hold: bool) -> dict[str, Any] | None:
    """Resolve the piece that would be placed for a hold/no-hold candidate."""
    current_state = state.get("current_state") or {}
    current_piece = current_state.get("piece") if isinstance(current_state, dict) else state.get("current")
    if not hold:
        if isinstance(current_piece, str) and current_piece in PIECES:
            return {"hold": False, "piece": current_piece}
        return None

    can_hold = state.get("can_hold", state.get("canHold", True))
    if can_hold is False:
        return None

    held = state.get("hold")
    if isinstance(held, str) and held in PIECES:
        return {"hold": True, "piece": held}

    queue = state.get("queue") or []
    if isinstance(queue, list) and queue and isinstance(queue[0], str) and queue[0] in PIECES:
        return {"hold": True, "piece": queue[0]}
    return None


def _spawn_candidate_state(state: dict[str, Any], hold: bool) -> tuple[str, int, int, int] | None:
    base = candidate_from_hold_state(state, hold)
    if base is None:
        return None
    return base["piece"], SPAWN_X, SPAWN_Y, 0


def candidate_spawn_info(state: dict[str, Any], hold: bool) -> dict[str, Any]:
    base = candidate_from_hold_state(state, hold)
    if base is None:
        return {
            "hold": bool(hold),
            "piece": None,
            "x": SPAWN_X,
            "y": SPAWN_Y,
            "rotation": 0,
            "cells": [],
            "valid": False,
        }

    piece = base["piece"]
    rows = _board_rows(state.get("board"))
    cells = placement_cells(piece, SPAWN_X, SPAWN_Y, 0)
    return {
        "hold": bool(hold),
        "piece": piece,
        "x": SPAWN_X,
        "y": SPAWN_Y,
        "rotation": 0,
        "cells": cells,
        "valid": bool(rows is not None and _is_valid_position(rows, piece, SPAWN_X, SPAWN_Y, 0)),
    }


def _reconstruct_path(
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


def _rotation_transition(
    rows: list[str],
    piece: str,
    x: int,
    y: int,
    rotation: int,
    delta: int,
) -> tuple[int, int, int] | None:
    to_rotation = _norm_rot(rotation + delta)
    for kx, ky in _kick_table(piece, rotation, to_rotation):
        nx = x + kx
        ny = y + ky
        if _is_valid_position(rows, piece, nx, ny, to_rotation):
            return nx, ny, to_rotation
    return None


def _reachable_map(rows: list[str], piece: str, hold: bool, include_path: bool = False) -> list[dict[str, Any]]:
    start = (piece, SPAWN_X, SPAWN_Y, 0)
    if not _is_valid_position(rows, piece, SPAWN_X, SPAWN_Y, 0):
        return []

    queue = [start]
    start_key = start[1:]
    visited = {start_key}
    parents: dict[tuple[int, int, int], tuple[tuple[int, int, int], str] | None] = {start_key: None}
    grounded: dict[tuple[tuple[int, int], ...], dict[str, Any]] = {}
    head = 0
    while head < len(queue):
        _, x, y, rotation = queue[head]
        head += 1
        current_key = (x, y, rotation)

        if not _is_valid_position(rows, piece, x, y - 1, rotation):
            cells = placement_cells(piece, x, y, rotation)
            key = normalize_cells(cells)
            if key not in grounded:
                candidate = {
                    "hold": hold,
                    "piece": piece,
                    "rotation": rotation,
                    "x": x,
                    "y": y,
                    "cells": cells,
                }
                if include_path:
                    candidate["reachable_path"] = _reconstruct_path(parents, current_key)
                    candidate["reachable_path_last_state"] = {
                        "piece": piece,
                        "x": x,
                        "y": y,
                        "rotation": rotation,
                    }
                grounded[key] = candidate

        transitions: list[tuple[str, tuple[int, int, int] | None]] = [
            ("LEFT", (x - 1, y, rotation)),
            ("RIGHT", (x + 1, y, rotation)),
            ("SOFT_DROP", (x, y - 1, rotation)),
            ("CW", _rotation_transition(rows, piece, x, y, rotation, 1)),
            ("CCW", _rotation_transition(rows, piece, x, y, rotation, -1)),
            ("ROT_180", _rotation_transition(rows, piece, x, y, rotation, 2)),
        ]

        for action, transition in transitions:
            if transition is None:
                continue
            nx, ny, nr = transition
            key = (nx, ny, nr)
            if key in visited:
                continue
            if not _is_valid_position(rows, piece, nx, ny, nr):
                continue
            visited.add(key)
            parents[key] = (current_key, action)
            queue.append((piece, nx, ny, nr))

    return list(grounded.values())


def reachable_grounded_placements(state: dict[str, Any], hold: bool | None = False, include_path: bool = False) -> list[dict[str, Any]]:
    rows = _board_rows(state.get("board"))
    if rows is None:
        return []

    hold_values = (False, True) if hold is None else (bool(hold),)
    placements: list[dict[str, Any]] = []
    seen: set[tuple[bool, tuple[tuple[int, int], ...]]] = set()
    for hold_value in hold_values:
        start = _spawn_candidate_state(state, hold_value)
        if start is None:
            continue
        piece, _x, _y, _rotation = start
        for candidate in _reachable_map(rows, piece, hold_value, include_path=include_path):
            key = (hold_value, normalize_cells(candidate.get("cells")))
            if key in seen:
                continue
            seen.add(key)
            placements.append(candidate)
    return placements


def is_reachable_placement(state: dict[str, Any], candidate: dict[str, Any]) -> bool:
    hold = bool(candidate.get("hold"))
    expected = normalize_cells(candidate.get("cells") or placement_cells(
        str(candidate.get("piece")),
        int(candidate.get("x")),
        int(candidate.get("y")),
        int(candidate.get("rotation")),
    ))
    for reachable in reachable_grounded_placements(state, hold=hold):
        if normalize_cells(reachable.get("cells")) == expected:
            return True
    return False


def enumerate_grounded_placements(state: dict[str, Any], hold: bool | None = None) -> list[dict[str, Any]]:
    rows = _board_rows(state.get("board"))
    if rows is None:
        return []

    hold_values = (False, True) if hold is None else (bool(hold),)
    placements: list[dict[str, Any]] = []
    seen: set[tuple[bool, str, int, int, int, tuple[tuple[int, int], ...]]] = set()

    for hold_value in hold_values:
        base = candidate_from_hold_state(state, hold_value)
        if base is None:
            continue
        piece = base["piece"]
        for rotation in range(4):
            for x in range(X_MIN, X_MAX + 1):
                for y in range(Y_MIN, Y_MAX + 1):
                    if not _is_valid_position(rows, piece, x, y, rotation):
                        continue
                    if _is_valid_position(rows, piece, x, y - 1, rotation):
                        continue
                    cells = placement_cells(piece, x, y, rotation)
                    normalized = normalize_cells(cells)
                    key = (hold_value, piece, rotation, x, y, normalized)
                    if key in seen:
                        continue
                    seen.add(key)
                    placements.append(
                        {
                            "hold": hold_value,
                            "piece": piece,
                            "rotation": rotation,
                            "x": x,
                            "y": y,
                            "cells": cells,
                        }
                    )
    return placements


def match_expected_cells(
    candidates: list[dict[str, Any]],
    expected_cells: Iterable[Iterable[Any]] | None,
) -> tuple[int, dict[str, Any]] | None:
    expected = normalize_cells(expected_cells)
    if not expected:
        return None
    for index, candidate in enumerate(candidates):
        if normalize_cells(candidate.get("cells")) == expected:
            return index, candidate
    return None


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
    if not isinstance(step, dict):
        return False
    state = step.get("self_state")
    action = step.get("action")
    return isinstance(state, dict) and isinstance(action, dict) and bool(action.get("expectedCells"))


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

    matched = 0
    missing = 0
    candidate_counts: list[int] = []
    examples_missing: list[dict[str, Any]] = []

    for path, line_no, step in reservoir:
        state = step["self_state"]
        action = step["action"]
        candidates = enumerate_grounded_placements(state)
        candidate_counts.append(len(candidates))
        match = match_expected_cells(candidates, action.get("expectedCells"))
        if match is None:
            missing += 1
            if len(examples_missing) < 5:
                examples_missing.append(
                    {
                        "source": f"{path}:{line_no}",
                        "action": {
                            "hold": bool(action.get("hold")),
                            "piece": action.get("piece"),
                            "rotation": action.get("rotation"),
                            "x": action.get("x"),
                            "y": action.get("y"),
                            "expectedCells": action.get("expectedCells"),
                        },
                        "candidate_count": len(candidates),
                    }
                )
            continue
        matched += 1

    sampled = len(reservoir)
    avg_candidates = sum(candidate_counts) / sampled if sampled else 0.0
    return {
        "dataset": str(dataset_input),
        "seed": seed,
        "requested_samples": samples,
        "sampled": sampled,
        "total_rows_seen": total_rows_seen,
        "usable_rows_seen": usable_seen,
        "matched": matched,
        "missing": missing,
        "teacher_label_matching_rate": matched / sampled if sampled else 0.0,
        "avg_candidate_count": avg_candidates,
        "min_candidate_count": min(candidate_counts) if candidate_counts else 0,
        "max_candidate_count": max(candidate_counts) if candidate_counts else 0,
        "examples_missing": examples_missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Policy V3 placement geometry against dataset expectedCells.")
    parser.add_argument("--data", default="dataset", help="Dataset directory or one .jsonl file.")
    parser.add_argument("--samples", type=int, default=1000, help="Random usable dataset rows to validate.")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    result = smoke_validate(Path(args.data), max(1, args.samples), args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["missing"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
