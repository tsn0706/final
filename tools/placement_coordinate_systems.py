from __future__ import annotations

from typing import Any

from tools.policy_v3_placements import placement_cells


HEADTRIS_ROTATION_NAMES = {
    0: "North",
    1: "East",
    2: "South",
    3: "West",
}

# Cold Clear's Rust enum declaration order is North, South, East, West.
HEADTRIS_TO_COLD_CLEAR_ROTATION = {
    0: 0,
    1: 2,
    2: 1,
    3: 3,
}

# Relative cells keyed by Headtris rotation numbers. Values are Cold Clear
# FallingPiece cells relative to its rotation-origin x/y.
COLD_CLEAR_RELATIVE_CELLS: dict[str, dict[int, list[tuple[int, int]]]] = {
    "I": {
        0: [(-1, 0), (0, 0), (1, 0), (2, 0)],
        1: [(0, 1), (0, 0), (0, -1), (0, -2)],
        2: [(-1, 1), (0, 1), (1, 1), (2, 1)],
        3: [(0, 1), (0, 0), (0, -1), (0, -2)],
    },
    "O": {
        0: [(0, 0), (1, 0), (0, 1), (1, 1)],
        1: [(0, -1), (1, -1), (0, 0), (1, 0)],
        2: [(-1, -1), (0, -1), (-1, 0), (0, 0)],
        3: [(-1, 0), (0, 0), (-1, 1), (0, 1)],
    },
    "T": {
        0: [(-1, 0), (0, 0), (1, 0), (0, 1)],
        1: [(0, 1), (0, 0), (0, -1), (1, 0)],
        2: [(1, 0), (0, 0), (-1, 0), (0, -1)],
        3: [(0, -1), (0, 0), (0, 1), (-1, 0)],
    },
    "L": {
        0: [(-1, 0), (0, 0), (1, 0), (1, 1)],
        1: [(0, 1), (0, 0), (0, -1), (1, -1)],
        2: [(1, 0), (0, 0), (-1, 0), (-1, -1)],
        3: [(0, -1), (0, 0), (0, 1), (-1, 1)],
    },
    "J": {
        0: [(-1, 0), (0, 0), (1, 0), (-1, 1)],
        1: [(0, 1), (0, 0), (0, -1), (1, 1)],
        2: [(1, 0), (0, 0), (-1, 0), (1, -1)],
        3: [(0, -1), (0, 0), (0, 1), (-1, -1)],
    },
    "S": {
        0: [(-1, 0), (0, 0), (0, 1), (1, 1)],
        1: [(0, 1), (0, 0), (1, 0), (1, -1)],
        2: [(1, 0), (0, 0), (0, -1), (-1, -1)],
        3: [(0, -1), (0, 0), (-1, 0), (-1, 1)],
    },
    "Z": {
        0: [(-1, 1), (0, 1), (0, 0), (1, 0)],
        1: [(1, 1), (1, 0), (0, 0), (0, -1)],
        2: [(1, -1), (0, -1), (0, 0), (-1, 0)],
        3: [(-1, -1), (-1, 0), (0, 0), (0, 1)],
    },
}


def normalize_cells(cells: Any) -> tuple[tuple[int, int], ...]:
    if cells is None:
        return tuple()
    return tuple(sorted((int(x), int(y)) for x, y in cells))


def headtris_cells(piece: str, x: int, y: int, rotation: int) -> tuple[tuple[int, int], ...]:
    return normalize_cells(placement_cells(piece, int(x), int(y), int(rotation) % 4))


def cold_clear_cells_from_origin(
    piece: str,
    headtris_rotation: int,
    origin_x: int,
    origin_y: int,
) -> tuple[tuple[int, int], ...]:
    relative = COLD_CLEAR_RELATIVE_CELLS[piece][int(headtris_rotation) % 4]
    return normalize_cells((int(origin_x) + dx, int(origin_y) + dy) for dx, dy in relative)


def cold_clear_origin_from_cells(
    piece: str,
    headtris_rotation: int,
    cells: Any,
) -> tuple[int, int] | None:
    expected = set(normalize_cells(cells))
    relative = COLD_CLEAR_RELATIVE_CELLS.get(piece, {}).get(int(headtris_rotation) % 4)
    if len(expected) != 4 or not relative:
        return None
    for cell_x, cell_y in expected:
        for rel_x, rel_y in relative:
            origin = (cell_x - rel_x, cell_y - rel_y)
            if {(origin[0] + rx, origin[1] + ry) for rx, ry in relative} == expected:
                return int(origin[0]), int(origin[1])
    return None


def cold_clear_rotation_from_headtris(headtris_rotation: int) -> int:
    return HEADTRIS_TO_COLD_CLEAR_ROTATION[int(headtris_rotation) % 4]


def assert_headtris_to_cold_clear_cells_match(
    piece: str,
    headtris_rotation: int,
    cells: Any,
) -> tuple[int, int]:
    origin = cold_clear_origin_from_cells(piece, headtris_rotation, cells)
    if origin is None:
        raise ValueError(f"Cannot convert {piece} rot={headtris_rotation} cells={cells!r} to Cold Clear origin.")
    converted = cold_clear_cells_from_origin(piece, headtris_rotation, origin[0], origin[1])
    expected = normalize_cells(cells)
    if converted != expected:
        raise ValueError(
            f"Cold Clear conversion mismatch for {piece} rot={headtris_rotation}: "
            f"expected={expected!r} converted={converted!r} origin={origin!r}"
        )
    return origin
