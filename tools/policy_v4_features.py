from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_v3_placements import (
    H as BOARD_HEIGHT,
    PIECES,
    SPAWN_X,
    SPAWN_Y,
    W as BOARD_WIDTH,
    _is_valid_position,
    _board_rows as placement_board_rows,
    placement_cells,
)


PIECE_ORDER = ["I", "O", "T", "S", "Z", "J", "L"]
PIECE_TO_INDEX = {piece: index for index, piece in enumerate(PIECE_ORDER)}
QUEUE_PREVIEW = 5
PENDING_QUEUE_PREVIEW = 5
BOARD_CHANNELS = 8
META_DIM = 57
BOARD_CELLS = set(".IOTSZJLG")
SPAWN_ROWS = range(20, 24)
DANGER_ROWS = range(16, 24)

BOARD_CHANNEL_INDEX = {
    "occupied": 0,
    "garbage": 1,
    "hole_mask": 2,
    "surface_mask": 3,
    "ghost": 4,
    "spawn_zone": 5,
    "danger_zone": 6,
    "height_map": 7,
}

META_INDEX = {
    "current_piece": (0, 7),
    "hold_piece": (7, 15),
    "next_queue": (15, 50),
    "combo": (50, 51),
    "b2b": (51, 52),
    "pending_queue": (52, 57),
}


def one_hot(index: int | None, size: int) -> list[float]:
    values = [0.0] * size
    if index is not None and 0 <= index < size:
        values[index] = 1.0
    return values


def piece_index(piece: Any) -> int | None:
    return PIECE_TO_INDEX.get(piece) if isinstance(piece, str) else None


def board_rows(board: Any) -> list[str] | None:
    rows = placement_board_rows(board)
    if rows is None:
        return None
    return rows


def _column_heights(rows: list[str]) -> list[int]:
    heights = [0] * BOARD_WIDTH
    for x in range(BOARD_WIDTH):
        for y in range(BOARD_HEIGHT - 1, -1, -1):
            if rows[y][x] != ".":
                heights[x] = y + 1
                break
    return heights


def _current_piece(state: dict[str, Any]) -> str | None:
    current = state.get("current")
    current_state = state.get("current_state") or {}
    if current is None and isinstance(current_state, dict):
        current = current_state.get("piece")
    return current if isinstance(current, str) and current in PIECES else None


def _current_transform(state: dict[str, Any]) -> tuple[str, int, int, int] | None:
    current_state = state.get("current_state") or {}
    piece = _current_piece(state)
    if piece is None:
        return None
    if not isinstance(current_state, dict):
        current_state = {}
    x = int(current_state.get("x", SPAWN_X))
    y = int(current_state.get("y", SPAWN_Y))
    rotation = int(current_state.get("rotation", 0)) % 4
    return piece, x, y, rotation


def _ghost_cells(rows: list[str], state: dict[str, Any]) -> list[tuple[int, int]]:
    transform = _current_transform(state)
    if transform is None:
        return []
    piece, x, y, rotation = transform
    if not _is_valid_position(rows, piece, x, y, rotation):
        x, y, rotation = SPAWN_X, SPAWN_Y, 0
        if not _is_valid_position(rows, piece, x, y, rotation):
            return []
    while _is_valid_position(rows, piece, x, y - 1, rotation):
        y -= 1
    return placement_cells(piece, x, y, rotation)


def board_channels(board: Any, state: dict[str, Any] | None = None) -> np.ndarray | None:
    rows = board_rows(board)
    if rows is None:
        return None

    state = state or {}
    heights = _column_heights(rows)
    out = np.zeros((BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH), dtype=np.float32)

    for y, row in enumerate(rows):
        if y in SPAWN_ROWS:
            out[BOARD_CHANNEL_INDEX["spawn_zone"], y, :] = 1.0
        if y in DANGER_ROWS:
            out[BOARD_CHANNEL_INDEX["danger_zone"], y, :] = 1.0
        for x, cell in enumerate(row):
            if cell == ".":
                continue
            out[BOARD_CHANNEL_INDEX["occupied"], y, x] = 1.0
            if cell == "G":
                out[BOARD_CHANNEL_INDEX["garbage"], y, x] = 1.0

    for x, height in enumerate(heights):
        if height <= 0:
            continue
        out[BOARD_CHANNEL_INDEX["surface_mask"], height - 1, x] = 1.0
        out[BOARD_CHANNEL_INDEX["height_map"], :height, x] = 1.0
        for y in range(height):
            if rows[y][x] == ".":
                out[BOARD_CHANNEL_INDEX["hole_mask"], y, x] = 1.0

    for x, y in _ghost_cells(rows, state):
        if 0 <= x < BOARD_WIDTH and 0 <= y < BOARD_HEIGHT:
            out[BOARD_CHANNEL_INDEX["ghost"], y, x] = 1.0

    return out


def _pending_queue_values(state: dict[str, Any]) -> list[float]:
    raw = (
        state.get("pending_garbage_queue")
        or state.get("pendingGarbageQueue")
        or state.get("incoming_garbage_queue")
        or state.get("garbage_queue")
        or []
    )
    if not isinstance(raw, list):
        raw = []
    values: list[float] = []
    for item in raw[:PENDING_QUEUE_PREVIEW]:
        try:
            values.append(float(item))
        except (TypeError, ValueError):
            values.append(0.0)
    while len(values) < PENDING_QUEUE_PREVIEW:
        values.append(0.0)
    return values


def build_meta(state: dict[str, Any]) -> np.ndarray | None:
    current_idx = piece_index(_current_piece(state))
    if current_idx is None:
        return None

    hold_idx = piece_index(state.get("hold"))
    hold_features = one_hot(0 if hold_idx is None else hold_idx + 1, 8)

    queue_features: list[float] = []
    queue = state.get("queue") or []
    if not isinstance(queue, list):
        queue = []
    for piece in queue[:QUEUE_PREVIEW]:
        queue_features.extend(one_hot(piece_index(piece), 7))
    while len(queue_features) < QUEUE_PREVIEW * 7:
        queue_features.extend([0.0] * 7)

    try:
        combo = float(state.get("combo") or 0.0)
    except (TypeError, ValueError):
        combo = 0.0

    try:
        b2b = float(state.get("b2b_count"))
    except (TypeError, ValueError):
        b2b = 1.0 if state.get("b2b") else 0.0

    values = (
        one_hot(current_idx, 7)
        + hold_features
        + queue_features
        + [combo, b2b]
        + _pending_queue_values(state)
    )
    if len(values) != META_DIM:
        raise ValueError(f"Policy V4 meta dim mismatch: expected {META_DIM}, got {len(values)}")
    return np.asarray(values, dtype=np.float32)


def build_board_meta(state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    board = board_channels(state.get("board"), state)
    meta = build_meta(state)
    if board is None or meta is None:
        return None
    return board, meta
