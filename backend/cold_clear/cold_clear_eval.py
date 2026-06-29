from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

from tools.policy_v4_features import BOARD_HEIGHT, BOARD_WIDTH, board_rows
from tools.placement_coordinate_systems import (
    cold_clear_origin_from_cells,
    cold_clear_rotation_from_headtris,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIB = ROOT / "cold-clear-master" / "target" / "release" / "cold_clear.dll"

PIECE_TO_CC = {"I": 0, "O": 1, "T": 2, "L": 3, "J": 4, "S": 5, "Z": 6}
CC_NONE_TSPIN_STATUS = 0


class CCWeights(ctypes.Structure):
    _fields_ = [
        ("back_to_back", ctypes.c_int32),
        ("bumpiness", ctypes.c_int32),
        ("bumpiness_sq", ctypes.c_int32),
        ("row_transitions", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("top_half", ctypes.c_int32),
        ("top_quarter", ctypes.c_int32),
        ("jeopardy", ctypes.c_int32),
        ("cavity_cells", ctypes.c_int32),
        ("cavity_cells_sq", ctypes.c_int32),
        ("overhang_cells", ctypes.c_int32),
        ("overhang_cells_sq", ctypes.c_int32),
        ("covered_cells", ctypes.c_int32),
        ("covered_cells_sq", ctypes.c_int32),
        ("tslot", ctypes.c_int32 * 4),
        ("well_depth", ctypes.c_int32),
        ("max_well_depth", ctypes.c_int32),
        ("well_column", ctypes.c_int32 * 10),
        ("b2b_clear", ctypes.c_int32),
        ("clear1", ctypes.c_int32),
        ("clear2", ctypes.c_int32),
        ("clear3", ctypes.c_int32),
        ("clear4", ctypes.c_int32),
        ("tspin1", ctypes.c_int32),
        ("tspin2", ctypes.c_int32),
        ("tspin3", ctypes.c_int32),
        ("mini_tspin1", ctypes.c_int32),
        ("mini_tspin2", ctypes.c_int32),
        ("perfect_clear", ctypes.c_int32),
        ("combo_garbage", ctypes.c_int32),
        ("move_time", ctypes.c_int32),
        ("wasted_t", ctypes.c_int32),
        ("use_bag", ctypes.c_bool),
        ("timed_jeopardy", ctypes.c_bool),
        ("stack_pc_damage", ctypes.c_bool),
    ]


class CCEvalResult(ctypes.Structure):
    _fields_ = [
        ("ok", ctypes.c_bool),
        ("locked_out", ctypes.c_bool),
        ("value", ctypes.c_int32),
        ("spike", ctypes.c_int32),
        ("reward", ctypes.c_int32),
        ("attack", ctypes.c_int32),
        ("total_value", ctypes.c_int32),
        ("garbage_sent", ctypes.c_int32),
        ("cleared_count", ctypes.c_int32),
        ("placement_kind", ctypes.c_int32),
        ("perfect_clear", ctypes.c_bool),
        ("b2b", ctypes.c_bool),
        ("combo", ctypes.c_uint32),
    ]


Field = (ctypes.c_bool * BOARD_WIDTH) * BOARD_HEIGHT


def _lib_path(path: str | Path | None = None) -> Path:
    if path:
        return Path(path)
    env = os.getenv("COLD_CLEAR_LIB")
    return Path(env) if env else DEFAULT_LIB


def _field_from_state(state: dict[str, Any]) -> Field | None:
    rows = board_rows(state.get("board"))
    if rows is None:
        return None
    field = Field()
    for y, row in enumerate(rows[:BOARD_HEIGHT]):
        for x, cell in enumerate(row[:BOARD_WIDTH]):
            field[y][x] = cell != "."
    return field


class ColdClearEvaluator:
    def __init__(self, lib_path: str | Path | None = None) -> None:
        path = _lib_path(lib_path)
        if not path.exists():
            raise FileNotFoundError(f"Cold Clear library not found: {path}")
        self.lib_path = path
        self.lib = ctypes.CDLL(str(path))
        self.weights = CCWeights()
        self._bind()
        self.lib.cc_default_weights(ctypes.byref(self.weights))

    def _bind(self) -> None:
        self.lib.cc_default_weights.argtypes = [ctypes.POINTER(CCWeights)]
        self.lib.cc_default_weights.restype = None
        self.lib.cc_score_placement.argtypes = [
            ctypes.POINTER(CCWeights),
            ctypes.POINTER(Field),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.c_bool,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(CCEvalResult),
        ]
        self.lib.cc_score_placement.restype = ctypes.c_bool

    def score_candidate(self, state: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
        field = _field_from_state(state)
        piece = candidate.get("piece")
        if field is None or piece not in PIECE_TO_CC:
            return {"ok": False, "error": "invalid_state_or_piece"}
        rotation = int(candidate.get("rotation", 0)) % 4
        origin = cold_clear_origin_from_cells(str(piece), rotation, candidate.get("cells"))
        if origin is None:
            return {"ok": False, "error": "cannot_convert_candidate_origin"}

        queue_values = []
        current = state.get("current")
        if isinstance(current, str) and current in PIECE_TO_CC:
            queue_values.append(PIECE_TO_CC[current])
        for queued in state.get("queue") or []:
            if isinstance(queued, str) and queued in PIECE_TO_CC:
                queue_values.append(PIECE_TO_CC[queued])
        queue_arr = (ctypes.c_int * len(queue_values))(*queue_values) if queue_values else None

        hold_piece = state.get("hold")
        hold_ptr = None
        if isinstance(hold_piece, str) and hold_piece in PIECE_TO_CC:
            hold_val = ctypes.c_int(PIECE_TO_CC[hold_piece])
            hold_ptr = ctypes.pointer(hold_val)

        result = CCEvalResult()
        returned = self.lib.cc_score_placement(
            ctypes.byref(self.weights),
            ctypes.byref(field),
            PIECE_TO_CC[str(piece)],
            cold_clear_rotation_from_headtris(rotation),
            int(origin[0]),
            int(origin[1]),
            CC_NONE_TSPIN_STATUS,
            bool(state.get("b2b", False)),
            max(0, int(state.get("combo") or 0)),
            hold_ptr,
            queue_arr,
            len(queue_values),
            len(candidate.get("reachable_path") or []),
            ctypes.byref(result),
        )
        return {
            "returned": bool(returned),
            "ok": bool(result.ok),
            "locked_out": bool(result.locked_out),
            "value": int(result.value),
            "spike": int(result.spike),
            "reward": int(result.reward),
            "attack": int(result.attack),
            "total_value": int(result.total_value),
            "garbage_sent": int(result.garbage_sent),
            "cleared_count": int(result.cleared_count),
            "placement_kind": int(result.placement_kind),
            "perfect_clear": bool(result.perfect_clear),
            "b2b": bool(result.b2b),
            "combo": int(result.combo),
        }
