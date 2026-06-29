from __future__ import annotations

import ctypes
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIB = ROOT / "cold-clear-master" / "target" / "release" / "cold_clear.dll"

CC_I = 0
CC_T = 2
CC_NORTH = 0
CC_WEST = 3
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


Field = (ctypes.c_bool * 10) * 40


def bind(lib: ctypes.CDLL) -> None:
    lib.cc_default_weights.argtypes = [ctypes.POINTER(CCWeights)]
    lib.cc_default_weights.restype = None
    lib.cc_score_placement.argtypes = [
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
    lib.cc_score_placement.restype = ctypes.c_bool


def make_field(filled: set[tuple[int, int]] | None = None) -> Field:
    field = Field()
    for x, y in filled or set():
        field[y][x] = True
    return field


def score(
    lib: ctypes.CDLL,
    weights: CCWeights,
    field: Field,
    *,
    piece: int,
    rotation: int,
    x: int,
    y: int,
    move_time: int = 0,
) -> tuple[bool, CCEvalResult]:
    result = CCEvalResult()
    queue = (ctypes.c_int * 1)(CC_T)
    returned = lib.cc_score_placement(
        ctypes.byref(weights),
        ctypes.byref(field),
        piece,
        rotation,
        x,
        y,
        CC_NONE_TSPIN_STATUS,
        False,
        0,
        None,
        queue,
        len(queue),
        move_time,
        ctypes.byref(result),
    )
    return bool(returned), result


def describe(name: str, returned: bool, result: CCEvalResult) -> None:
    print(
        name,
        {
            "returned": returned,
            "ok": bool(result.ok),
            "locked_out": bool(result.locked_out),
            "value": int(result.value),
            "reward": int(result.reward),
            "attack": int(result.attack),
            "total_value": int(result.total_value),
            "cleared_count": int(result.cleared_count),
            "perfect_clear": bool(result.perfect_clear),
            "b2b": bool(result.b2b),
            "combo": int(result.combo),
        },
    )


def main() -> None:
    lib_path = Path(os.environ.get("COLD_CLEAR_LIB") or DEFAULT_LIB)
    if not lib_path.exists():
        raise FileNotFoundError(f"Cold Clear DLL not found: {lib_path}")

    lib = ctypes.CDLL(str(lib_path))
    bind(lib)

    weights = CCWeights()
    lib.cc_default_weights(ctypes.byref(weights))

    empty = make_field()
    ordinary_returned, ordinary = score(
        lib, weights, empty, piece=CC_I, rotation=CC_NORTH, x=4, y=0
    )
    vertical_returned, vertical = score(
        lib, weights, empty, piece=CC_I, rotation=CC_WEST, x=4, y=1
    )

    tetris_setup = {(x, y) for y in range(4) for x in range(9)}
    tetris_field = make_field(tetris_setup)
    tetris_returned, tetris = score(
        lib, weights, tetris_field, piece=CC_I, rotation=CC_WEST, x=9, y=1
    )

    invalid_returned, invalid = score(
        lib, weights, empty, piece=CC_I, rotation=CC_NORTH, x=0, y=0
    )

    describe("empty_ordinary_i", ordinary_returned, ordinary)
    describe("empty_vertical_i", vertical_returned, vertical)
    describe("four_line_i", tetris_returned, tetris)
    describe("invalid_i", invalid_returned, invalid)

    assert ordinary_returned and ordinary.ok
    assert vertical_returned and vertical.ok
    assert tetris_returned and tetris.ok
    assert tetris.cleared_count == 4
    assert tetris.total_value > ordinary.total_value
    assert not invalid_returned and not invalid.ok

    print("POC checks passed")


if __name__ == "__main__":
    main()
