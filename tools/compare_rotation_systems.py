from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_v3_placements import (
    H,
    I_180_KICKS,
    I_SRS_PLUS_KICKS,
    JLSTZ_180_KICKS,
    JLSTZ_CW_CCW_KICKS,
    O_KICKS,
    SPAWN_X,
    SPAWN_Y,
    W,
)
from tools.placement_coordinate_systems import (
    HEADTRIS_TO_COLD_CLEAR_ROTATION,
    cold_clear_cells_from_origin,
    cold_clear_origin_from_cells,
    headtris_cells,
)


PIECES = ["I", "O", "T", "J", "L", "S", "Z"]
ROTATION_NAMES = {0: "north/spawn", 1: "east/right", 2: "south/two", 3: "west/left"}
TEST_X = 4
TEST_Y = 10


def normalize(cells: list[tuple[int, int]]) -> list[list[int]]:
    return [[int(x), int(y)] for x, y in sorted(cells)]


def cold_clear_cells(piece: str, headtris_rotation: int, origin_x: int, origin_y: int) -> list[tuple[int, int]]:
    return list(cold_clear_cells_from_origin(piece, headtris_rotation, origin_x, origin_y))


def compare_piece_rotation(piece: str, rotation: int) -> dict[str, Any]:
    headtris = list(headtris_cells(piece, TEST_X, TEST_Y, rotation))
    same_xy_cc = cold_clear_cells(piece, rotation, TEST_X, TEST_Y)
    converted_origin = cold_clear_origin_from_cells(piece, rotation, headtris)
    converted_cc = [] if converted_origin is None else cold_clear_cells(piece, rotation, *converted_origin)
    return {
        "piece": piece,
        "rotation": rotation,
        "rotation_name": ROTATION_NAMES[rotation],
        "headtris_xy": [TEST_X, TEST_Y],
        "headtris_cells": normalize(headtris),
        "cold_clear_same_xy_cells": normalize(same_xy_cc),
        "same_xy_match": normalize(headtris) == normalize(same_xy_cc),
        "converted_cold_clear_origin_xy": None if converted_origin is None else [int(converted_origin[0]), int(converted_origin[1])],
        "cold_clear_converted_cells": normalize(converted_cc),
        "converted_match": normalize(headtris) == normalize(converted_cc),
        "headtris_rotation_to_cold_clear_rotation": int(HEADTRIS_TO_COLD_CLEAR_ROTATION[rotation]),
    }


def kick_table_summary() -> dict[str, Any]:
    return {
        "jlstz_cw_ccw": JLSTZ_CW_CCW_KICKS,
        "i_cw_ccw": I_SRS_PLUS_KICKS,
        "jlstz_180": JLSTZ_180_KICKS,
        "i_180": I_180_KICKS,
        "o": O_KICKS,
        "notes": [
            "Headtris/V4 kicks are board-space offsets: +x right, +y up.",
            "JLSTZ CW/CCW table matches Guideline SRS signs in Headtris board coordinates.",
            "I CW/CCW table is a Headtris SRS/SRS+ variant, not identical to Cold Clear's pathfinder table.",
            "180 kicks are Headtris/TETR.IO-like extras; Cold Clear C API evaluator POC scores final placements and does not validate path kicks.",
        ],
    }


def special_checks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    mismatches = [row for row in rows if not row["converted_match"]]
    same_xy_matches = [row for row in rows if row["same_xy_match"]]
    return {
        "board": {
            "width": W,
            "height": H,
            "y_axis": "+y is upward",
            "row_index_0": "bottom row",
        },
        "spawn": {
            "headtris_spawn": {"x": SPAWN_X, "y": SPAWN_Y, "rotation": 0},
            "cold_clear_spawn_from_source": {
                "Row19Or20": "rotation-origin x=4, y=19 or y=20",
                "Row21AndFall": "rotation-origin x=4, y=21 then one downward shift if unobstructed",
            },
            "note": "Spawn origin differs; offline evaluator adapter uses final placement cells, not spawn coordinates.",
        },
        "rotation_enum": {
            "headtris": {"0": "North", "1": "East", "2": "South", "3": "West"},
            "cold_clear_rust_repr_order": {"0": "North", "1": "South", "2": "East", "3": "West"},
            "adapter_mapping": {str(k): v for k, v in HEADTRIS_TO_COLD_CLEAR_ROTATION.items()},
        },
        "coordinate_semantics": {
            "headtris_candidate_x_y": "local 3x3/4x4/2x2 box origin used by blocks(piece,x,y,rot)",
            "cold_clear_x_y": "FallingPiece rotation point / origin used by PieceState::cells",
            "adapter_required": True,
        },
        "i_piece_rotation_center": {
            "same_xy_matches": [row["rotation"] for row in same_xy_matches if row["piece"] == "I"],
            "converted_matches_all_i_rotations": all(row["converted_match"] for row in rows if row["piece"] == "I"),
        },
        "o_piece_offset": {
            "same_xy_matches": [row["rotation"] for row in same_xy_matches if row["piece"] == "O"],
            "converted_matches_all_o_rotations": all(row["converted_match"] for row in rows if row["piece"] == "O"),
        },
        "t_spin_overhang": {
            "t_center_headtris": "current.x + 1, current.y + 1",
            "t_center_cold_clear_after_conversion": "converted Cold Clear origin",
            "geometry_match_after_conversion": all(row["converted_match"] for row in rows if row["piece"] == "T"),
            "detection_note": "Headtris detects T-spins from last rotation/kick and 3-corner rules; cc_score_placement POC receives tspin=None, so evaluator rerank currently does not reproduce T-spin reward unless tspin is supplied later.",
        },
        "converted_mismatch_count": len(mismatches),
        "converted_mismatches": mismatches,
    }


def main() -> int:
    rows = [compare_piece_rotation(piece, rotation) for piece in PIECES for rotation in range(4)]
    payload = {
        "summary": special_checks(rows),
        "piece_rotation_rows": rows,
        "kick_tables": kick_table_summary(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if payload["summary"]["converted_mismatch_count"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
