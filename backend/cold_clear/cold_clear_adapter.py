from __future__ import annotations

import ctypes
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FROZEN = getattr(sys, "frozen", False)
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
PROJECT_DIR = BUNDLE_DIR if FROZEN else Path(__file__).resolve().parents[2]
ADAPTER_DIR = BUNDLE_DIR / "backend" / "cold_clear" if FROZEN else Path(__file__).resolve().parent
OUTPUT_DIR = Path(sys.executable).resolve().parent if FROZEN else PROJECT_DIR
LOGS_DIR = OUTPUT_DIR / "logs"
CC_DEBUG_LOG = LOGS_DIR / "cold_clear_debug.log"
LEGACY_CC_DEBUG_LOG = OUTPUT_DIR / "cold_clear_debug.log"
PIECE_TO_CC = {"I": 0, "O": 1, "T": 2, "L": 3, "J": 4, "S": 5, "Z": 6}
CC_TO_PIECE = {v: k for k, v in PIECE_TO_CC.items()}
CC_MOVE_PROVIDED = 0
CC_WAITING = 1
CC_BOT_DEAD = 2


def _migrate_legacy_debug_log() -> None:
    if LEGACY_CC_DEBUG_LOG == CC_DEBUG_LOG or not LEGACY_CC_DEBUG_LOG.exists():
        return
    LOGS_DIR.mkdir(exist_ok=True)
    if CC_DEBUG_LOG.exists():
        with LEGACY_CC_DEBUG_LOG.open("r", encoding="utf-8", errors="replace") as src:
            with CC_DEBUG_LOG.open("a", encoding="utf-8") as dst:
                dst.write(src.read())
                dst.write("\n")
        LEGACY_CC_DEBUG_LOG.unlink()
    else:
        LEGACY_CC_DEBUG_LOG.replace(CC_DEBUG_LOG)


_migrate_legacy_debug_log()


def _board_cell_filled(cell: Any) -> bool:
    return bool(cell)


def _board_occupied_count(board: List[Any]) -> int:
    filled = 0
    for row in board[:40]:
        if not isinstance(row, list):
            continue
        filled += sum(1 for cell in row[:10] if _board_cell_filled(cell))
    return filled


def _format_board(board: List[Any]) -> str:
    lines = []
    for y in range(39, -1, -1):
        row = board[y] if y < len(board) and isinstance(board[y], list) else []
        cells = []
        for x in range(10):
            cell = row[x] if x < len(row) else None
            cells.append("#" if _board_cell_filled(cell) else ".")
        lines.append(f"{y:02d} {''.join(cells)}")
    return "\n".join(lines)


def _top_filled_row(board: List[Any]) -> Optional[int]:
    for y in range(min(39, len(board) - 1), -1, -1):
        row = board[y] if isinstance(board[y], list) else []
        if any(_board_cell_filled(cell) for cell in row[:10]):
            return y
    return None


def _print_bot_dead_debug(
    *,
    snapshot: Dict[str, Any],
    board: List[Any],
    queue: List[str],
    hold_piece: Any,
    displayed_combo: int,
    cc_combo: int,
    b2b: bool,
    incoming: int,
    options: "CCOptions",
    plan_len: ctypes.c_uint32,
) -> None:
    current = snapshot.get("current") or {}
    current_piece = current.get("piece")
    lines = [
        "=== CC BOT DEAD DEBUG ===",
        f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}",
        f"current: {current_piece}",
        f"current_state: {current}",
        f"hold: {hold_piece}",
        f"queue: {queue}",
        f"combo: {displayed_combo}",
        f"cc_combo: {cc_combo}",
        f"b2b: {str(b2b).lower()}",
        f"incoming: {incoming}",
        f"filled: {_board_occupied_count(board)}",
        f"top_filled_row: {_top_filled_row(board)}",
        f"snapshot_dead: {bool(snapshot.get('dead'))}",
        f"pending_garbage_queue: {snapshot.get('pendingGarbageQueue') or []}",
        "cc_options: "
        f"mode={int(options.mode)} "
        f"spawn_rule={int(options.spawn_rule)} "
        f"use_hold={bool(options.use_hold)} "
        f"speculate={bool(options.speculate)} "
        f"threads={int(options.threads)} "
        f"min_nodes={int(options.min_nodes)} "
        f"max_nodes={int(options.max_nodes)}",
        f"plan_len: {int(plan_len.value)}",
        _format_board(board),
        "=========================",
    ]
    text = "\n".join(lines)
    print(text, flush=True)
    _migrate_legacy_debug_log()
    LOGS_DIR.mkdir(exist_ok=True)
    with CC_DEBUG_LOG.open("a", encoding="utf-8") as fh:
        fh.write(text)
        fh.write("\n\n")


def _lib_names() -> List[str]:
    system = platform.system().lower()
    if system == "windows":
        return ["cold_clear.dll"]
    if system == "darwin":
        return ["libcold_clear.dylib", "cold_clear.dylib"]
    return ["libcold_clear.so", "cold_clear.so"]


def find_library() -> Optional[Path]:
    env = os.getenv("COLD_CLEAR_LIB")
    if env and Path(env).exists():
        return Path(env)
    search_dirs = [
        ADAPTER_DIR,
        PROJECT_DIR / "cold-clear-master" / "target" / "release",
        PROJECT_DIR / "vendor" / "cold-clear" / "target" / "release",
        PROJECT_DIR,
    ]
    for directory in search_dirs:
        for name in _lib_names():
            p = directory / name
            if p.exists():
                return p
    return None


class CCMove(ctypes.Structure):
    _fields_ = [
        ("hold", ctypes.c_bool),
        ("expected_x", ctypes.c_uint8 * 4),
        ("expected_y", ctypes.c_uint8 * 4),
        ("movement_count", ctypes.c_uint8),
        ("movements", ctypes.c_int * 32),
        ("nodes", ctypes.c_uint32),
        ("depth", ctypes.c_uint32),
        ("original_rank", ctypes.c_uint32),
    ]


class CCPlanPlacement(ctypes.Structure):
    _fields_ = [
        ("piece", ctypes.c_int),
        ("tspin", ctypes.c_int),
        ("expected_x", ctypes.c_uint8 * 4),
        ("expected_y", ctypes.c_uint8 * 4),
        ("cleared_lines", ctypes.c_int32 * 4),
    ]


class CCOptions(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("spawn_rule", ctypes.c_int),
        ("pcloop", ctypes.c_int),
        ("min_nodes", ctypes.c_uint32),
        ("max_nodes", ctypes.c_uint32),
        ("threads", ctypes.c_uint32),
        ("use_hold", ctypes.c_bool),
        ("speculate", ctypes.c_bool),
    ]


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


class ColdClearAdapter:
    def __init__(self) -> None:
        lib_path = find_library()
        if not lib_path:
            raise FileNotFoundError(
                "Cold Clear library not found. Build it with: cd cold-clear-master && cargo build --release -p c-api"
            )
        self.lib_path = lib_path
        self.lib = ctypes.CDLL(str(lib_path))
        self._bind()

    def _bind(self) -> None:
        lib = self.lib
        lib.cc_default_options.argtypes = [ctypes.POINTER(CCOptions)]
        lib.cc_default_options.restype = None
        lib.cc_default_weights.argtypes = [ctypes.POINTER(CCWeights)]
        lib.cc_default_weights.restype = None
        lib.cc_launch_with_board_async.argtypes = [
            ctypes.POINTER(CCOptions), ctypes.POINTER(CCWeights), ctypes.c_void_p,
            ctypes.POINTER((ctypes.c_bool * 10) * 40), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int), ctypes.c_bool, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int), ctypes.c_uint32,
        ]
        lib.cc_launch_with_board_async.restype = ctypes.c_void_p
        lib.cc_request_next_move.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.cc_request_next_move.restype = None
        lib.cc_block_next_move.argtypes = [ctypes.c_void_p, ctypes.POINTER(CCMove), ctypes.POINTER(CCPlanPlacement), ctypes.POINTER(ctypes.c_uint32)]
        lib.cc_block_next_move.restype = ctypes.c_int
        lib.cc_destroy_async.argtypes = [ctypes.c_void_p]
        lib.cc_destroy_async.restype = None

    def decide(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        board = snapshot.get("board") or []
        current = snapshot.get("current") or {}
        queue = []
        if current.get("piece"):
            queue.append(current["piece"])
        queue.extend(snapshot.get("queue") or [])
        queue = [p for p in queue if p in PIECE_TO_CC][:14]
        if not queue:
            return {"ok": False, "error": "No current piece / queue provided."}

        field = ((ctypes.c_bool * 10) * 40)()
        for y in range(min(40, len(board))):
            row = board[y] or []
            for x in range(min(10, len(row))):
                field[y][x] = bool(row[x])

        q_arr = (ctypes.c_int * len(queue))(*[PIECE_TO_CC[p] for p in queue])
        hold_piece = snapshot.get("hold")
        hold_ptr = None
        hold_val = None
        if hold_piece in PIECE_TO_CC:
            hold_val = ctypes.c_int(PIECE_TO_CC[hold_piece])
            hold_ptr = ctypes.pointer(hold_val)

        options = CCOptions()
        weights = CCWeights()
        self.lib.cc_default_options(ctypes.byref(options))
        self.lib.cc_default_weights(ctypes.byref(weights))
        options.mode = 0  # CC_HARD_DROP_ONLY: let Headtris convert placement to x/rotation.
        options.spawn_rule = 1  # CC_ROW_21_AND_FALL: closest to current spawn behavior.
        options.use_hold = True
        options.speculate = False
        options.threads = max(1, min(4, options.threads or 1))
        options.min_nodes = 50000
        options.max_nodes = 200000

        # Cold Clear expects combo = consecutive line clears count. Headtris stores displayed combo
        # as -1,0,1... so x Combo => x. The C API note says use displayed + 1.
        displayed_combo = int(snapshot.get("combo", -1))
        cc_combo = max(0, displayed_combo + 1)
        b2b = bool(snapshot.get("b2b", False))
        incoming = int(snapshot.get("pendingGarbage", 0) or 0)

        bot = self.lib.cc_launch_with_board_async(
            ctypes.byref(options), ctypes.byref(weights), None,
            ctypes.byref(field), 0, hold_ptr, b2b, cc_combo, q_arr, len(queue)
        )
        if not bot:
            return {"ok": False, "error": "Cold Clear failed to launch bot."}
        try:
            move = CCMove()
            plan = (CCPlanPlacement * 8)()
            plan_len = ctypes.c_uint32(8)
            self.lib.cc_request_next_move(bot, incoming)
            status = self.lib.cc_block_next_move(bot, ctypes.byref(move), plan, ctypes.byref(plan_len))
            if status == CC_BOT_DEAD:
                _print_bot_dead_debug(
                    snapshot=snapshot,
                    board=board,
                    queue=queue,
                    hold_piece=hold_piece,
                    displayed_combo=displayed_combo,
                    cc_combo=cc_combo,
                    b2b=b2b,
                    incoming=incoming,
                    options=options,
                    plan_len=plan_len,
                )
                return {"ok": False, "dead": True, "error": "Cold Clear reports bot dead."}
            if status != CC_MOVE_PROVIDED:
                return {"ok": False, "error": f"Cold Clear did not provide a move. status={status}"}
            cells = [[int(move.expected_x[i]), int(move.expected_y[i])] for i in range(4)]

            print(
                "CC:",
                "hold=", bool(move.hold),
                "cells=", cells,
                "nodes=", int(move.nodes),
                "depth=", int(move.depth),
                "rank=", int(move.original_rank),
            )

            return {
                "ok": True,
                "hold": bool(move.hold),
                "expectedCells": cells,
                "nodes": int(move.nodes),
                "depth": int(move.depth),
                "originalRank": int(move.original_rank),
                "library": str(self.lib_path),
            }
        finally:
            self.lib.cc_destroy_async(bot)


_ADAPTER: Optional[ColdClearAdapter] = None
_ADAPTER_ERROR: Optional[str] = None


def get_adapter() -> ColdClearAdapter:
    global _ADAPTER, _ADAPTER_ERROR
    if _ADAPTER is None:
        try:
            _ADAPTER = ColdClearAdapter()
            _ADAPTER_ERROR = None
        except Exception as exc:  # Keep health endpoint informative.
            _ADAPTER_ERROR = str(exc)
            raise
    return _ADAPTER


def status() -> Dict[str, Any]:
    lib_path = find_library()
    return {
        "available": lib_path is not None,
        "library": str(lib_path) if lib_path else None,
        "error": _ADAPTER_ERROR,
    }


def decide(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    adapter = get_adapter()
    return adapter.decide(snapshot)
