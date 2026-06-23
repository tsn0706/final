from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.cold_clear import cold_clear_adapter
from backend import policy_v2_adapter, policy_v3_adapter
from tools.policy_v3_placements import (
    H,
    W,
    PIECES,
    enumerate_grounded_placements,
    match_expected_cells,
    normalize_cells,
    placement_cells,
)


SUPPORTED_AI_KINDS = {"builtin-basic", "cold-clear-api", "policy-v2-api", "policy-v3-api"}
PIECE_ORDER = ["I", "O", "T", "S", "Z", "J", "L"]
SPAWN_X = 3
SPAWN_Y = 20


@dataclass
class BattleGame:
    name: str
    rng: random.Random
    board: list[list[str | None]] = field(default_factory=lambda: [[None for _ in range(W)] for _ in range(H)])
    queue: list[str] = field(default_factory=list)
    current: dict[str, Any] | None = None
    hold: str | None = None
    can_hold: bool = True
    combo: int = -1
    b2b: bool = False
    b2b_count: int = 0
    pending_garbage: int = 0
    pending_garbage_queue: list[int] = field(default_factory=list)
    last_attack: int = 0
    total_attack: int = 0
    pieces_placed: int = 0
    dead: bool = False
    max_height_seen: int = 0

    def __post_init__(self) -> None:
        self.refill_queue()
        self.spawn()

    def refill_queue(self) -> None:
        while len(self.queue) < 14:
            bag = PIECE_ORDER[:]
            self.rng.shuffle(bag)
            self.queue.extend(bag)

    def spawn(self) -> None:
        self.refill_queue()
        piece = self.queue.pop(0)
        self.current = {"piece": piece, "x": SPAWN_X, "y": SPAWN_Y, "rot": 0}
        self.can_hold = True
        if not self.valid(piece, SPAWN_X, SPAWN_Y, 0):
            self.dead = True

    def snapshot(self) -> dict[str, Any]:
        return {
            "board": [[cell for cell in row] for row in self.board],
            "current": dict(self.current) if self.current else None,
            "hold": self.hold,
            "queue": self.queue[:],
            "combo": self.combo,
            "b2b": self.b2b,
            "pendingGarbage": self.pending_garbage,
            "pendingGarbageQueue": self.pending_garbage_queue[:],
            "dead": self.dead,
        }

    def valid(self, piece: str, x: int, y: int, rotation: int) -> bool:
        for bx, by in placement_cells(piece, x, y, rotation):
            if bx < 0 or bx >= W or by < 0 or by >= H:
                return False
            if self.board[by][bx]:
                return False
        return True

    def hold_piece(self) -> bool:
        if self.dead or not self.current or not self.can_hold:
            return False
        old = self.current["piece"]
        if self.hold:
            next_piece = self.hold
            self.hold = old
            self.current = {"piece": next_piece, "x": SPAWN_X, "y": SPAWN_Y, "rot": 0}
            if not self.valid(next_piece, SPAWN_X, SPAWN_Y, 0):
                self.dead = True
        else:
            self.hold = old
            self.spawn()
        self.can_hold = False
        return not self.dead

    def ghost_y(self, piece: str, x: int, rotation: int, start_y: int = SPAWN_Y) -> int | None:
        y = start_y
        if not self.valid(piece, x, y, rotation):
            return None
        while self.valid(piece, x, y - 1, rotation):
            y -= 1
        return y

    def force_action(self, action: dict[str, Any]) -> tuple[bool, dict[str, Any] | None, str | None]:
        if self.dead or not self.current:
            return False, None, "already_dead"
        if action.get("hold"):
            if not self.hold_piece():
                return False, None, "hold_failed"
        if self.dead or not self.current:
            return False, None, "dead_after_hold"

        piece = self.current["piece"]
        rotation = int(action.get("rotation", action.get("rot", 0))) % 4
        x = int(action.get("x", SPAWN_X))
        y_value = action.get("y")
        if y_value is None:
            y = self.ghost_y(piece, x, rotation)
            if y is None:
                return False, None, "no_harddrop_landing"
        else:
            y = int(y_value)

        if not self.valid(piece, x, y, rotation):
            return False, None, "invalid_position"
        if self.valid(piece, x, y - 1, rotation):
            return False, None, "not_grounded"

        for bx, by in placement_cells(piece, x, y, rotation):
            if 0 <= bx < W and 0 <= by < H:
                self.board[by][bx] = piece
        cleared = self.clear_lines()
        attack = self.compute_attack(cleared)
        self.resolve_garbage(cleared)
        self.last_attack = attack
        self.total_attack += attack
        self.pieces_placed += 1
        self.max_height_seen = max(self.max_height_seen, self.max_height())
        if self.spawn_blocked():
            self.dead = True
        if not self.dead:
            self.spawn()
        return True, {"cleared": cleared, "attack": attack}, None

    def clear_lines(self) -> int:
        kept = [row for row in self.board if not all(row)]
        cleared = H - len(kept)
        while len(kept) < H:
            kept.append([None for _ in range(W)])
        self.board = kept[:H]
        self.combo = self.combo + 1 if cleared > 0 else -1
        return cleared

    def compute_attack(self, lines: int) -> int:
        difficult = lines == 4
        prev_b2b = self.b2b_count
        if difficult:
            self.b2b_count = prev_b2b + 1
            self.b2b = self.b2b_count > 1
        elif lines > 0:
            self.b2b_count = 0
            self.b2b = False
        base = {0: 0, 1: 0, 2: 1, 3: 2, 4: 4}.get(lines, 0)
        if difficult and prev_b2b > 0:
            base += 1
        if lines > 0:
            base += max(0, min(4, self.combo // 2))
        return base

    def receive_attack(self, amount: int) -> None:
        amount = max(0, int(amount))
        if amount <= 0:
            return
        self.pending_garbage += amount
        self.pending_garbage_queue.append(amount)

    def resolve_garbage(self, cleared: int) -> None:
        if cleared > 0 or self.pending_garbage <= 0:
            return
        amount = min(self.pending_garbage, 8)
        self.pending_garbage -= amount
        if self.pending_garbage_queue:
            self.pending_garbage_queue.pop(0)
        hole = self.rng.randrange(W)
        for _ in range(amount):
            self.board.pop()
            self.board.insert(0, ["G" if x != hole else None for x in range(W)])
        if any(self.board[y][x] for y in range(20, H) for x in range(W)):
            self.dead = True

    def spawn_blocked(self) -> bool:
        return any(self.board[y][x] for y in range(20, H) for x in range(W))

    def max_height(self) -> int:
        for y in range(H - 1, -1, -1):
            if any(self.board[y]):
                return y + 1
        return 0


def board_to_state(game: BattleGame) -> dict[str, Any]:
    snap = game.snapshot()
    current = snap.get("current") or {}
    return {
        "board": [[cell for cell in row] for row in game.board],
        "current": current.get("piece"),
        "current_state": {"piece": current.get("piece"), "x": current.get("x"), "y": current.get("y"), "rot": current.get("rot")},
        "hold": game.hold,
        "queue": game.queue[:],
        "combo": game.combo,
        "b2b": game.b2b,
        "can_hold": game.can_hold,
        "pending_garbage": game.pending_garbage,
        "pending_garbage_queue": game.pending_garbage_queue[:],
        "dead": game.dead,
    }


def decide_action(kind: str, game: BattleGame, debug: bool = False) -> tuple[dict[str, Any] | None, str | None]:
    snapshot = game.snapshot()
    if kind == "cold-clear-api":
        data = cold_clear_adapter.decide(snapshot)
        if not data.get("ok"):
            return None, data.get("error") or ("cold_clear_dead" if data.get("dead") else "cold_clear_no_action")
        state = board_to_state(game)
        candidates = enumerate_grounded_placements(state, hold=bool(data.get("hold")))
        match = match_expected_cells(candidates, data.get("expectedCells"))
        if match is None:
            return None, "cold_clear_unmapped_expectedCells"
        _index, candidate = match
        return {**candidate, "source": "cold-clear", "expectedCells": data.get("expectedCells"), "responseData": data}, None

    if kind == "policy-v3-api":
        data = policy_v3_adapter.decide(snapshot, debug=debug)
        if not data.get("ok"):
            return None, data.get("error") or "policy_v3_no_action"
        if not (data.get("reachable_verified") is True and data.get("reachable_only") is True and data.get("candidate_source") == "reachable"):
            return None, "policy_v3_not_reachable_verified"
        return {**data, "source": "policy-v3"}, None

    if kind == "policy-v2-api":
        data = policy_v2_adapter.decide(snapshot)
        if not data.get("ok"):
            return None, data.get("error") or "policy_v2_no_action"
        return {
            "hold": bool(data.get("hold")),
            "rotation": int(data.get("rotation", 0)),
            "x": int(data.get("x", SPAWN_X)),
            "source": "policy-v2",
            "responseData": data,
        }, None

    if kind == "builtin-basic":
        return decide_builtin(game), None

    return None, f"unsupported_ai_kind:{kind}"


def decide_builtin(game: BattleGame) -> dict[str, Any] | None:
    candidates = enumerate_grounded_placements(board_to_state(game), hold=None)
    if not candidates:
        return None
    return max(candidates, key=lambda c: builtin_score(game, c)) | {"source": "builtin-basic"}


def builtin_score(game: BattleGame, candidate: dict[str, Any]) -> float:
    rows = [[cell for cell in row] for row in game.board]
    for x, y in candidate.get("cells") or []:
        if 0 <= x < W and 0 <= y < H:
            rows[y][x] = candidate.get("piece")
    lines = sum(1 for row in rows if all(row))
    kept = [row for row in rows if not all(row)]
    while len(kept) < H:
        kept.append([None for _ in range(W)])
    heights = []
    holes = 0
    for x in range(W):
        height = 0
        for y in range(H - 1, -1, -1):
            if kept[y][x]:
                height = y + 1
                break
        heights.append(height)
        for y in range(height):
            if not kept[y][x]:
                holes += 1
    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(W - 1))
    return lines * 900 - holes * 85 - sum(heights) * 4 - max(heights or [0]) * 12 - bumpiness * 8


def play_one_game(game_index: int, p1_kind: str, p2_kind: str, max_pieces: int, seed: str, debug: bool) -> dict[str, Any]:
    p1 = BattleGame("P1", random.Random(f"{seed}:game:{game_index}:p1"))
    p2 = BattleGame("P2", random.Random(f"{seed}:game:{game_index}:p2"))
    players = [p1, p2]
    kinds = [p1_kind, p2_kind]
    turns = 0
    reason = "max_pieces"
    winner: str | None = None
    started = time.perf_counter()
    max_turns = max(1, int(max_pieces)) * 2

    while turns < max_turns:
        side = turns % 2
        self_game = players[side]
        other_game = players[1 - side]
        kind = kinds[side]
        if self_game.dead or other_game.dead:
            break
        action, error = decide_action(kind, self_game, debug=debug)
        if error or not action:
            winner = "p2" if side == 0 else "p1"
            reason = f"{kind}:{error or 'no_action'}"
            self_game.dead = True
            break
        ok, result, fail_reason = self_game.force_action(action)
        if not ok:
            winner = "p2" if side == 0 else "p1"
            reason = f"{kind}:illegal:{fail_reason}"
            self_game.dead = True
            break
        if result and result.get("attack", 0) > 0:
            other_game.receive_attack(int(result["attack"]))
        turns += 1
        if self_game.dead or other_game.dead:
            break

    if winner is None:
        if p1.dead and p2.dead:
            winner = "draw"
            reason = "both_dead"
        elif p1.dead:
            winner = "p2"
            reason = reason if reason != "max_pieces" else "p1_dead"
        elif p2.dead:
            winner = "p1"
            reason = reason if reason != "max_pieces" else "p2_dead"
        elif turns >= max_turns:
            if p1.total_attack > p2.total_attack:
                winner = "p1"
            elif p2.total_attack > p1.total_attack:
                winner = "p2"
            else:
                winner = "draw"
            reason = "max_pieces_attack_tiebreak"

    return {
        "game_index": game_index,
        "p1_kind": p1_kind,
        "p2_kind": p2_kind,
        "winner": winner,
        "reason": reason,
        "p1_pieces": p1.pieces_placed,
        "p2_pieces": p2.pieces_placed,
        "p1_total_attack": p1.total_attack,
        "p2_total_attack": p2.total_attack,
        "p1_max_height": p1.max_height_seen,
        "p2_max_height": p2.max_height_seen,
        "p1_dead": p1.dead,
        "p2_dead": p2.dead,
        "turns": turns,
        "seconds": time.perf_counter() - started,
    }


def summarize(results: list[dict[str, Any]], p1_kind: str, p2_kind: str) -> dict[str, Any]:
    games = len(results)
    p1_wins = sum(1 for r in results if r.get("winner") == "p1")
    p2_wins = sum(1 for r in results if r.get("winner") == "p2")
    draws = sum(1 for r in results if r.get("winner") == "draw")
    error_count = sum(1 for r in results if "illegal" in str(r.get("reason")) or "no_action" in str(r.get("reason")) or "error" in str(r.get("reason")))
    return {
        "p1_kind": p1_kind,
        "p2_kind": p2_kind,
        "games": games,
        "p1_win_rate": p1_wins / games if games else 0.0,
        "p2_win_rate": p2_wins / games if games else 0.0,
        "draw_rate": draws / games if games else 0.0,
        "avg_pieces": {
            "p1": sum(r["p1_pieces"] for r in results) / games if games else 0.0,
            "p2": sum(r["p2_pieces"] for r in results) / games if games else 0.0,
        },
        "avg_attack": {
            "p1": sum(r["p1_total_attack"] for r in results) / games if games else 0.0,
            "p2": sum(r["p2_total_attack"] for r in results) / games if games else 0.0,
        },
        "avg_max_height": {
            "p1": sum(r["p1_max_height"] for r in results) / games if games else 0.0,
            "p2": sum(r["p2_max_height"] for r in results) / games if games else 0.0,
        },
        "error_count": error_count,
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run generic Headtris AI-vs-AI offline battles.")
    parser.add_argument("--p1", required=True, choices=sorted(SUPPORTED_AI_KINDS))
    parser.add_argument("--p2", required=True, choices=sorted(SUPPORTED_AI_KINDS))
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--max-pieces", type=int, default=500)
    parser.add_argument("--seed", default="battle-ai-vs-ai")
    parser.add_argument("--out", default="reports/battles/ai_vs_ai_summary.json")
    parser.add_argument("--jsonl", default="reports/battles/ai_vs_ai_games.jsonl")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    jsonl_path = ROOT / args.jsonl if not Path(args.jsonl).is_absolute() else Path(args.jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for index in range(max(1, args.games)):
            result = play_one_game(index, args.p1, args.p2, args.max_pieces, args.seed, args.debug)
            results.append(result)
            fh.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(json.dumps(result, ensure_ascii=False))

    summary = summarize(results, args.p1, args.p2)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2))
    return 0 if summary["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
