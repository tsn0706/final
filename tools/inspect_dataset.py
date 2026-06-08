from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT / "dataset"
DEFAULT_REPORT = ROOT / "reports" / "dataset_summary.json"
PIECES = set("IOTSZJL")
BOARD_CELLS = set(".IOTSZJLG")


def iter_jsonl(paths: Iterable[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    yield path, line_no, json.loads(text)
                except json.JSONDecodeError as exc:
                    yield path, line_no, {"__bad_json__": str(exc)}


def dataset_paths(dataset_dir: Path) -> list[Path]:
    if dataset_dir.is_file():
        return [dataset_dir]
    return sorted(path for path in dataset_dir.glob("*.jsonl") if path.name != "interesting.jsonl")


def valid_board(board: Any) -> tuple[bool, str | None]:
    if not isinstance(board, str):
        return False, "board_not_string"
    rows = board.split("/")
    if len(rows) != 40:
        return False, f"board_row_count_{len(rows)}"
    for index, row in enumerate(rows):
        if len(row) != 10:
            return False, f"board_row_{index}_width_{len(row)}"
        invalid = set(row) - BOARD_CELLS
        if invalid:
            return False, f"board_row_{index}_invalid_{''.join(sorted(invalid))}"
    return True, None


def board_empty(board: Any) -> bool:
    ok, _ = valid_board(board)
    return ok and all(ch == "." or ch == "/" for ch in board)


def numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def add_bad(bad: dict[str, Any], kind: str, path: Path, line_no: int, detail: str | None = None) -> None:
    item = bad.setdefault(kind, {"count": 0, "samples": []})
    item["count"] += 1
    if len(item["samples"]) < 12:
        sample = {"file": str(path.relative_to(ROOT)), "line": line_no}
        if detail:
            sample["detail"] = detail
        item["samples"].append(sample)


def inspect(paths: list[Path]) -> dict[str, Any]:
    match_ids: set[str] = set()
    piece_counts: Counter[str] = Counter()
    rotation_counts: Counter[str] = Counter()
    x_counts: Counter[str] = Counter()
    y_counts: Counter[str] = Counter()
    cleared_counts: Counter[str] = Counter()
    training_tags: Counter[str] = Counter()
    bad: dict[str, Any] = {}

    total_steps = 0
    hold_count = 0
    tspin_count = 0
    all_clear_count = 0
    death_count = 0
    attack_sum = 0.0
    attack_max = 0.0

    for path, line_no, step in iter_jsonl(paths):
        if "__bad_json__" in step:
            add_bad(bad, "bad_json", path, line_no, step["__bad_json__"])
            continue

        total_steps += 1
        match_id = step.get("match_id")
        if match_id:
            match_ids.add(str(match_id))

        self_state = step.get("self_state")
        action = step.get("action")
        result = step.get("result") or {}
        next_self_state = step.get("next_self_state")
        training = step.get("training") or {}

        if not isinstance(self_state, dict):
            add_bad(bad, "missing_self_state", path, line_no)
        else:
            ok, reason = valid_board(self_state.get("board"))
            if not ok:
                add_bad(bad, "bad_self_board", path, line_no, reason)

        if not isinstance(next_self_state, dict):
            add_bad(bad, "missing_next_self_state", path, line_no)
        else:
            ok, reason = valid_board(next_self_state.get("board"))
            if not ok:
                add_bad(bad, "bad_next_self_board", path, line_no, reason)

        if not isinstance(action, dict):
            add_bad(bad, "missing_action", path, line_no)
            action = {}

        piece = action.get("piece")
        if piece in PIECES:
            piece_counts[piece] += 1
        elif piece is not None:
            add_bad(bad, "bad_action_piece", path, line_no, str(piece))

        if action.get("hold"):
            hold_count += 1

        rotation = action.get("rotation")
        if isinstance(rotation, int) and 0 <= rotation <= 3:
            rotation_counts[str(rotation)] += 1
        else:
            add_bad(bad, "bad_action_rotation", path, line_no, str(rotation))

        x = action.get("x")
        y = action.get("y")
        if numeric(x):
            x_counts[str(int(x))] += 1
        else:
            add_bad(bad, "bad_action_x", path, line_no, str(x))
        if numeric(y):
            y_counts[str(int(y))] += 1
        else:
            add_bad(bad, "bad_action_y", path, line_no, str(y))

        cleared = result.get("cleared", 0)
        if isinstance(cleared, int) and 0 <= cleared <= 4:
            cleared_counts[str(cleared)] += 1
        else:
            add_bad(bad, "bad_result_cleared", path, line_no, str(cleared))

        attack = result.get("attack", 0) or 0
        if numeric(attack):
            attack_sum += float(attack)
            attack_max = max(attack_max, float(attack))
        else:
            add_bad(bad, "bad_result_attack", path, line_no, str(attack))

        if result.get("tspin"):
            tspin_count += 1
        if result.get("self_dead_after") or result.get("opponent_dead_after") or result.get("death_reason"):
            death_count += 1
        if isinstance(next_self_state, dict) and result.get("cleared", 0) > 0 and board_empty(next_self_state.get("board")):
            all_clear_count += 1
        for tag in training.get("tags") or []:
            training_tags[str(tag)] += 1

    attack_average = attack_sum / total_steps if total_steps else 0.0
    return {
        "files": [str(path.relative_to(ROOT)) for path in paths],
        "total_matches": len(match_ids),
        "total_steps": total_steps,
        "piece_distribution": dict(sorted(piece_counts.items())),
        "action_distribution": {
            "hold": hold_count,
            "rotation": dict(sorted(rotation_counts.items())),
            "x": dict(sorted(x_counts.items(), key=lambda item: int(item[0]))),
            "y": dict(sorted(y_counts.items(), key=lambda item: int(item[0]))),
        },
        "result_distribution": {
            "cleared": dict(sorted(cleared_counts.items(), key=lambda item: int(item[0]))),
            "attack_average": round(attack_average, 4),
            "attack_max": attack_max,
            "tspin": tspin_count,
            "all_clear": all_clear_count,
            "death": death_count,
        },
        "training_tags": dict(sorted(training_tags.items())),
        "bad_data": bad,
    }


def print_summary(summary: dict[str, Any]) -> None:
    print("=== Headtris Dataset Summary ===")
    print(f"files: {len(summary['files'])}")
    print(f"matches: {summary['total_matches']}")
    print(f"steps: {summary['total_steps']}")
    print(f"pieces: {summary['piece_distribution']}")
    print(f"hold: {summary['action_distribution']['hold']}")
    print(f"rotation: {summary['action_distribution']['rotation']}")
    print(f"cleared: {summary['result_distribution']['cleared']}")
    print(
        "attack: "
        f"avg={summary['result_distribution']['attack_average']} "
        f"max={summary['result_distribution']['attack_max']}"
    )
    print(
        "special: "
        f"tspin={summary['result_distribution']['tspin']} "
        f"all_clear={summary['result_distribution']['all_clear']} "
        f"death={summary['result_distribution']['death']}"
    )
    bad_total = sum(item["count"] for item in summary["bad_data"].values())
    print(f"bad_data: {bad_total}")
    for kind, item in sorted(summary["bad_data"].items()):
        print(f"  {kind}: {item['count']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Headtris dataset JSONL files.")
    parser.add_argument("dataset", nargs="?", default=str(DEFAULT_DATASET_DIR), help="Dataset directory or one .jsonl file.")
    parser.add_argument("--report", default=str(DEFAULT_REPORT), help="Output summary JSON path.")
    args = parser.parse_args()

    paths = dataset_paths(Path(args.dataset))
    if not paths:
        raise SystemExit(f"No dataset .jsonl files found in {args.dataset}")

    summary = inspect(paths)
    print_summary(summary)

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
