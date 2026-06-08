from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPLAY_DIR = ROOT / "replays"
DEFAULT_DATASET_DIR = ROOT / "dataset"


def replay_paths(replay_input: Path) -> list[Path]:
    if replay_input.is_file():
        return [replay_input]
    return sorted(replay_input.glob("*.htrm"))


def dataset_step(replay: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    meta = replay.get("meta") or {}
    return {
        "match_id": meta.get("id"),
        "created_at": meta.get("created_at"),
        "seed": meta.get("seed"),
        "bag_seed": meta.get("bag_seed"),
        "random_mode": meta.get("random_mode"),
        "step": step.get("step"),
        "frame": step.get("frame"),
        "time_ms": step.get("time_ms"),
        "player": step.get("player"),
        "self_state": step.get("self_state"),
        "opponent_state": step.get("opponent_state"),
        "action": step.get("action"),
        "result": step.get("result"),
        "next_self_state": step.get("next_self_state"),
        "next_opponent_state": step.get("next_opponent_state"),
        "training": step.get("training"),
    }


def convert_one(path: Path, output_dir: Path) -> tuple[Path, int]:
    replay = json.loads(path.read_text(encoding="utf-8"))
    meta = replay.get("meta") or {}
    match_id = meta.get("id") or path.stem
    steps = replay.get("steps") or []
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{match_id}.jsonl"
    with output.open("w", encoding="utf-8") as fh:
        for step in steps:
            fh.write(json.dumps(dataset_step(replay, step), ensure_ascii=False, separators=(",", ":")))
            fh.write("\n")
    return output, len(steps)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Headtris .htrm replay files to dataset .jsonl files.")
    parser.add_argument("replays", nargs="?", default=str(DEFAULT_REPLAY_DIR), help="Replay directory or one .htrm file.")
    parser.add_argument("--output", default=str(DEFAULT_DATASET_DIR), help="Dataset output directory.")
    args = parser.parse_args()

    paths = replay_paths(Path(args.replays))
    if not paths:
        raise SystemExit(f"No .htrm files found in {args.replays}")

    total_steps = 0
    for path in paths:
        output, steps = convert_one(path, Path(args.output))
        total_steps += steps
        print(f"{path} -> {output} ({steps} steps)")
    print(f"converted_matches: {len(paths)}")
    print(f"converted_steps: {total_steps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
