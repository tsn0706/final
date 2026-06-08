from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT / "dataset"
DEFAULT_OUTPUT = DEFAULT_DATASET_DIR / "interesting.jsonl"


def dataset_paths(dataset_input: Path, output: Path) -> list[Path]:
    if dataset_input.is_file():
        return [dataset_input]
    return sorted(
        path
        for path in dataset_input.glob("*.jsonl")
        if path.name != output.name
    )


def iter_steps(paths: Iterable[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    yield path, line_no, json.loads(text)
                except json.JSONDecodeError as exc:
                    print(f"skip bad json: {path}:{line_no}: {exc}")


def number(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def pending_garbage(state: Any) -> float:
    if not isinstance(state, dict):
        return 0.0
    return number(state.get("pending_garbage"))


def is_interesting(step: dict[str, Any]) -> bool:
    result = step.get("result") or {}
    training = step.get("training") or {}

    return any(
        [
            bool(result.get("tspin")),
            number(result.get("attack")) >= 4,
            result.get("cleared") == 4,
            pending_garbage(step.get("self_state")) > 0,
            pending_garbage(step.get("opponent_state")) > 0,
            training.get("interesting") is True,
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter interesting Headtris dataset steps.")
    parser.add_argument("dataset", nargs="?", default=str(DEFAULT_DATASET_DIR), help="Dataset directory or one .jsonl file.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output .jsonl path.")
    args = parser.parse_args()

    output = Path(args.output)
    paths = dataset_paths(Path(args.dataset), output)
    if not paths:
        raise SystemExit(f"No dataset .jsonl files found in {args.dataset}")

    total = 0
    kept = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as out:
        for _, _, step in iter_steps(paths):
            total += 1
            if is_interesting(step):
                kept += 1
                out.write(json.dumps(step, ensure_ascii=False, separators=(",", ":")))
                out.write("\n")

    print("=== Headtris Dataset Filter ===")
    print(f"files: {len(paths)}")
    print(f"steps: {total}")
    print(f"interesting: {kept}")
    print(f"output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
