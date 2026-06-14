from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_v3_placements import enumerate_grounded_placements


DEFAULT_OUT = ROOT / "reports" / "benchmarks" / "policy_v3_candidate_counts.json"


def dataset_paths(dataset_input: Path) -> list[Path]:
    if dataset_input.is_file():
        return [dataset_input]
    return sorted(path for path in dataset_input.glob("*.jsonl") if path.name != "interesting.jsonl")


def iter_steps(paths: Iterable[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    yield path, line_no, json.loads(text)
                except json.JSONDecodeError:
                    yield path, line_no, None


def usable_state(step: Any) -> dict[str, Any] | None:
    if not isinstance(step, dict):
        return None
    state = step.get("self_state")
    if not isinstance(state, dict):
        return None
    action = step.get("action")
    if not isinstance(action, dict) or not action.get("expectedCells"):
        return None
    return state


def percentile(sorted_values: list[int], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * pct
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def analyze(dataset_input: Path, max_samples: int, seed: int) -> dict[str, Any]:
    paths = dataset_paths(dataset_input)
    if not paths:
        raise SystemExit(f"No dataset .jsonl files found in {dataset_input}")

    started = time.perf_counter()
    limit = max_samples if max_samples and max_samples > 0 else None
    counts: list[int] = []
    total_rows_seen = 0
    usable_rows_seen = 0
    skipped_rows = 0

    for _, _, step in iter_steps(paths):
        if limit is not None and len(counts) >= limit:
            break
        total_rows_seen += 1
        state = usable_state(step)
        if state is None:
            skipped_rows += 1
            continue
        usable_rows_seen += 1
        counts.append(len(enumerate_grounded_placements(state)))
        if len(counts) % 1000 == 0:
            print(f"sampled_rows={len(counts)} total_rows_seen={total_rows_seen}", flush=True)

    sorted_counts = sorted(counts)
    sampled_rows = len(counts)
    avg = sum(counts) / sampled_rows if sampled_rows else 0.0

    return {
        "policy_version": "policy_v3",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data": str(dataset_input),
        "seed": seed,
        "max_samples": max_samples,
        "sampling": "first_usable_rows",
        "total_rows_seen": total_rows_seen,
        "usable_rows_seen": usable_rows_seen,
        "skipped_rows": skipped_rows,
        "sampled_rows": sampled_rows,
        "min_candidate_count": min(counts) if counts else 0,
        "max_candidate_count": max(counts) if counts else 0,
        "avg_candidate_count": avg,
        "p50": percentile(sorted_counts, 0.50),
        "p90": percentile(sorted_counts, 0.90),
        "p95": percentile(sorted_counts, 0.95),
        "p99": percentile(sorted_counts, 0.99),
        "count_over_80": sum(1 for value in counts if value > 80),
        "count_over_96": sum(1 for value in counts if value > 96),
        "count_over_128": sum(1 for value in counts if value > 128),
        "build_seconds": round(time.perf_counter() - started, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Policy V3 legal candidate count distribution.")
    parser.add_argument("--data", default="dataset", help="Dataset directory or one .jsonl file.")
    parser.add_argument("--max-samples", type=int, default=50000, help="Usable rows to sample; 0 means all usable rows.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    result = analyze(Path(args.data), args.max_samples, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
