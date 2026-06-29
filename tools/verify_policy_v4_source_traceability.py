from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.infer_policy_v4 import load_cache_row, load_cache_source_contexts
from tools.policy_v4_decision_audit import board_hash
from tools.train_policy_v4 import DEFAULT_CACHE, MemmapPolicyV4Dataset


DEFAULT_OUT = ROOT / "runs_report" / "policy_v4_traceability_smoke" / "audit_trace_samples.jsonl"


def cache_position(dataset: MemmapPolicyV4Dataset, source_sample_index: int) -> tuple[int, int]:
    return int(source_sample_index) // int(dataset.shard_size), int(source_sample_index) % int(dataset.shard_size)


def is_traceable(dataset: MemmapPolicyV4Dataset, record: dict[str, Any]) -> tuple[bool, str]:
    source_index = record.get("source_sample_index")
    if source_index is None:
        return False, "missing_source_sample_index"
    try:
        source_index = int(source_index)
    except (TypeError, ValueError):
        return False, "invalid_source_sample_index"
    if source_index < 0 or source_index >= len(dataset):
        return False, "source_sample_index_out_of_range"
    shard_id, row_index = cache_position(dataset, source_index)
    if record.get("cache_shard_id") is not None and int(record["cache_shard_id"]) != shard_id:
        return False, "cache_shard_id_mismatch"
    if record.get("cache_row_index") is not None and int(record["cache_row_index"]) != row_index:
        return False, "cache_row_index_mismatch"
    shard_dir = dataset.cache_dir / f"shard_{shard_id:05d}"
    if not shard_dir.exists():
        return False, "cache_shard_missing"
    return True, "ok"


def make_trace_record(dataset: MemmapPolicyV4Dataset, source_sample_index: int, state: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    shard_id, row_index = cache_position(dataset, source_sample_index)
    _board, _meta, _placements, _mask, target, placement_count = load_cache_row(dataset, source_sample_index)
    selected_index = int(target.item())
    selected_candidate = candidates[selected_index] if 0 <= selected_index < len(candidates) else None
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "audit_traceability_smoke": True,
        "source_sample_index": int(source_sample_index),
        "cache_shard_id": int(shard_id),
        "cache_row_index": int(row_index),
        "board_hash": board_hash(state.get("board")),
        "current_piece": state.get("current") or (state.get("current_state") or {}).get("piece"),
        "hold_piece": state.get("hold"),
        "next_queue": list(state.get("queue") or []),
        "target_candidate_index": selected_index,
        "selected_candidate_index": selected_index,
        "placement_count": int(placement_count.item()),
        "selected_candidate": selected_candidate,
        "top_candidates": candidates[: min(5, len(candidates))],
        "model_logits": None,
    }


def verify(args: argparse.Namespace) -> dict[str, Any]:
    dataset = MemmapPolicyV4Dataset(args.cache)
    sample_count = max(1, min(int(args.samples), len(dataset)))
    indices = list(range(sample_count))
    contexts = load_cache_source_contexts(dataset, indices)

    records = [
        make_trace_record(dataset, index, contexts[index][0], contexts[index][1])
        for index in indices
    ]
    traceable = 0
    failures: list[dict[str, Any]] = []
    for record in records:
        ok, reason = is_traceable(dataset, record)
        if ok:
            traceable += 1
        else:
            failures.append({"source_sample_index": record.get("source_sample_index"), "reason": reason})

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    return {
        "cache": str(dataset.cache_dir),
        "out": str(out_path),
        "sample_count": len(records),
        "traceable_count": traceable,
        "traceability_rate": traceable / max(1, len(records)),
        "failure_count": len(failures),
        "failures": failures[:20],
        "source_id_priority": "source_sample_index > cache_shard_id+cache_row_index > board_hash",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Policy V4 audit source traceability against a reachable cache.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    print(json.dumps(verify(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
