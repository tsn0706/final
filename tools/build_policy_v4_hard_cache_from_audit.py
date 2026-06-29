from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SOURCE_ID_FIELDS = [
    "source_sample_index",
    "cache_shard_id",
    "cache_row_index",
    "shard_id",
    "row_id",
    "replay_row_id",
    "board_hash",
    "target_candidate_index",
    "selected_candidate_index",
]
FUTURE_AUDIT_FIELDS = [
    "board_hash",
    "current_piece",
    "hold_piece",
    "next_queue",
    "selected_candidate",
    "top_candidates",
    "model_logits",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            record.setdefault("_line_no", line_no)
            records.append(record)
    return records


def load_cache_meta(cache_dir: Path) -> dict[str, Any]:
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"Policy V4 cache meta.json not found: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def field_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    present = sorted(set().union(*(record.keys() for record in records))) if records else []
    missing_source_fields = [field for field in SOURCE_ID_FIELDS if field not in present]
    missing_future_fields = [field for field in FUTURE_AUDIT_FIELDS if field not in present]
    return {
        "present_fields": present,
        "missing_source_fields": missing_source_fields,
        "missing_future_audit_fields": missing_future_fields,
        "has_source_sample_index": "source_sample_index" in present,
        "has_shard_row_id": ("cache_shard_id" in present and "cache_row_index" in present) or ("shard_id" in present and "row_id" in present),
    }


def source_indices_from_records(records: list[dict[str, Any]], cache_meta: dict[str, Any]) -> tuple[list[int], list[dict[str, Any]]]:
    shard_size = int(cache_meta["shard_size"])
    total = int(cache_meta["num_samples"])
    indices: list[int] = []
    failures: list[dict[str, Any]] = []
    for record in records:
        index: int | None = None
        if record.get("source_sample_index") is not None:
            index = int(record["source_sample_index"])
        elif record.get("cache_shard_id") is not None and record.get("cache_row_index") is not None:
            index = int(record["cache_shard_id"]) * shard_size + int(record["cache_row_index"])
        elif record.get("shard_id") is not None and record.get("row_id") is not None:
            index = int(record["shard_id"]) * shard_size + int(record["row_id"])
        if index is None:
            failures.append({"line_no": record.get("line_no", record.get("_line_no")), "reason": "missing_source_id"})
            continue
        if index < 0 or index >= total:
            failures.append({"line_no": record.get("line_no", record.get("_line_no")), "reason": "source_index_out_of_range", "source_sample_index": index})
            continue
        indices.append(index)
    return indices, failures


def open_source_shard(cache_dir: Path, cache_meta: dict[str, Any], shard_index: int) -> dict[str, np.memmap]:
    count = max(0, min(int(cache_meta["shard_size"]), int(cache_meta["num_samples"]) - shard_index * int(cache_meta["shard_size"])))
    shard_dir = cache_dir / f"shard_{shard_index:05d}"
    return {
        "boards": np.memmap(shard_dir / "boards.uint8.memmap", dtype=np.uint8, mode="r", shape=(count, *cache_meta["board_shape"])),
        "metas": np.memmap(shard_dir / "metas.float32.memmap", dtype=np.float32, mode="r", shape=(count, *cache_meta["meta_shape"])),
        "placements": np.memmap(
            shard_dir / "placements.float32.memmap",
            dtype=np.float32,
            mode="r",
            shape=(count, int(cache_meta["max_placements"]), int(cache_meta["placement_feature_dim"])),
        ),
        "placement_masks": np.memmap(shard_dir / "placement_masks.uint8.memmap", dtype=np.uint8, mode="r", shape=(count, int(cache_meta["max_placements"]))),
        "targets": np.memmap(shard_dir / "targets.int64.memmap", dtype=np.int64, mode="r", shape=(count,)),
        "placement_counts": np.memmap(shard_dir / "placement_counts.int64.memmap", dtype=np.int64, mode="r", shape=(count,)),
    }


def write_train_cache_from_indices(cache_dir: Path, out_dir: Path, cache_meta: dict[str, Any], indices: list[int]) -> None:
    count = len(indices)
    shard_dir = out_dir / "shard_00000"
    shard_dir.mkdir(parents=True, exist_ok=True)
    boards = np.memmap(shard_dir / "boards.uint8.memmap", dtype=np.uint8, mode="w+", shape=(count, *cache_meta["board_shape"]))
    metas = np.memmap(shard_dir / "metas.float32.memmap", dtype=np.float32, mode="w+", shape=(count, *cache_meta["meta_shape"]))
    placements = np.memmap(
        shard_dir / "placements.float32.memmap",
        dtype=np.float32,
        mode="w+",
        shape=(count, int(cache_meta["max_placements"]), int(cache_meta["placement_feature_dim"])),
    )
    placement_masks = np.memmap(shard_dir / "placement_masks.uint8.memmap", dtype=np.uint8, mode="w+", shape=(count, int(cache_meta["max_placements"])))
    targets = np.memmap(shard_dir / "targets.int64.memmap", dtype=np.int64, mode="w+", shape=(count,))
    placement_counts = np.memmap(shard_dir / "placement_counts.int64.memmap", dtype=np.int64, mode="w+", shape=(count,))

    opened: dict[int, dict[str, np.memmap]] = {}
    shard_size = int(cache_meta["shard_size"])
    for out_index, source_index in enumerate(indices):
        source_shard = source_index // shard_size
        source_row = source_index % shard_size
        opened.setdefault(source_shard, open_source_shard(cache_dir, cache_meta, source_shard))
        source = opened[source_shard]
        boards[out_index] = source["boards"][source_row]
        metas[out_index] = source["metas"][source_row]
        placements[out_index] = source["placements"][source_row]
        placement_masks[out_index] = source["placement_masks"][source_row]
        targets[out_index] = source["targets"][source_row]
        placement_counts[out_index] = source["placement_counts"][source_row]

    for array in (boards, metas, placements, placement_masks, targets, placement_counts):
        array.flush()

    meta = dict(cache_meta)
    meta.update(
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_cache": str(cache_dir),
            "hard_example_source": "policy_v4_audit",
            "num_samples": count,
            "num_shards": 1,
            "shard_size": count,
            "source_rows_seen": count,
            "source_rows_skipped": 0,
            "build_mode": "copied_from_source_cache_by_source_id",
        }
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "source_indices.json").write_text(json.dumps(indices, ensure_ascii=False, indent=2), encoding="utf-8")


def write_auxiliary_set(out_dir: Path, records: list[dict[str, Any]], report: dict[str, Any], cache_meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    aux_path = out_dir / "auxiliary_hard_examples.jsonl"
    with aux_path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            item = {
                "line_no": record.get("line_no", record.get("_line_no")),
                "severity": record.get("severity"),
                "reasons": record.get("reasons") or [],
                "board": record.get("board"),
                "board_after": record.get("board_after"),
                "selected_candidate": record.get("selected_candidate"),
                "hard_priority": record.get("hard_priority"),
                "selection_reason": record.get("selection_reason"),
            }
            fh.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "auxiliary_only_missing_source_ids",
        "train_policy_v4_compatible": False,
        "source_cache": str(cache_meta.get("source_data")),
        "num_records": len(records),
        "auxiliary_jsonl": str(aux_path),
        "field_report": report,
        "minimum_future_audit_fields_for_cache_lookup": [
            "source_sample_index",
            "or shard_id + row_id",
            "board_hash",
            "current_piece",
            "hold_piece",
            "next_queue",
            "selected_candidate cells",
            "top_candidates",
            "model_logits",
        ],
        "note": "No meta.json was written because this directory is not a train_policy_v4 memmap cache.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def build_summary(
    *,
    mode: str,
    records: list[dict[str, Any]],
    selected_indices: list[int],
    failures: list[dict[str, Any]],
    report: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "out": str(out_dir),
        "total_audit_records": len(records),
        "cache_matched_samples": len(selected_indices),
        "failed_samples": len(failures) if failures else len(records) - len(selected_indices),
        "can_train_with_train_policy_v4": mode == "train_cache",
        "missing_fields": report["missing_source_fields"],
        "missing_future_audit_fields": report["missing_future_audit_fields"],
        "failure_reasons": dict(Counter(str(item.get("reason")) for item in failures).most_common()),
        "next_step": (
            "Can fine-tune from this cache with train_policy_v4.py."
            if mode == "train_cache"
            else "Cannot fine-tune directly yet; add source_sample_index or shard_id+row_id to future audit logs."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Policy V4 audit hard candidates into a hard cache or auxiliary set.")
    parser.add_argument("--audit", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    audit_path = Path(args.audit)
    cache_dir = Path(args.cache)
    out_dir = Path(args.out)
    if not audit_path.is_absolute():
        audit_path = ROOT / audit_path
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    records = load_jsonl(audit_path)
    cache_meta = load_cache_meta(cache_dir)
    report = field_report(records)
    indices, failures = source_indices_from_records(records, cache_meta)

    if records and len(indices) == len(records):
        out_dir.mkdir(parents=True, exist_ok=True)
        write_train_cache_from_indices(cache_dir, out_dir, cache_meta, indices)
        mode = "train_cache"
    else:
        write_auxiliary_set(out_dir, records, report, cache_meta)
        mode = "auxiliary"

    summary = build_summary(mode=mode, records=records, selected_indices=indices, failures=failures, report=report, out_dir=out_dir)
    (out_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
