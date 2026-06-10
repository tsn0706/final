from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_v2_features import (
    BOARD_CHANNELS,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    META_DIM,
    SUPPORTED_FEATURE_VERSIONS,
    X_CLASSES,
    dataset_paths,
    feature_spec,
    iter_steps,
    step_to_sample,
)


def cache_meta(source_data: str, out: Path, num_samples: int, num_shards: int, shard_size: int, feature_version: str) -> dict:
    spec = feature_spec(feature_version)
    return {
        "cache_format_version": 1,
        "feature_version": feature_version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_data": source_data,
        "num_samples": num_samples,
        "num_shards": num_shards,
        "shard_size": shard_size,
        "board_shape": [BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH],
        "board_dtype": "uint8",
        "spawn_rows": spec["spawn_rows"],
        "danger_rows": spec["danger_rows"],
        "meta_shape": [META_DIM],
        "meta_dtype": "float32",
        "label_heads": {
            "hold": {"shape": [], "dtype": "int64", "num_classes": 2},
            "rotation": {"shape": [], "dtype": "int64", "num_classes": 4},
            "x": {"shape": [], "dtype": "int64", "num_classes": X_CLASSES},
            "value": {"shape": [], "dtype": "float32"},
        },
        "leakage_guard": {
            "expectedCells_used_as_input": False,
            "note": spec["leakage_guard"],
        },
    }


class ShardWriter:
    def __init__(self, out: Path, shard_index: int, count: int):
        self.dir = out / f"shard_{shard_index:05d}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.boards = np.memmap(self.dir / "boards.uint8.memmap", dtype=np.uint8, mode="w+", shape=(count, BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH))
        self.metas = np.memmap(self.dir / "metas.float32.memmap", dtype=np.float32, mode="w+", shape=(count, META_DIM))
        self.hold = np.memmap(self.dir / "hold.int64.memmap", dtype=np.int64, mode="w+", shape=(count,))
        self.rotation = np.memmap(self.dir / "rotation.int64.memmap", dtype=np.int64, mode="w+", shape=(count,))
        self.x = np.memmap(self.dir / "x.int64.memmap", dtype=np.int64, mode="w+", shape=(count,))
        self.value = np.memmap(self.dir / "value.float32.memmap", dtype=np.float32, mode="w+", shape=(count,))

    def write(self, index: int, sample) -> None:
        board, meta, hold, rotation, x, value = sample
        self.boards[index] = board.astype(np.uint8)
        self.metas[index] = meta.astype(np.float32)
        self.hold[index] = hold
        self.rotation[index] = rotation
        self.x[index] = x
        self.value[index] = value

    def flush(self) -> None:
        self.boards.flush()
        self.metas.flush()
        self.hold.flush()
        self.rotation.flush()
        self.x.flush()
        self.value.flush()


def build_cache(args) -> int:
    if args.feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise SystemExit(f"Unsupported feature version for now: {args.feature_version}")
    out = Path(args.out)
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"Output cache exists. Use --overwrite to replace: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    paths = dataset_paths(Path(args.data))
    if not paths:
        raise SystemExit(f"No dataset .jsonl files found in {args.data}")

    started = time.perf_counter()
    max_samples = args.max_samples if args.max_samples and args.max_samples > 0 else None
    shard_size = max(1, int(args.shard_size))
    writer: ShardWriter | None = None
    shard_index = -1
    local_index = 0
    usable = 0
    total = 0
    skipped = 0

    for _, _, step in iter_steps(paths):
        if max_samples is not None and usable >= max_samples:
            break
        total += 1
        sample = step_to_sample(step, feature_version=args.feature_version)
        if sample is None:
            skipped += 1
            continue
        if usable % shard_size == 0:
            if writer is not None:
                writer.flush()
            shard_index += 1
            remaining = max_samples - usable if max_samples is not None else shard_size
            writer = ShardWriter(out, shard_index, min(shard_size, remaining))
            local_index = 0
        assert writer is not None
        writer.write(local_index, sample)
        usable += 1
        local_index += 1

    if writer is not None:
        writer.flush()

    num_shards = shard_index + 1 if usable else 0
    meta = cache_meta(args.data, out, usable, num_shards, shard_size, args.feature_version)
    meta["source_rows_seen"] = total
    meta["source_rows_skipped"] = skipped
    meta["build_seconds"] = round(time.perf_counter() - started, 4)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Headtris Policy Cache Build ===")
    print(f"feature_version: {args.feature_version}")
    print(f"samples: {usable}")
    print(f"shards: {num_shards}")
    print(f"shard_size: {shard_size}")
    print(f"source_rows_seen: {total}")
    print(f"source_rows_skipped: {skipped}")
    print(f"seconds: {meta['build_seconds']}")
    print(f"output: {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a versioned sharded memmap cache for Headtris policy training.")
    parser.add_argument("--data", default="dataset")
    parser.add_argument("--out", required=True)
    parser.add_argument("--feature-version", default="policy_v2")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--overwrite", action="store_true")
    return build_cache(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
