from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _ensure_policy_v2_import_dependencies() -> None:
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        import types

        torch_stub = types.ModuleType("torch")
        utils_stub = types.ModuleType("torch.utils")
        data_stub = types.ModuleType("torch.utils.data")

        class Dataset:
            pass

        def random_split(*args, **kwargs):
            raise RuntimeError("torch is required for random_split; Policy V3 cache build does not use it.")

        data_stub.Dataset = Dataset
        data_stub.random_split = random_split
        utils_stub.data = data_stub
        torch_stub.utils = utils_stub

        sys.modules["torch"] = torch_stub
        sys.modules["torch.utils"] = utils_stub
        sys.modules["torch.utils.data"] = data_stub


_ensure_policy_v2_import_dependencies()

from tools.policy_v2_features import (
    BOARD_CHANNELS,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    META_DIM,
    board_channels,
    build_meta,
    dataset_paths,
    iter_steps,
)
from tools.policy_v3_features import PLACEMENT_FEATURE_DIM, build_placement_features
from tools.policy_v3_placements import enumerate_grounded_placements, match_expected_cells


CACHE_FORMAT_VERSION = 1
POLICY_VERSION = "policy_v3"
FEATURE_VERSION = "policy_v3_0"
BOARD_FEATURE_SOURCE = "policy_v2_compatible"


def cache_meta(args, num_samples: int, num_shards: int, stats: dict[str, int], build_seconds: float) -> dict[str, Any]:
    return {
        "policy_version": POLICY_VERSION,
        "cache_format_version": CACHE_FORMAT_VERSION,
        "feature_version": FEATURE_VERSION,
        "board_feature_source": BOARD_FEATURE_SOURCE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_data": str(args.data),
        "board_shape": [BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH],
        "board_dtype": "uint8",
        "meta_shape": [META_DIM],
        "meta_dtype": "float32",
        "placement_feature_dim": PLACEMENT_FEATURE_DIM,
        "placement_dtype": "float32",
        "max_placements": int(args.max_placements),
        "num_samples": num_samples,
        "num_shards": num_shards,
        "shard_size": int(args.shard_size),
        "source_rows_seen": stats["source_rows_seen"],
        "source_rows_skipped": stats["source_rows_skipped"],
        "teacher_label_missing_count": stats["teacher_label_missing_count"],
        "too_many_placements_count": stats["too_many_placements_count"],
        "build_seconds": round(build_seconds, 4),
        "leakage_guard": {
            "expectedCells_used_as_input": False,
            "expectedCells_used_as_target_only": True,
        },
    }


class ShardBuffer:
    def __init__(self, shard_size: int, max_placements: int):
        self.shard_size = shard_size
        self.max_placements = max_placements
        self.boards: list[np.ndarray] = []
        self.metas: list[np.ndarray] = []
        self.placements: list[np.ndarray] = []
        self.placement_masks: list[np.ndarray] = []
        self.targets: list[int] = []
        self.placement_counts: list[int] = []

    def __len__(self) -> int:
        return len(self.targets)

    def full(self) -> bool:
        return len(self) >= self.shard_size

    def append(
        self,
        board: np.ndarray,
        meta: np.ndarray,
        placements: np.ndarray,
        placement_mask: np.ndarray,
        target: int,
        placement_count: int,
    ) -> None:
        self.boards.append(board.astype(np.uint8, copy=False))
        self.metas.append(meta.astype(np.float32, copy=False))
        self.placements.append(placements.astype(np.float32, copy=False))
        self.placement_masks.append(placement_mask.astype(np.uint8, copy=False))
        self.targets.append(int(target))
        self.placement_counts.append(int(placement_count))

    def clear(self) -> None:
        self.boards.clear()
        self.metas.clear()
        self.placements.clear()
        self.placement_masks.clear()
        self.targets.clear()
        self.placement_counts.clear()


def write_shard(out: Path, shard_index: int, buffer: ShardBuffer) -> None:
    count = len(buffer)
    if count <= 0:
        return

    shard_dir = out / f"shard_{shard_index:05d}"
    shard_dir.mkdir(parents=True, exist_ok=True)

    boards = np.memmap(
        shard_dir / "boards.uint8.memmap",
        dtype=np.uint8,
        mode="w+",
        shape=(count, BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH),
    )
    metas = np.memmap(shard_dir / "metas.float32.memmap", dtype=np.float32, mode="w+", shape=(count, META_DIM))
    placements = np.memmap(
        shard_dir / "placements.float32.memmap",
        dtype=np.float32,
        mode="w+",
        shape=(count, buffer.max_placements, PLACEMENT_FEATURE_DIM),
    )
    placement_masks = np.memmap(
        shard_dir / "placement_masks.uint8.memmap",
        dtype=np.uint8,
        mode="w+",
        shape=(count, buffer.max_placements),
    )
    targets = np.memmap(shard_dir / "targets.int64.memmap", dtype=np.int64, mode="w+", shape=(count,))
    placement_counts = np.memmap(shard_dir / "placement_counts.int64.memmap", dtype=np.int64, mode="w+", shape=(count,))

    boards[:] = np.stack(buffer.boards)
    metas[:] = np.stack(buffer.metas)
    placements[:] = np.stack(buffer.placements)
    placement_masks[:] = np.stack(buffer.placement_masks)
    targets[:] = np.asarray(buffer.targets, dtype=np.int64)
    placement_counts[:] = np.asarray(buffer.placement_counts, dtype=np.int64)

    boards.flush()
    metas.flush()
    placements.flush()
    placement_masks.flush()
    targets.flush()
    placement_counts.flush()


def build_v3_sample(step: dict[str, Any], max_placements: int):
    state = step.get("self_state")
    action = step.get("action")
    if not isinstance(state, dict) or not isinstance(action, dict):
        return None, "invalid_step"
    expected_cells = action.get("expectedCells")
    if not expected_cells:
        return None, "missing_expected_cells"

    board = board_channels(state.get("board"))
    meta = build_meta(state)
    if board is None or meta is None:
        return None, "invalid_state_features"

    candidates = enumerate_grounded_placements(state)
    candidate_count = len(candidates)
    if candidate_count <= 0:
        return None, "no_candidates"
    if candidate_count > max_placements:
        return None, "too_many_placements"

    match = match_expected_cells(candidates, expected_cells)
    if match is None:
        return None, "teacher_label_missing"
    target_index, _ = match

    placements = np.zeros((max_placements, PLACEMENT_FEATURE_DIM), dtype=np.float32)
    placement_mask = np.zeros((max_placements,), dtype=np.uint8)
    for index, candidate in enumerate(candidates):
        placements[index] = build_placement_features(state, candidate)
        placement_mask[index] = 1

    return (board, meta, placements, placement_mask, target_index, candidate_count), ""


def _progress(total: int | None):
    if tqdm is None:
        return None
    return tqdm(total=total, desc="Policy V3 cache", unit="sample", dynamic_ncols=True)


def _fallback_progress(usable: int, stats: dict[str, int]) -> None:
    if tqdm is not None or usable <= 0 or usable % 1000 != 0:
        return
    print(
        f"usable={usable} "
        f"seen={stats['source_rows_seen']} "
        f"skipped={stats['source_rows_skipped']} "
        f"teacher_missing={stats['teacher_label_missing_count']} "
        f"too_many={stats['too_many_placements_count']}",
        flush=True,
    )


def build_cache(args) -> int:
    if args.max_placements <= 0:
        raise SystemExit("--max-placements must be positive")
    if args.shard_size <= 0:
        raise SystemExit("--shard-size must be positive")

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
    max_samples = int(args.max_samples) if args.max_samples and args.max_samples > 0 else None
    stats = {
        "source_rows_seen": 0,
        "source_rows_skipped": 0,
        "teacher_label_missing_count": 0,
        "too_many_placements_count": 0,
    }
    usable = 0
    shard_index = 0
    num_shards = 0
    buffer = ShardBuffer(int(args.shard_size), int(args.max_placements))
    progress = _progress(max_samples)

    try:
        for _, _, step in iter_steps(paths):
            if max_samples is not None and usable >= max_samples:
                break
            stats["source_rows_seen"] += 1
            if not isinstance(step, dict):
                stats["source_rows_skipped"] += 1
                continue

            sample, skip_reason = build_v3_sample(step, int(args.max_placements))
            if sample is None:
                stats["source_rows_skipped"] += 1
                if skip_reason == "teacher_label_missing":
                    stats["teacher_label_missing_count"] += 1
                elif skip_reason == "too_many_placements":
                    stats["too_many_placements_count"] += 1
                continue

            board, meta, placements, placement_mask, target_index, placement_count = sample
            buffer.append(board, meta, placements, placement_mask, target_index, placement_count)
            usable += 1
            if progress is not None:
                progress.update(1)
            _fallback_progress(usable, stats)

            if buffer.full():
                write_shard(out, shard_index, buffer)
                num_shards += 1
                shard_index += 1
                buffer.clear()

        if len(buffer):
            write_shard(out, shard_index, buffer)
            num_shards += 1
            buffer.clear()
    finally:
        if progress is not None:
            progress.close()

    elapsed = time.perf_counter() - started
    meta = cache_meta(args, usable, num_shards, stats, elapsed)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== Headtris Policy V3 Cache Build ===")
    print(f"policy_version: {POLICY_VERSION}")
    print(f"samples: {usable}")
    print(f"shards: {num_shards}")
    print(f"shard_size: {args.shard_size}")
    print(f"max_placements: {args.max_placements}")
    print(f"source_rows_seen: {stats['source_rows_seen']}")
    print(f"source_rows_skipped: {stats['source_rows_skipped']}")
    print(f"teacher_label_missing_count: {stats['teacher_label_missing_count']}")
    print(f"too_many_placements_count: {stats['too_many_placements_count']}")
    print(f"seconds: {meta['build_seconds']}")
    print(f"output: {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a sharded memmap cache for Headtris Policy V3 placement scoring.")
    parser.add_argument("--data", default="dataset", help="Dataset directory or one .jsonl file.")
    parser.add_argument("--out", required=True, help="Output cache directory.")
    parser.add_argument("--max-samples", type=int, default=0, help="Maximum usable samples to write; 0 means all.")
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--max-placements", type=int, default=80)
    parser.add_argument("--overwrite", action="store_true")
    return build_cache(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
