from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_v2_features import MemmapPolicyDataset, validate_policy_cache


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a Headtris policy sharded memmap cache.")
    parser.add_argument("--cache", required=True)
    args = parser.parse_args()

    meta = validate_policy_cache(args.cache)
    dataset = MemmapPolicyDataset(args.cache)
    hold_counts: Counter[int] = Counter()
    rotation_counts: Counter[int] = Counter()
    x_counts: Counter[int] = Counter()
    for i in range(len(dataset)):
        _, _, hold, rotation, x, _ = dataset[i]
        hold_counts[int(hold.item())] += 1
        rotation_counts[int(rotation.item())] += 1
        x_counts[int(x.item())] += 1

    print("=== Headtris Policy Cache Inspect ===")
    print(f"feature_version: {meta['feature_version']}")
    print(f"num_samples: {meta['num_samples']}")
    print(f"num_shards: {meta['num_shards']}")
    print(f"shard_size: {meta['shard_size']}")
    print(f"board_shape: {meta['board_shape']} dtype={meta['board_dtype']}")
    print(f"meta_shape: {meta['meta_shape']} dtype={meta['meta_dtype']}")
    print(f"danger_rows: {meta.get('danger_rows')}")
    print(f"spawn_rows: {meta.get('spawn_rows')}")
    print(f"hold_distribution: {dict(sorted(hold_counts.items()))}")
    print(f"rotation_distribution: {dict(sorted(rotation_counts.items()))}")
    print(f"x_distribution: {dict(sorted(x_counts.items()))}")
    for i in range(min(3, len(dataset))):
        board, meta_tensor, hold, rotation, x, value = dataset[i]
        print(
            f"sample_{i}: board={tuple(board.shape)} meta={tuple(meta_tensor.shape)} "
            f"hold={int(hold.item())} rotation={int(rotation.item())} x={int(x.item())} value={float(value.item()):.3f}"
        )
    leakage = meta.get("leakage_guard") or {}
    print(f"leakage_guard_expectedCells_used_as_input: {leakage.get('expectedCells_used_as_input')}")
    print("validation: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
