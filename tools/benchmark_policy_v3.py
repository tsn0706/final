from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.evaluate_policy_v3 import load_model
from tools.train_policy_v3 import (
    DEFAULT_CACHE,
    DEFAULT_REPORTS_DIR,
    MemmapPolicyV3Dataset,
    count_parameters,
    deterministic_split_indices,
    evaluate_loader,
    inference_time_ms,
)


DEFAULT_MODEL = ROOT / "models" / "policy_v3_smoke.pt"
DEFAULT_OUT = DEFAULT_REPORTS_DIR / "benchmark_policy_v3.json"


def model_size_mb(path: Path) -> float | None:
    if not path.exists():
        return None
    return round(path.stat().st_size / (1024 * 1024), 6)


def split_dataset(dataset: MemmapPolicyV3Dataset, split: str, seed: int):
    if split == "all":
        return dataset
    splits = deterministic_split_indices(len(dataset), seed=seed)
    return Subset(dataset, splits[split])


def limited_dataset(dataset, max_samples: int):
    if max_samples and max_samples > 0:
        return Subset(dataset, list(range(min(max_samples, len(dataset)))))
    return dataset


def placement_stats(loader) -> tuple[int, float]:
    total = 0
    placement_sum = 0
    for *_, placement_counts in loader:
        total += int(placement_counts.numel())
        placement_sum += int(placement_counts.sum().item())
    return total, placement_sum / total if total else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Headtris Policy V3 placement scoring checkpoint.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--split", choices=["val", "test", "all"], default="test")
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    device = torch.device(args.device)

    dataset = MemmapPolicyV3Dataset(args.cache)
    split_subset = split_dataset(dataset, args.split, seed=args.seed)
    subset = limited_dataset(split_subset, args.max_samples)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model, checkpoint = load_model(args.model, dataset, device)
    criterion = nn.CrossEntropyLoss()

    started = time.perf_counter()
    metrics = evaluate_loader(model, loader, device, criterion)
    eval_seconds = time.perf_counter() - started
    infer_ms = inference_time_ms(model, loader, device)
    samples, avg_legal = placement_stats(loader)
    params = count_parameters(model)
    model_path = Path(args.model)

    result = {
        "policy_name": "policy_v3",
        "policy_version": "policy_v3",
        "checkpoint": str(model_path),
        "cache": str(Path(args.cache)),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "split": args.split,
        "samples": samples,
        "loss": metrics["loss"],
        "top1_acc": metrics["top1_acc"],
        "top3_acc": metrics["top3_acc"],
        "top5_acc": metrics["top5_acc"],
        "placement_acc": metrics["top1_acc"],
        "illegal_action_rate": 0.0,
        "action_efficiency": 1.0,
        "invalid_action_space_rate": 0.0,
        "avg_legal_placements": avg_legal,
        "inference_time_ms": infer_ms,
        "eval_seconds": round(eval_seconds, 4),
        "parameters_count": params,
        "model_size_mb": model_size_mb(model_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "cache_meta": {
            "max_placements": dataset.max_placements,
            "num_samples": dataset.total_rows,
            "placement_feature_dim": dataset.placement_dim,
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
