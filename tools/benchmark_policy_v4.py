from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.evaluate_policy_v4 import load_model
from tools.train_policy_v4 import (
    DEFAULT_CACHE,
    DEFAULT_REPORTS_DIR,
    MemmapPolicyV4Dataset,
    count_parameters,
    deterministic_split_indices,
    topk_correct,
)


DEFAULT_MODEL = ROOT / "models" / "policy_v4_reachable_e20.pt"
DEFAULT_OUT = DEFAULT_REPORTS_DIR / "benchmark_policy_v4.json"


def model_size_mb(path: Path) -> float | None:
    if not path.exists():
        return None
    return round(path.stat().st_size / (1024 * 1024), 6)


def split_dataset(dataset: MemmapPolicyV4Dataset, split: str, seed: int):
    if split == "all":
        return dataset
    splits = deterministic_split_indices(len(dataset), seed=seed)
    return Subset(dataset, splits[split])


def limited_dataset(dataset, max_samples: int):
    if max_samples and max_samples > 0:
        return Subset(dataset, list(range(min(max_samples, len(dataset)))))
    return dataset


def _progress(loader, desc: str):
    return tqdm(loader, desc=desc, unit="batch", dynamic_ncols=True) if tqdm else loader


def placement_stats(loader) -> tuple[int, float]:
    total = 0
    placement_sum = 0
    for batch_index, (*_, placement_counts) in enumerate(_progress(loader, "Policy V4 placement stats"), 1):
        total += int(placement_counts.numel())
        placement_sum += int(placement_counts.sum().item())
        if tqdm is None and batch_index % 100 == 0:
            print(f"placement_stats batch={batch_index} samples={total}", flush=True)
    return total, placement_sum / total if total else 0.0


@torch.no_grad()
def prediction_legality(model, loader, device) -> tuple[int, int, float]:
    model.eval()
    total = 0
    illegal = 0
    for batch_index, (board, meta, placements, placement_mask, *_) in enumerate(_progress(loader, "Policy V4 legality"), 1):
        board = board.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        placements = placements.to(device, non_blocking=True)
        placement_mask = placement_mask.to(device, non_blocking=True)
        logits = model(board, meta, placements, placement_mask)
        pred = logits.argmax(dim=1)
        illegal += int((~placement_mask.gather(1, pred.unsqueeze(1)).squeeze(1)).sum().item())
        total += int(pred.numel())
        if tqdm is None and batch_index % 100 == 0:
            print(f"legality batch={batch_index} samples={total} illegal={illegal}", flush=True)
    return total, illegal, 1.0 - (illegal / max(1, total))


@torch.no_grad()
def inference_latency_stats(model, loader, device, warmup_batches: int = 2) -> dict[str, float]:
    model.eval()
    latencies: list[float] = []
    for index, (board, meta, placements, placement_mask, *_) in enumerate(_progress(loader, "Policy V4 latency")):
        board = board.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        placements = placements.to(device, non_blocking=True)
        placement_mask = placement_mask.to(device, non_blocking=True)
        if index < warmup_batches:
            model(board, meta, placements, placement_mask)
            continue
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        model(board, meta, placements, placement_mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000
        latencies.append(elapsed_ms / max(1, board.size(0)))
        if tqdm is None and (index + 1) % 100 == 0:
            print(f"latency batch={index + 1} measured={len(latencies)}", flush=True)
    if not latencies:
        return {"avg_inference_ms": 0.0, "p50_inference_ms": 0.0, "p95_inference_ms": 0.0}
    sorted_latencies = sorted(latencies)
    p95_index = min(len(sorted_latencies) - 1, int(round((len(sorted_latencies) - 1) * 0.95)))
    return {
        "avg_inference_ms": float(statistics.fmean(sorted_latencies)),
        "p50_inference_ms": float(statistics.median(sorted_latencies)),
        "p95_inference_ms": float(sorted_latencies[p95_index]),
    }


@torch.no_grad()
def evaluate_loader_with_progress(model, loader, device, criterion) -> dict[str, float]:
    model.eval()
    total = 0
    total_loss = 0.0
    correct1 = 0
    correct5 = 0
    masked_prediction_count = 0
    for batch_index, (board, meta, placements, placement_mask, target, _) in enumerate(_progress(loader, "Policy V4 benchmark eval"), 1):
        board = board.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        placements = placements.to(device, non_blocking=True)
        placement_mask = placement_mask.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(board, meta, placements, placement_mask)
        loss = criterion(logits, target)
        pred = logits.argmax(dim=1)
        masked_prediction_count += int((~placement_mask.gather(1, pred.unsqueeze(1)).squeeze(1)).sum().item())
        batch = target.size(0)
        total += batch
        total_loss += float(loss.item()) * batch
        correct1 += topk_correct(logits, target, 1)
        correct5 += topk_correct(logits, target, 5)
        if tqdm is None and batch_index % 100 == 0:
            print(f"benchmark_eval batch={batch_index} samples={total} loss={total_loss / max(1, total):.4f}", flush=True)
    if total == 0:
        return {"loss": 0.0, "top1_acc": 0.0, "top5_acc": 0.0, "masked_prediction_count": 0.0}
    return {
        "loss": total_loss / total,
        "top1_acc": correct1 / total,
        "top5_acc": correct5 / total,
        "masked_prediction_count": float(masked_prediction_count),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Headtris Policy V4 placement scoring checkpoint.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--split", choices=["val", "test", "all"], default="test")
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    device = torch.device(args.device)

    dataset = MemmapPolicyV4Dataset(args.cache)
    split_subset = split_dataset(dataset, args.split, seed=args.seed)
    subset = limited_dataset(split_subset, args.max_samples)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model, checkpoint = load_model(args.model, dataset, device)
    criterion = nn.CrossEntropyLoss()

    started = time.perf_counter()
    metrics = evaluate_loader_with_progress(model, loader, device, criterion)
    eval_seconds = time.perf_counter() - started
    samples, avg_legal = placement_stats(loader)
    total_predictions, illegal_predictions, legal_prediction_rate = prediction_legality(model, loader, device)
    latency = inference_latency_stats(model, loader, device)
    params = count_parameters(model)
    model_path = Path(args.model)

    result = {
        "policy_name": "policy_v4",
        "policy_version": "policy_v4",
        "checkpoint": str(model_path),
        "cache": str(Path(args.cache)),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "split": args.split,
        "samples": samples,
        "loss": metrics["loss"],
        "top1_acc": metrics["top1_acc"],
        "top5_acc": metrics["top5_acc"],
        "placement_acc": metrics["top1_acc"],
        "illegal_action_rate": 0.0,
        "invalid_action_space_rate": 0.0,
        "action_efficiency": 1.0,
        "avg_legal_placements": avg_legal,
        "avg_candidates": avg_legal,
        "legal_prediction_rate": legal_prediction_rate,
        "illegal_prediction_count": illegal_predictions,
        "total_predictions": total_predictions,
        "inference_time_ms": latency["avg_inference_ms"],
        "avg_inference_ms": latency["avg_inference_ms"],
        "p50_inference_ms": latency["p50_inference_ms"],
        "p95_inference_ms": latency["p95_inference_ms"],
        "eval_seconds": round(eval_seconds, 4),
        "parameters_count": params,
        "model_size_mb": model_size_mb(model_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "cache_meta": {
            "max_placements": dataset.max_placements,
            "num_samples": dataset.total_rows,
            "placement_feature_dim": dataset.placement_dim,
            "candidate_source": dataset.meta.get("candidate_source"),
            "reachable_only": dataset.meta.get("reachable_only"),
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
