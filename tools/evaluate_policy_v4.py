from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

from tools.model_policy_v4 import HeadtrisPolicyV4PlacementNet
from tools.train_policy_v4 import (
    DEFAULT_CACHE,
    DEFAULT_REPORTS_DIR,
    MemmapPolicyV4Dataset,
    count_parameters,
    deterministic_split_indices,
    inference_time_ms,
    topk_correct,
)


DEFAULT_MODEL = ROOT / "models" / "policy_v4_reachable_e20.pt"
DEFAULT_SUMMARY = DEFAULT_REPORTS_DIR / "policy_v4_eval_summary.json"


def load_model(path: str | Path, dataset: MemmapPolicyV4Dataset, device) -> tuple[HeadtrisPolicyV4PlacementNet, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get("config") or {}
    if config.get("policy_version") not in (None, "policy_v4"):
        raise SystemExit(f"Checkpoint is not policy_v4: {config.get('policy_version')}")
    model = HeadtrisPolicyV4PlacementNet(
        board_channels=int(config.get("board_channels", dataset.board_shape[0])),
        meta_dim=int(config.get("meta_dim", dataset.meta_shape[0])),
        placement_dim=int(config.get("placement_dim", dataset.placement_dim)),
        dropout=float(config.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def split_subset(dataset: MemmapPolicyV4Dataset, split: str, seed: int):
    if split == "all":
        return dataset
    splits = deterministic_split_indices(len(dataset), seed=seed)
    return Subset(dataset, splits[split])


@torch.no_grad()
def evaluate_loader_with_progress(model, loader, device, criterion) -> dict[str, float]:
    model.eval()
    total = 0
    total_loss = 0.0
    correct1 = 0
    correct5 = 0
    masked_prediction_count = 0
    progress = tqdm(loader, desc="Policy V4 eval", unit="batch", dynamic_ncols=True) if tqdm else loader
    for batch_index, (board, meta, placements, placement_mask, target, _) in enumerate(progress, 1):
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
        if tqdm:
            progress.set_postfix(loss=f"{float(loss.item()):.4f}")
        elif batch_index % 100 == 0:
            print(f"eval batch={batch_index} samples={total} loss={total_loss / max(1, total):.4f}", flush=True)
    if total == 0:
        return {"loss": 0.0, "top1_acc": 0.0, "top5_acc": 0.0, "masked_prediction_count": 0.0}
    return {
        "loss": total_loss / total,
        "top1_acc": correct1 / total,
        "top5_acc": correct5 / total,
        "masked_prediction_count": float(masked_prediction_count),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Headtris Policy V4 placement checkpoint.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--split", choices=["val", "test", "all"], default="val")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    device = torch.device(args.device)

    dataset = MemmapPolicyV4Dataset(args.cache)
    subset = split_subset(dataset, args.split, seed=args.seed)
    if args.max_samples and args.max_samples > 0:
        limit = min(int(args.max_samples), len(subset))
        subset = Subset(subset, list(range(limit)))
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model, checkpoint = load_model(args.model, dataset, device)
    criterion = nn.CrossEntropyLoss()

    started = time.perf_counter()
    metrics = evaluate_loader_with_progress(model, loader, device, criterion)
    eval_seconds = time.perf_counter() - started
    infer_ms = inference_time_ms(model, loader, device)
    params = count_parameters(model)
    masked_count = int(metrics["masked_prediction_count"])
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "policy_name": "policy_v4",
        "policy_version": "policy_v4",
        "cache": str(Path(args.cache)),
        "model": str(Path(args.model)),
        "checkpoint": str(Path(args.model)),
        "split": args.split,
        "samples": len(subset),
        "device": str(device),
        "loss": metrics["loss"],
        "top1_acc": metrics["top1_acc"],
        "top5_acc": metrics["top5_acc"],
        "placement_acc": metrics["top1_acc"],
        "masked_prediction_count": masked_count,
        "illegal_prediction_count": masked_count,
        "legal_prediction_rate": 1.0 - (masked_count / max(1, len(subset))),
        "inference_time_ms": infer_ms,
        "eval_seconds": round(eval_seconds, 4),
        "parameters_count": params,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "cache_meta": {
            "max_placements": dataset.max_placements,
            "num_samples": dataset.total_rows,
            "placement_feature_dim": dataset.placement_dim,
            "candidate_source": dataset.meta.get("candidate_source"),
            "reachable_only": dataset.meta.get("reachable_only"),
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
