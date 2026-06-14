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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.model_policy_v3 import HeadtrisPolicyV3PlacementNet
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


def load_model(path: str | Path, dataset: MemmapPolicyV3Dataset, device) -> tuple[HeadtrisPolicyV3PlacementNet, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get("config") or {}
    model = HeadtrisPolicyV3PlacementNet(
        board_channels=int(config.get("board_channels", dataset.board_shape[0])),
        meta_dim=int(config.get("meta_dim", dataset.meta_shape[0])),
        placement_dim=int(config.get("placement_dim", dataset.placement_dim)),
        dropout=float(config.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def split_subset(dataset: MemmapPolicyV3Dataset, split: str, seed: int):
    if split == "all":
        return dataset
    splits = deterministic_split_indices(len(dataset), seed=seed)
    return Subset(dataset, splits[split])


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Headtris Policy V3 placement checkpoint.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--split", choices=["val", "test", "all"], default="val")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    device = torch.device(args.device)

    dataset = MemmapPolicyV3Dataset(args.cache)
    subset = split_subset(dataset, args.split, seed=args.seed)
    if args.max_samples and args.max_samples > 0:
        limit = min(int(args.max_samples), len(subset))
        subset = Subset(subset, list(range(limit)))
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model, checkpoint = load_model(args.model, dataset, device)
    criterion = nn.CrossEntropyLoss()

    started = time.perf_counter()
    metrics = evaluate_loader(model, loader, device, criterion)
    eval_seconds = time.perf_counter() - started
    infer_ms = inference_time_ms(model, loader, device)
    params = count_parameters(model)
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cache": str(Path(args.cache)),
        "model": str(Path(args.model)),
        "split": args.split,
        "samples": len(subset),
        "device": str(device),
        "loss": metrics["loss"],
        "top1_acc": metrics["top1_acc"],
        "top3_acc": metrics["top3_acc"],
        "top5_acc": metrics["top5_acc"],
        "inference_time_ms": infer_ms,
        "eval_seconds": round(eval_seconds, 4),
        "parameters_count": params,
        "checkpoint_epoch": checkpoint.get("epoch"),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    report_dir = Path(args.reports_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "policy_v3_eval_summary.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote summary: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
