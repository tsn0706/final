from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.model_policy_v3 import HeadtrisPolicyV3PlacementNet


DEFAULT_CACHE = ROOT / "dataset_cache" / "policy_v3_50k"
DEFAULT_SAVE = ROOT / "models" / "policy_v3_smoke.pt"
DEFAULT_REPORTS_DIR = ROOT / "reports" / "benchmarks"


class MemmapPolicyV3Dataset(Dataset):
    def __init__(self, cache_dir: str | Path, max_samples: int = 0):
        self.cache_dir = Path(cache_dir)
        self.meta = self._load_meta()
        self.board_shape = tuple(self.meta["board_shape"])
        self.meta_shape = tuple(self.meta["meta_shape"])
        self.max_placements = int(self.meta["max_placements"])
        self.placement_dim = int(self.meta["placement_feature_dim"])
        self.shard_size = int(self.meta["shard_size"])
        self.total_rows = int(self.meta["num_samples"])
        self.length = min(self.total_rows, int(max_samples)) if max_samples and max_samples > 0 else self.total_rows
        self.shards = [self.cache_dir / f"shard_{i:05d}" for i in range(int(self.meta["num_shards"]))]
        self._opened: dict[int, dict[str, np.memmap]] = {}

    def _load_meta(self) -> dict[str, Any]:
        meta_path = self.cache_dir / "meta.json"
        if not meta_path.exists():
            raise SystemExit(f"Policy V3 cache meta.json not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("policy_version") != "policy_v3":
            raise SystemExit(f"Unsupported policy_version: {meta.get('policy_version')}")
        if meta.get("cache_format_version") != 1:
            raise SystemExit(f"Unsupported cache_format_version: {meta.get('cache_format_version')}")
        leakage = meta.get("leakage_guard") or {}
        if leakage.get("expectedCells_used_as_input") is not False:
            raise SystemExit("Cache leakage guard failed: expectedCells_used_as_input must be false")
        return meta

    def __len__(self) -> int:
        return self.length

    def shard_count(self, shard_index: int) -> int:
        remaining = self.total_rows - shard_index * self.shard_size
        return max(0, min(self.shard_size, remaining))

    def _open_shard(self, shard_index: int) -> dict[str, np.memmap]:
        cached = self._opened.get(shard_index)
        if cached is not None:
            return cached
        count = self.shard_count(shard_index)
        shard_dir = self.cache_dir / f"shard_{shard_index:05d}"
        if count <= 0 or not shard_dir.exists():
            raise IndexError(f"Invalid Policy V3 cache shard: {shard_index}")
        shard = {
            "boards": np.memmap(shard_dir / "boards.uint8.memmap", dtype=np.uint8, mode="r", shape=(count, *self.board_shape)),
            "metas": np.memmap(shard_dir / "metas.float32.memmap", dtype=np.float32, mode="r", shape=(count, *self.meta_shape)),
            "placements": np.memmap(
                shard_dir / "placements.float32.memmap",
                dtype=np.float32,
                mode="r",
                shape=(count, self.max_placements, self.placement_dim),
            ),
            "placement_masks": np.memmap(shard_dir / "placement_masks.uint8.memmap", dtype=np.uint8, mode="r", shape=(count, self.max_placements)),
            "targets": np.memmap(shard_dir / "targets.int64.memmap", dtype=np.int64, mode="r", shape=(count,)),
            "placement_counts": np.memmap(shard_dir / "placement_counts.int64.memmap", dtype=np.int64, mode="r", shape=(count,)),
        }
        self._opened[shard_index] = shard
        return shard

    def __getitem__(self, index: int):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_index = index // self.shard_size
        local_index = index % self.shard_size
        shard = self._open_shard(shard_index)
        board = torch.tensor(shard["boards"][local_index], dtype=torch.float32)
        meta = torch.tensor(shard["metas"][local_index], dtype=torch.float32)
        placements = torch.tensor(shard["placements"][local_index], dtype=torch.float32)
        placement_mask = torch.tensor(shard["placement_masks"][local_index], dtype=torch.bool)
        target = torch.tensor(int(shard["targets"][local_index]), dtype=torch.long)
        placement_count = torch.tensor(int(shard["placement_counts"][local_index]), dtype=torch.long)
        return board, meta, placements, placement_mask, target, placement_count


def deterministic_split_indices(length: int, seed: int = 1337) -> dict[str, list[int]]:
    indices = list(range(length))
    random.Random(seed).shuffle(indices)
    train_end = int(length * 0.8)
    val_end = train_end + int(length * 0.1)
    return {
        "train": sorted(indices[:train_end]),
        "val": sorted(indices[train_end:val_end]),
        "test": sorted(indices[val_end:]),
    }


def topk_correct(logits: torch.Tensor, target: torch.Tensor, k: int) -> int:
    k = min(k, logits.size(1))
    pred = logits.topk(k, dim=1).indices
    return int((pred == target.unsqueeze(1)).any(dim=1).sum().item())


@torch.no_grad()
def evaluate_loader(model, loader, device, criterion) -> dict[str, float]:
    model.eval()
    total = 0
    total_loss = 0.0
    correct1 = 0
    correct3 = 0
    correct5 = 0
    for board, meta, placements, placement_mask, target, _ in loader:
        board = board.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        placements = placements.to(device, non_blocking=True)
        placement_mask = placement_mask.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(board, meta, placements, placement_mask)
        loss = criterion(logits, target)
        batch = target.size(0)
        total += batch
        total_loss += float(loss.item()) * batch
        correct1 += topk_correct(logits, target, 1)
        correct3 += topk_correct(logits, target, 3)
        correct5 += topk_correct(logits, target, 5)
    if total == 0:
        return {"loss": 0.0, "top1_acc": 0.0, "top3_acc": 0.0, "top5_acc": 0.0}
    return {
        "loss": total_loss / total,
        "top1_acc": correct1 / total,
        "top3_acc": correct3 / total,
        "top5_acc": correct5 / total,
    }


def count_parameters(model) -> int:
    return int(sum(param.numel() for param in model.parameters()))


@torch.no_grad()
def inference_time_ms(model, loader, device, repeats: int = 10) -> float:
    model.eval()
    board, meta, placements, placement_mask, *_ = next(iter(loader))
    board = board.to(device)
    meta = meta.to(device)
    placements = placements.to(device)
    placement_mask = placement_mask.to(device)
    for _ in range(2):
        model(board, meta, placements, placement_mask)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        model(board, meta, placements, placement_mask)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000 / repeats


def make_model_from_dataset(dataset: MemmapPolicyV3Dataset, dropout: float = 0.1) -> HeadtrisPolicyV3PlacementNet:
    return HeadtrisPolicyV3PlacementNet(
        board_channels=int(dataset.board_shape[0]),
        meta_dim=int(dataset.meta_shape[0]),
        placement_dim=int(dataset.placement_dim),
        dropout=dropout,
    )


def checkpoint_payload(model, optimizer, dataset, args, epoch: int, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": {
            "model": "HeadtrisPolicyV3PlacementNet",
            "policy_version": "policy_v3",
            "board_channels": int(dataset.board_shape[0]),
            "meta_dim": int(dataset.meta_shape[0]),
            "placement_dim": int(dataset.placement_dim),
            "max_placements": int(dataset.max_placements),
            "dropout": args.dropout,
            "lr": args.lr,
            "batch_size": args.batch_size,
        },
        "cache_meta": dataset.meta,
        "epoch": epoch,
        "metrics": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Headtris Policy V3 placement scoring from a memmap cache.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    device = torch.device(args.device)

    dataset = MemmapPolicyV3Dataset(args.cache, max_samples=args.max_samples)
    splits = deterministic_split_indices(len(dataset), seed=args.seed)
    train_set = Subset(dataset, splits["train"])
    val_set = Subset(dataset, splits["val"])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = make_model_from_dataset(dataset, dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    parameters_count = count_parameters(model)
    print(f"parameters_count={parameters_count}")
    print(f"dataset={len(dataset)} train={len(train_set)} val={len(val_set)} test={len(splits['test'])} device={device}")

    final_metrics: dict[str, Any] = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        total_loss = 0.0
        progress = tqdm(train_loader, desc=f"Policy V3 epoch {epoch}/{args.epochs}", dynamic_ncols=True) if tqdm else train_loader
        for batch_index, (board, meta, placements, placement_mask, target, _) in enumerate(progress, 1):
            board = board.to(device, non_blocking=True)
            meta = meta.to(device, non_blocking=True)
            placements = placements.to(device, non_blocking=True)
            placement_mask = placement_mask.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(board, meta, placements, placement_mask)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            batch = target.size(0)
            total += batch
            total_loss += float(loss.item()) * batch
            if tqdm:
                progress.set_postfix(loss=f"{float(loss.item()):.4f}")
            elif batch_index % 100 == 0:
                print(f"epoch={epoch} batch={batch_index} train_loss={total_loss / max(1, total):.4f}", flush=True)

        train_loss = total_loss / max(1, total)
        val_metrics = evaluate_loader(model, val_loader, device, criterion)
        final_metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "top1_acc": val_metrics["top1_acc"],
            "top3_acc": val_metrics["top3_acc"],
            "top5_acc": val_metrics["top5_acc"],
        }
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"top1_acc={val_metrics['top1_acc']:.4f} top3_acc={val_metrics['top3_acc']:.4f} top5_acc={val_metrics['top5_acc']:.4f}"
        )

    final_metrics["inference_time_ms"] = inference_time_ms(model, val_loader, device)
    final_metrics["parameters_count"] = parameters_count

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_payload(model, optimizer, dataset, args, args.epochs, final_metrics), save_path)

    report_dir = Path(args.reports_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cache": str(Path(args.cache)),
        "checkpoint": str(save_path),
        "device": str(device),
        "metrics": final_metrics,
        "parameters_count": parameters_count,
        "dataset": {"total": len(dataset), "train": len(train_set), "val": len(val_set), "test": len(splits["test"])},
    }
    report_path = report_dir / "policy_v3_train_summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved checkpoint: {save_path}")
    print(f"wrote summary: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
