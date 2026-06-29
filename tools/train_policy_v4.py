from __future__ import annotations

import argparse
import csv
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
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.model_policy_v4 import HeadtrisPolicyV4PlacementNet


DEFAULT_CACHE = ROOT / "dataset_cache" / "policy_v4_reachable_full"
DEFAULT_OUTPUT = ROOT / "models" / "policy_v4_smoke.pt"
DEFAULT_REPORTS_DIR = ROOT / "reports" / "benchmarks"
DEFAULT_SUMMARY = DEFAULT_REPORTS_DIR / "policy_v4_smoke_train_summary.json"
DEFAULT_RUNS_REPORT_DIR = ROOT.parent / "shared" / "runs_report"
POLICY_NAME = "policy_v4"
POLICY_VERSION = "policy_v4"
MODEL_NAME = "HeadtrisPolicyV4PlacementNet"


class MemmapPolicyV4Dataset(Dataset):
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
            raise SystemExit(f"Policy V4 cache meta.json not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("policy_version") != POLICY_VERSION:
            raise SystemExit(f"Unsupported policy_version: {meta.get('policy_version')}")
        if meta.get("cache_format_version") != 1:
            raise SystemExit(f"Unsupported cache_format_version: {meta.get('cache_format_version')}")
        if meta.get("board_shape") != [8, 40, 10]:
            raise SystemExit(f"Policy V4 expects board_shape [8, 40, 10], got {meta.get('board_shape')}")
        if meta.get("meta_shape") != [57]:
            raise SystemExit(f"Policy V4 expects meta_shape [57], got {meta.get('meta_shape')}")
        if int(meta.get("placement_feature_dim") or 0) != 19:
            raise SystemExit(f"Policy V4 expects placement_feature_dim 19, got {meta.get('placement_feature_dim')}")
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
            raise IndexError(f"Invalid Policy V4 cache shard: {shard_index}")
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


class RepeatedSubset(Dataset):
    def __init__(self, dataset: Dataset, length: int):
        self.dataset = dataset
        self.length = max(0, int(length))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        if len(self.dataset) <= 0:
            raise IndexError(index)
        return self.dataset[int(index) % len(self.dataset)]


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
    correct5 = 0
    masked_prediction_count = 0
    for board, meta, placements, placement_mask, target, _ in loader:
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
    if total == 0:
        return {"loss": 0.0, "top1_acc": 0.0, "top5_acc": 0.0, "masked_prediction_count": 0.0}
    return {
        "loss": total_loss / total,
        "top1_acc": correct1 / total,
        "top5_acc": correct5 / total,
        "masked_prediction_count": float(masked_prediction_count),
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


def make_model_from_dataset(dataset: MemmapPolicyV4Dataset, dropout: float = 0.1) -> HeadtrisPolicyV4PlacementNet:
    return HeadtrisPolicyV4PlacementNet(
        board_channels=int(dataset.board_shape[0]),
        meta_dim=int(dataset.meta_shape[0]),
        placement_dim=int(dataset.placement_dim),
        dropout=dropout,
    )


def validate_compatible_cache(base: MemmapPolicyV4Dataset, other: MemmapPolicyV4Dataset) -> None:
    if base.board_shape != other.board_shape:
        raise SystemExit(f"Hard cache board_shape mismatch: {other.board_shape} != {base.board_shape}")
    if base.meta_shape != other.meta_shape:
        raise SystemExit(f"Hard cache meta_shape mismatch: {other.meta_shape} != {base.meta_shape}")
    if base.max_placements != other.max_placements:
        raise SystemExit(f"Hard cache max_placements mismatch: {other.max_placements} != {base.max_placements}")
    if base.placement_dim != other.placement_dim:
        raise SystemExit(f"Hard cache placement_dim mismatch: {other.placement_dim} != {base.placement_dim}")


def load_resume_checkpoint(model, resume_path: str | Path, device) -> dict[str, Any] | None:
    if not resume_path:
        return None
    path = Path(resume_path)
    if not path.exists():
        raise SystemExit(f"Resume checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise SystemExit(f"Resume checkpoint missing model_state_dict: {path}")
    model.load_state_dict(state)
    return checkpoint


def checkpoint_payload(model, optimizer, scheduler, dataset, args, epoch: int, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": {
            "model": MODEL_NAME,
            "policy_name": POLICY_NAME,
            "policy_version": POLICY_VERSION,
            "board_channels": int(dataset.board_shape[0]),
            "meta_dim": int(dataset.meta_shape[0]),
            "placement_dim": int(dataset.placement_dim),
            "max_placements": int(dataset.max_placements),
            "dropout": args.dropout,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "weight_decay": args.weight_decay,
            "scheduler": args.scheduler,
        },
        "cache_meta": dataset.meta,
        "epoch": epoch,
        "metrics": metrics,
    }


def timestamp_run_id(policy_name: str) -> str:
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{policy_name}"


def make_unique_run_dir(base_dir: str | Path, run_id: str) -> Path:
    base = Path(base_dir)
    candidate = base / run_id
    suffix = 1
    while candidate.exists():
        candidate = base / f"{run_id}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    (candidate / "checkpoints").mkdir(parents=True, exist_ok=True)
    return candidate


def serializable_args(args) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def write_metrics_csv(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "top1_acc",
        "top5_acc",
        "lr",
        "inference_time_ms",
        "parameters_count",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_run_artifacts(
    run_dir: Path,
    args,
    dataset: MemmapPolicyV4Dataset,
    splits: dict[str, list[int]],
    history: list[dict[str, Any]],
    final_metrics: dict[str, Any],
    parameters_count: int,
    checkpoint_path: Path,
) -> None:
    best = min(history, key=lambda row: row.get("val_loss", float("inf"))) if history else final_metrics
    config = {
        "task": "policy_v4_placement_scoring",
        "policy_name": POLICY_NAME,
        "policy_version": POLICY_VERSION,
        "model": MODEL_NAME,
        "args": serializable_args(args),
        "cache": str(Path(args.cache)),
        "output": str(Path(args.output)),
        "dataset": {
            "total": int(len(dataset)),
            "train": int(len(splits["train"])),
            "val": int(len(splits["val"])),
            "test": int(len(splits["test"])),
        },
        "cache_meta": dataset.meta,
    }
    summary = {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "policy_name": POLICY_NAME,
        "policy_version": POLICY_VERSION,
        "experiment_name": run_dir.name,
        "epochs": int(args.epochs),
        "checkpoint": str(checkpoint_path),
        "cache": str(Path(args.cache)),
        "best": best,
        "final": final_metrics,
        "final_metrics": final_metrics,
        "parameters_count": parameters_count,
        "dataset": config["dataset"],
    }
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_metrics_csv(run_dir / "metrics.csv", history)
    (run_dir / "metrics.json").write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_scheduler(optimizer, args):
    if args.scheduler == "none":
        return None
    if args.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.scheduler_factor,
            patience=args.scheduler_patience,
            min_lr=args.min_lr,
        )
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.min_lr)
    raise SystemExit(f"Unsupported scheduler: {args.scheduler}")


def scheduler_step(scheduler, args, val_loss: float) -> None:
    if scheduler is None:
        return
    if args.scheduler == "plateau":
        scheduler.step(val_loss)
    else:
        scheduler.step()


def current_lr(optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Headtris Policy V4 placement scoring from a reachable memmap cache.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--hard-cache", default="")
    parser.add_argument("--hard-ratio", type=float, default=0.0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument("--runs-report-dir", default=str(DEFAULT_RUNS_REPORT_DIR))
    parser.add_argument("--run-name", default="")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--scheduler", choices=["none", "plateau", "cosine"], default="plateau")
    parser.add_argument("--scheduler-patience", type=int, default=2)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    device = torch.device(args.device)

    dataset = MemmapPolicyV4Dataset(args.cache, max_samples=args.max_samples)
    splits = deterministic_split_indices(len(dataset), seed=args.seed)
    normal_train_set = Subset(dataset, splits["train"])
    val_set = Subset(dataset, splits["val"])
    hard_dataset = None
    hard_train_count = 0
    if args.hard_cache:
        hard_dataset = MemmapPolicyV4Dataset(args.hard_cache)
        validate_compatible_cache(dataset, hard_dataset)
        ratio = max(0.0, min(0.95, float(args.hard_ratio)))
        if ratio > 0.0 and len(hard_dataset) > 0:
            hard_train_count = max(1, int(round(len(normal_train_set) * ratio / max(1e-6, 1.0 - ratio))))
    train_set = (
        ConcatDataset([normal_train_set, RepeatedSubset(hard_dataset, hard_train_count)])
        if hard_dataset is not None and hard_train_count > 0
        else normal_train_set
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = make_model_from_dataset(dataset, dropout=args.dropout).to(device)
    resume_checkpoint = load_resume_checkpoint(model, args.resume, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, args)
    criterion = nn.CrossEntropyLoss()
    parameters_count = count_parameters(model)
    print(f"parameters_count={parameters_count}")
    print(
        f"dataset={len(dataset)} train={len(train_set)} normal_train={len(normal_train_set)} "
        f"hard_train={hard_train_count} val={len(val_set)} test={len(splits['test'])} device={device}"
    )
    if resume_checkpoint is not None:
        print(f"resumed model weights from {args.resume}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = args.run_name.strip() or timestamp_run_id(POLICY_NAME)
    run_dir = make_unique_run_dir(args.runs_report_dir, run_id)
    best_checkpoint_path = run_dir / "checkpoints" / "best.pt"
    last_checkpoint_path = run_dir / "checkpoints" / "last.pt"

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    final_metrics: dict[str, Any] = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0
        total_loss = 0.0
        progress = tqdm(train_loader, desc=f"Policy V4 epoch {epoch}/{args.epochs}", dynamic_ncols=True) if tqdm else train_loader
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
                progress.set_postfix(loss=f"{float(loss.item()):.4f}", lr=f"{current_lr(optimizer):.2e}")
            elif batch_index % 100 == 0:
                print(f"epoch={epoch} batch={batch_index} train_loss={total_loss / max(1, total):.4f}", flush=True)

        train_loss = total_loss / max(1, total)
        val_metrics = evaluate_loader(model, val_loader, device, criterion)
        val_loss = float(val_metrics["loss"])
        scheduler_step(scheduler, args, val_loss)

        final_metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "loss": val_loss,
            "top1_acc": val_metrics["top1_acc"],
            "top5_acc": val_metrics["top5_acc"],
            "masked_prediction_count": int(val_metrics["masked_prediction_count"]),
            "lr": current_lr(optimizer),
        }
        history.append(dict(final_metrics))
        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_metrics = dict(final_metrics)
            epochs_without_improvement = 0
            torch.save(checkpoint_payload(model, optimizer, scheduler, dataset, args, epoch, final_metrics), best_checkpoint_path)
            torch.save(checkpoint_payload(model, optimizer, scheduler, dataset, args, epoch, final_metrics), output_path)
        else:
            epochs_without_improvement += 1

        torch.save(checkpoint_payload(model, optimizer, scheduler, dataset, args, epoch, final_metrics), last_checkpoint_path)
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"top1_acc={val_metrics['top1_acc']:.4f} top5_acc={val_metrics['top5_acc']:.4f} "
            f"lr={current_lr(optimizer):.2e} best={improved}"
        )

        if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            print(f"early stopping: no val_loss improvement for {epochs_without_improvement} epochs")
            break

    if not best_metrics:
        best_metrics = dict(final_metrics)
        torch.save(checkpoint_payload(model, optimizer, scheduler, dataset, args, int(final_metrics.get("epoch", 0)), final_metrics), best_checkpoint_path)
        torch.save(checkpoint_payload(model, optimizer, scheduler, dataset, args, int(final_metrics.get("epoch", 0)), final_metrics), output_path)

    final_metrics["inference_time_ms"] = inference_time_ms(model, val_loader, device)
    final_metrics["parameters_count"] = parameters_count
    for row in history:
        if row.get("epoch") == final_metrics.get("epoch"):
            row["inference_time_ms"] = final_metrics["inference_time_ms"]
            row["parameters_count"] = parameters_count

    write_run_artifacts(run_dir, args, dataset, splits, history, final_metrics, parameters_count, best_checkpoint_path)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "policy_name": POLICY_NAME,
        "policy_version": POLICY_VERSION,
        "experiment_name": run_dir.name,
        "cache": str(Path(args.cache)),
        "checkpoint": str(output_path),
        "best_checkpoint": str(best_checkpoint_path),
        "last_checkpoint": str(last_checkpoint_path),
        "device": str(device),
        "samples": len(dataset),
        "hard_cache": str(Path(args.hard_cache)) if args.hard_cache else "",
        "hard_ratio": float(args.hard_ratio),
        "resume": str(Path(args.resume)) if args.resume else "",
        "split": "train/val",
        "metrics": final_metrics,
        "best": best_metrics,
        "final": final_metrics,
        "final_metrics": final_metrics,
        "parameters_count": parameters_count,
        "dataset": {
            "total": len(dataset),
            "train": len(train_set),
            "normal_train": len(normal_train_set),
            "hard_train": hard_train_count,
            "hard_total": 0 if hard_dataset is None else len(hard_dataset),
            "val": len(val_set),
            "test": len(splits["test"]),
        },
        "cache_meta": dataset.meta,
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved best checkpoint: {output_path}")
    print(f"wrote run report: {run_dir}")
    print(f"wrote summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
