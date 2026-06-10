from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.experiment_logger import ExperimentLogger, count_parameters, model_size_mb
from tools.model_policy_v2 import HeadtrisPolicyValueNetV2
from tools.policy_v2_features import (
    BOARD_CHANNELS,
    META_DIM,
    X_CLASSES,
    MemmapPolicyDataset,
    PolicyV2JsonlDataset,
    dataset_paths,
    feature_spec,
    split_dataset,
)


DEFAULT_DATASET_DIR = ROOT / "dataset"
DEFAULT_SAVE = ROOT / "models" / "policy_v2_imitation.pt"


def compute_loss(outputs: dict[str, torch.Tensor], hold, rotation, x, value, policy_criterion, value_criterion, value_loss_weight: float):
    hold_loss = policy_criterion(outputs["hold"], hold)
    rotation_loss = policy_criterion(outputs["rotation"], rotation)
    x_loss = policy_criterion(outputs["x"], x)
    policy_loss = hold_loss + rotation_loss + x_loss
    if value_loss_weight <= 0:
        return policy_loss, {
            "policy_loss": float(policy_loss.detach().item()),
            "value_loss": 0.0,
        }
    value_loss = value_criterion(outputs["value"], value)
    return policy_loss + value_loss_weight * value_loss, {
        "policy_loss": float(policy_loss.detach().item()),
        "value_loss": float(value_loss.detach().item()),
    }


@torch.no_grad()
def evaluate(model, loader, device, value_loss_weight: float = 0.1) -> dict[str, float]:
    model.eval()
    policy_criterion = nn.CrossEntropyLoss()
    value_criterion = nn.SmoothL1Loss()
    total_loss = 0.0
    total_policy_loss = 0.0
    total_value_loss = 0.0
    total = 0
    correct_hold = 0
    correct_rotation = 0
    correct_x = 0
    correct_joint = 0

    for board, meta, hold, rotation, x, value in loader:
        board = board.to(device)
        meta = meta.to(device)
        hold = hold.to(device)
        rotation = rotation.to(device)
        x = x.to(device)
        value = value.to(device)
        outputs = model(board, meta)
        loss, parts = compute_loss(outputs, hold, rotation, x, value, policy_criterion, value_criterion, value_loss_weight)
        batch = hold.size(0)
        total_loss += float(loss.item()) * batch
        total_policy_loss += parts["policy_loss"] * batch
        total_value_loss += parts["value_loss"] * batch
        total += batch

        hold_pred = outputs["hold"].argmax(dim=1)
        rotation_pred = outputs["rotation"].argmax(dim=1)
        x_pred = outputs["x"].argmax(dim=1)
        correct_hold += int((hold_pred == hold).sum().item())
        correct_rotation += int((rotation_pred == rotation).sum().item())
        correct_x += int((x_pred == x).sum().item())
        correct_joint += int(((hold_pred == hold) & (rotation_pred == rotation) & (x_pred == x)).sum().item())

    if total == 0:
        return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "hold_acc": 0.0, "rotation_acc": 0.0, "x_acc": 0.0, "joint_acc": 0.0}
    return {
        "loss": total_loss / total,
        "policy_loss": total_policy_loss / total,
        "value_loss": total_value_loss / total,
        "hold_acc": correct_hold / total,
        "rotation_acc": correct_rotation / total,
        "x_acc": correct_x / total,
        "joint_acc": correct_joint / total,
    }


def checkpoint_config(args) -> dict[str, Any]:
    return {
        "model": "HeadtrisPolicyValueNetV2",
        "feature_version": getattr(args, "effective_feature_version", "policy_v2"),
        "board_channels": BOARD_CHANNELS,
        "meta_dim": META_DIM,
        "x_classes": X_CLASSES,
        "trunk_type": args.trunk,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "value_loss_weight": args.value_loss_weight,
    }


def checkpoint_payload(model, optimizer, args, epoch: int, metrics: dict[str, float]) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": checkpoint_config(args),
        "input_feature_spec": feature_spec(getattr(args, "effective_feature_version", "policy_v2")),
        "epoch": epoch,
        "val_metrics": metrics,
    }


def save_checkpoint(path: Path, model, optimizer, args, epoch: int, metrics: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_payload(model, optimizer, args, epoch, metrics), path)


@torch.no_grad()
def measure_inference_time_ms(model, loader, device, repeats: int = 10) -> float:
    model.eval()
    board, meta, *_ = next(iter(loader))
    board = board.to(device)
    meta = meta.to(device)
    for _ in range(2):
        model(board, meta)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        model(board, meta)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000 / repeats


def train_once(model, optimizer, dataset, args, device, logger: ExperimentLogger | None = None, start_epoch: int = 1, best_val_loss: float = float("inf")):
    train_set, val_set = split_dataset(dataset)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    policy_criterion = nn.CrossEntropyLoss()
    value_criterion = nn.SmoothL1Loss()
    final_metrics: dict[str, float] = {}

    if start_epoch > args.epochs:
        print(f"start_epoch={start_epoch} is greater than target epochs={args.epochs}; nothing to train.")
        return start_epoch - 1, final_metrics, best_val_loss

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        progress = None
        if tqdm is not None:
            progress = tqdm(
                total=len(train_set),
                desc=f"Epoch {epoch}/{args.epochs}",
                unit="sample",
                dynamic_ncols=True,
                leave=True,
            )
        for board, meta, hold, rotation, x, value in train_loader:
            board = board.to(device)
            meta = meta.to(device)
            hold = hold.to(device)
            rotation = rotation.to(device)
            x = x.to(device)
            value = value.to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(board, meta)
            loss, _ = compute_loss(outputs, hold, rotation, x, value, policy_criterion, value_criterion, args.value_loss_weight)
            loss.backward()
            optimizer.step()

            batch = hold.size(0)
            total_loss += float(loss.item()) * batch
            total += batch
            if progress is not None:
                progress.update(batch)
                progress.set_postfix(loss=f"{float(loss.item()):.4f}")
        if progress is not None:
            progress.close()

        train_loss = total_loss / max(1, total)
        final_metrics = evaluate(model, val_loader, device, value_loss_weight=args.value_loss_weight)
        final_metrics["train_loss"] = train_loss
        print(
            f"epoch={epoch} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={final_metrics['loss']:.4f} "
            f"policy_loss={final_metrics['policy_loss']:.4f} "
            f"value_loss={final_metrics['value_loss']:.4f} "
            f"hold_acc={final_metrics['hold_acc']:.4f} "
            f"rotation_acc={final_metrics['rotation_acc']:.4f} "
            f"x_acc={final_metrics['x_acc']:.4f} "
            f"joint_acc={final_metrics['joint_acc']:.4f}"
        )

        save_checkpoint(Path(args.save), model, optimizer, args, epoch, final_metrics)
        if logger:
            save_checkpoint(logger.checkpoints_dir / "last.pt", model, optimizer, args, epoch, final_metrics)
            if final_metrics["loss"] < best_val_loss:
                best_val_loss = final_metrics["loss"]
                save_checkpoint(logger.checkpoints_dir / "best.pt", model, optimizer, args, epoch, final_metrics)
            if epoch % max(1, args.log_every) == 0:
                logger.log_epoch({
                    "epoch": epoch,
                    "steps": epoch * len(train_loader),
                    "train_loss": train_loss,
                    "val_loss": final_metrics["loss"],
                    "hold_acc": final_metrics["hold_acc"],
                    "rotation_acc": final_metrics["rotation_acc"],
                    "x_acc": final_metrics["x_acc"],
                    "joint_acc": final_metrics["joint_acc"],
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "dataset_files_count": len(dataset.paths),
                    "dataset_steps_count": dataset.total_rows,
                    "inference_time_ms": round(measure_inference_time_ms(model, val_loader, device), 4),
                    "model_size_mb": model_size_mb(Path(args.save), model),
                    "parameters_count": count_parameters(model),
                    "estimated_flops": None,
                    "flops_note": "not_estimated_policy_v2_no_heavy_dependency",
                })
                logger.write_summary({
                    "best_val_loss": best_val_loss,
                    "final_metrics": final_metrics,
                    "checkpoint": str(args.save),
                    "input_feature_spec": feature_spec(getattr(args, "effective_feature_version", "policy_v2")),
                })

    return args.epochs, final_metrics, best_val_loss


def load_training_checkpoint(path: str | Path, model, optimizer, device) -> tuple[int, float]:
    checkpoint_path = Path(path)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model_state = ckpt.get("model_state_dict") or ckpt.get("model")
    optimizer_state = ckpt.get("optimizer_state_dict") or ckpt.get("optimizer")
    if model_state is None:
        raise SystemExit(f"Checkpoint missing model state: {checkpoint_path}")
    if optimizer_state is None:
        raise SystemExit(f"Checkpoint missing optimizer state: {checkpoint_path}")
    model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)
    completed_epoch = int(ckpt.get("epoch") or 0)
    metrics = ckpt.get("val_metrics") or {}
    best_val_loss = float(metrics.get("loss", float("inf"))) if isinstance(metrics, dict) else float("inf")
    start_epoch = completed_epoch + 1
    print(f"Resumed from {checkpoint_path} at epoch {start_epoch}")
    return start_epoch, best_val_loss


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Headtris policy v2 from dataset JSONL files.")
    parser.add_argument("--data", default=str(DEFAULT_DATASET_DIR), help="Dataset directory or one .jsonl file.")
    parser.add_argument("--cache", default="", help="Optional sharded memmap policy cache directory.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    parser.add_argument("--run-name", default="policy_v2_imitation")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--resume", default="", help="Resume training from a policy v2 checkpoint.")
    parser.add_argument("--trunk", choices=["mlp"], default="mlp")
    parser.add_argument("--value-loss-weight", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional smoke-test limit for usable samples.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(1337)
    np.random.seed(1337)
    torch.manual_seed(1337)

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    device = torch.device(args.device)
    if args.cache:
        dataset = MemmapPolicyDataset(args.cache, max_samples=args.max_samples)
        args.effective_feature_version = dataset.cache_meta.get("feature_version", "policy_v2")
        print(f"loaded cache usable={len(dataset)} total={dataset.total_rows} skipped={dataset.skipped_rows} shards={len(dataset.paths)}")
    else:
        dataset = PolicyV2JsonlDataset(args.data, max_samples=args.max_samples)
        args.effective_feature_version = "policy_v2"
        print(f"loaded usable={len(dataset)} total={dataset.total_rows} skipped={dataset.skipped_rows} files={len(dataset_paths(Path(args.data)))}")

    model = HeadtrisPolicyValueNetV2(
        board_channels=BOARD_CHANNELS,
        meta_dim=META_DIM,
        x_classes=X_CLASSES,
        trunk_type=args.trunk,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_epoch = 1
    best_val_loss = float("inf")
    if args.resume:
        start_epoch, best_val_loss = load_training_checkpoint(args.resume, model, optimizer, device)
    logger = ExperimentLogger(args.runs_dir, args.run_name, config={
        "task": "policy_v2_imitation_learning",
        "data": args.data,
        "cache": args.cache,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "save": args.save,
        "resume": args.resume,
        "device": str(device),
        "model": "HeadtrisPolicyValueNetV2",
        "input_feature_spec": feature_spec(args.effective_feature_version),
        "value_loss_weight": args.value_loss_weight,
        "estimated_flops": None,
        "flops_note": "FLOPs are not estimated in v2 to avoid adding heavyweight dependencies.",
    })
    print(f"run_id={logger.run_id}")
    epoch, final_metrics, best_val_loss = train_once(
        model,
        optimizer,
        dataset,
        args,
        device,
        logger=logger,
        start_epoch=start_epoch,
        best_val_loss=best_val_loss,
    )
    logger.write_summary({
        "best_val_loss": best_val_loss,
        "final_metrics": final_metrics,
        "checkpoint": str(args.save),
        "input_feature_spec": feature_spec(getattr(args, "effective_feature_version", "policy_v2")),
    })
    print(f"saved checkpoint: {args.save}")
    return epoch


if __name__ == "__main__":
    raise SystemExit(0 if main() >= 0 else 1)
