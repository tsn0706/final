from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.model_imitation import HeadtrisImitationNet
from tools.experiment_logger import ExperimentLogger, count_parameters, model_size_mb


PIECES = ["I", "O", "T", "S", "Z", "J", "L"]
PIECE_TO_INDEX = {piece: index for index, piece in enumerate(PIECES)}
BOARD_CELLS = set(".IOTSZJLG")
X_MIN = -3
X_MAX = 12
QUEUE_PREVIEW = 5
META_DIM = 7 + 8 + QUEUE_PREVIEW * 7 + 3
DEFAULT_DATASET_DIR = ROOT / "dataset"
DEFAULT_SAVE = ROOT / "models" / "imitation_v1.pt"


@dataclass
class LoadedData:
    board: torch.Tensor
    meta: torch.Tensor
    hold: torch.Tensor
    rotation: torch.Tensor
    x: torch.Tensor
    total_rows: int
    skipped_rows: int


def dataset_paths(dataset_input: Path) -> list[Path]:
    if dataset_input.is_file():
        return [dataset_input]
    return sorted(path for path in dataset_input.glob("*.jsonl") if path.name != "interesting.jsonl")


def dataset_file_count(dataset_input: Path) -> int:
    return len(dataset_paths(dataset_input))


def iter_steps(paths: Iterable[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    yield path, line_no, json.loads(text)
                except json.JSONDecodeError:
                    yield path, line_no, None


def one_hot(index: int | None, size: int) -> list[float]:
    values = [0.0] * size
    if index is not None and 0 <= index < size:
        values[index] = 1.0
    return values


def parse_board(board: Any) -> np.ndarray | None:
    if not isinstance(board, str):
        return None
    rows = board.split("/")
    if len(rows) != 40:
        return None
    out = np.zeros((40, 10), dtype=np.float32)
    for y, row in enumerate(rows):
        if len(row) != 10 or set(row) - BOARD_CELLS:
            return None
        for x, cell in enumerate(row):
            out[y, x] = 0.0 if cell == "." else 1.0
    return out


def piece_index(piece: Any) -> int | None:
    return PIECE_TO_INDEX.get(piece) if isinstance(piece, str) else None


def build_meta(state: dict[str, Any]) -> np.ndarray | None:
    current = state.get("current")
    current_state = state.get("current_state") or {}
    if current is None and isinstance(current_state, dict):
        current = current_state.get("piece")
    current_idx = piece_index(current)
    if current_idx is None:
        return None

    hold = state.get("hold")
    hold_idx = piece_index(hold)
    hold_features = one_hot(hold_idx if hold_idx is not None else 7, 8)

    queue_features: list[float] = []
    queue = state.get("queue") or []
    if not isinstance(queue, list):
        queue = []
    for piece in queue[:QUEUE_PREVIEW]:
        queue_features.extend(one_hot(piece_index(piece), 7))
    while len(queue_features) < QUEUE_PREVIEW * 7:
        queue_features.extend([0.0] * 7)

    combo = max(-1.0, min(20.0, float(state.get("combo") or 0)))
    pending = max(0.0, min(40.0, float(state.get("pending_garbage") or 0)))
    misc = [
        (combo + 1.0) / 21.0,
        1.0 if state.get("b2b") else 0.0,
        pending / 40.0,
    ]
    return np.array(one_hot(current_idx, 7) + hold_features + queue_features + misc, dtype=np.float32)


def step_to_sample(step: dict[str, Any] | None):
    if not isinstance(step, dict):
        return None
    state = step.get("self_state")
    action = step.get("action")
    if not isinstance(state, dict) or not isinstance(action, dict):
        return None

    rotation = action.get("rotation")
    x = action.get("x")
    if not isinstance(rotation, int) or not 0 <= rotation <= 3:
        return None
    if not isinstance(x, (int, float)):
        return None
    x_int = int(x)
    if x_int != x or not X_MIN <= x_int <= X_MAX:
        return None

    board = parse_board(state.get("board"))
    meta = build_meta(state)
    if board is None or meta is None:
        return None

    return (
        board[None, :, :],
        meta,
        int(bool(action.get("hold"))),
        int(rotation),
        x_int - X_MIN,
    )


def load_dataset(dataset_input: Path) -> LoadedData:
    boards = []
    metas = []
    hold_labels = []
    rotation_labels = []
    x_labels = []
    total = 0
    skipped = 0

    paths = dataset_paths(dataset_input)
    if not paths:
        raise SystemExit(f"No dataset .jsonl files found in {dataset_input}")

    for _, _, step in iter_steps(paths):
        total += 1
        sample = step_to_sample(step)
        if sample is None:
            skipped += 1
            continue
        board, meta, hold, rotation, x = sample
        boards.append(board)
        metas.append(meta)
        hold_labels.append(hold)
        rotation_labels.append(rotation)
        x_labels.append(x)

    if not boards:
        raise SystemExit("No usable imitation samples found.")

    return LoadedData(
        board=torch.tensor(np.stack(boards), dtype=torch.float32),
        meta=torch.tensor(np.stack(metas), dtype=torch.float32),
        hold=torch.tensor(hold_labels, dtype=torch.long),
        rotation=torch.tensor(rotation_labels, dtype=torch.long),
        x=torch.tensor(x_labels, dtype=torch.long),
        total_rows=total,
        skipped_rows=skipped,
    )


def split_dataset(data: LoadedData, val_ratio: float = 0.1, seed: int = 1337):
    dataset = TensorDataset(data.board, data.meta, data.hold, data.rotation, data.x)
    val_size = max(1, int(len(dataset) * val_ratio)) if len(dataset) > 1 else 0
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    if val_size == 0:
        return dataset, dataset
    return random_split(dataset, [train_size, val_size], generator=generator)


def compute_loss(outputs: dict[str, torch.Tensor], hold, rotation, x, criterion):
    hold_loss = criterion(outputs["hold"], hold)
    rotation_loss = criterion(outputs["rotation"], rotation)
    x_loss = criterion(outputs["x"], x)
    return hold_loss + rotation_loss + x_loss


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    correct_hold = 0
    correct_rotation = 0
    correct_x = 0
    correct_joint = 0
    for board, meta, hold, rotation, x in loader:
        board = board.to(device)
        meta = meta.to(device)
        hold = hold.to(device)
        rotation = rotation.to(device)
        x = x.to(device)
        outputs = model(board, meta)
        loss = compute_loss(outputs, hold, rotation, x, criterion)
        batch = hold.size(0)
        total_loss += float(loss.item()) * batch
        total += batch
        hold_pred = outputs["hold"].argmax(dim=1)
        rotation_pred = outputs["rotation"].argmax(dim=1)
        x_pred = outputs["x"].argmax(dim=1)
        correct_hold += int((hold_pred == hold).sum().item())
        correct_rotation += int((rotation_pred == rotation).sum().item())
        correct_x += int((x_pred == x).sum().item())
        correct_joint += int(((hold_pred == hold) & (rotation_pred == rotation) & (x_pred == x)).sum().item())
    if total == 0:
        return {"loss": 0.0, "hold_acc": 0.0, "rotation_acc": 0.0, "x_acc": 0.0, "joint_acc": 0.0}
    return {
        "loss": total_loss / total,
        "hold_acc": correct_hold / total,
        "rotation_acc": correct_rotation / total,
        "x_acc": correct_x / total,
        "joint_acc": correct_joint / total,
    }


def checkpoint_config(args) -> dict[str, Any]:
    return {
        "model": "HeadtrisImitationNet",
        "meta_dim": META_DIM,
        "x_classes": X_MAX - X_MIN + 1,
        "queue_preview": QUEUE_PREVIEW,
        "batch_size": args.batch_size,
        "lr": args.lr,
    }


def checkpoint_payload(model, optimizer, args, epoch: int, metrics: dict[str, float]) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": checkpoint_config(args),
        "piece_mapping": PIECE_TO_INDEX,
        "x_min": X_MIN,
        "x_max": X_MAX,
        "input_feature_spec": {
            "board": "1x40x10 occupied cells",
            "current_piece": "one-hot 7",
            "hold_piece": "one-hot 8 including null",
            "queue": "first 5 pieces, each one-hot 7, zero padded",
            "misc": "combo normalized, b2b, pending_garbage normalized",
        },
        "epoch": epoch,
        "val_metrics": metrics,
    }


def save_checkpoint(path: Path, model, optimizer, args, epoch: int, metrics: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_payload(model, optimizer, args, epoch, metrics), path)


@torch.no_grad()
def measure_inference_time_ms(model, data: LoadedData, device, samples: int = 256, repeats: int = 10) -> float:
    model.eval()
    count = min(samples, len(data.hold))
    if count <= 0:
        return 0.0
    board = data.board[:count].to(device)
    meta = data.meta[:count].to(device)
    for _ in range(2):
        model(board, meta)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        model(board, meta)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) * 1000
    return elapsed / repeats


def train_once(
    model,
    optimizer,
    data: LoadedData,
    args,
    device,
    logger: ExperimentLogger | None = None,
    dataset_files_count: int = 0,
    start_epoch: int = 0,
    best_val_loss: float = float("inf"),
) -> tuple[int, dict[str, float], float]:
    train_set, val_set = split_dataset(data)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    final_metrics = {}

    for local_epoch in range(1, args.epochs + 1):
        epoch = start_epoch + local_epoch
        model.train()
        total_loss = 0.0
        total = 0
        for board, meta, hold, rotation, x in train_loader:
            board = board.to(device)
            meta = meta.to(device)
            hold = hold.to(device)
            rotation = rotation.to(device)
            x = x.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(board, meta)
            loss = compute_loss(outputs, hold, rotation, x, criterion)
            loss.backward()
            optimizer.step()
            batch = hold.size(0)
            total_loss += float(loss.item()) * batch
            total += batch

        train_loss = total_loss / max(1, total)
        final_metrics = evaluate(model, val_loader, device)
        final_metrics["train_loss"] = train_loss
        print(
            f"epoch={epoch} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={final_metrics['loss']:.4f} "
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
                    "dataset_files_count": dataset_files_count,
                    "dataset_steps_count": data.total_rows,
                    "inference_time_ms": round(measure_inference_time_ms(model, data, device), 4),
                    "model_size_mb": model_size_mb(Path(args.save), model),
                    "parameters_count": count_parameters(model),
                    "estimated_flops": None,
                    "flops_note": "not_estimated_v1_no_heavy_dependency",
                })
                logger.write_summary({
                    "best_val_loss": best_val_loss,
                    "final_metrics": final_metrics,
                    "checkpoint": str(args.save),
                })

    return start_epoch + args.epochs, final_metrics, best_val_loss


def run_report_step(label: str, command: list[str]) -> None:
    print(label, flush=True)
    try:
        result = subprocess.run(command, cwd=ROOT, check=False)
    except Exception as exc:
        print(f"[AutoReport] failed: {exc}", file=sys.stderr)
        return
    if result.returncode != 0:
        print(f"[AutoReport] command exited with code {result.returncode}: {' '.join(command)}", file=sys.stderr)


def run_auto_report(args) -> None:
    run_report_step("[AutoReport] generating figures...", [
        sys.executable,
        str(ROOT / "tools" / "plot_experiments.py"),
        "--runs-dir",
        args.runs_dir,
        "--out",
        str(ROOT / "reports" / "figures"),
    ])
    run_report_step("[AutoReport] comparing models...", [
        sys.executable,
        str(ROOT / "tools" / "compare_models.py"),
        "--model",
        args.save,
        "--data",
        args.data,
        "--out",
        str(ROOT / "reports" / "model_comparison.csv"),
    ])
    run_report_step("[AutoReport] generating report...", [
        sys.executable,
        str(ROOT / "tools" / "generate_ai_report.py"),
        "--runs-dir",
        args.runs_dir,
        "--comparison",
        str(ROOT / "reports" / "model_comparison.csv"),
        "--out",
        str(ROOT / "reports" / "ai_training_report.md"),
    ])
    print("[AutoReport] done", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a Headtris imitation model from dataset JSONL files.")
    parser.add_argument("--data", default=str(DEFAULT_DATASET_DIR), help="Dataset directory or one .jsonl file.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    parser.add_argument("--watch", action="store_true", help="Rescan data every 30 seconds and keep training.")
    parser.add_argument("--run-name", default="imitation_v1")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--auto-report", action="store_true", help="Generate figures, model comparison, and report after training.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(1337)
    np.random.seed(1337)
    torch.manual_seed(1337)

    device = torch.device(args.device)
    model = HeadtrisImitationNet(meta_dim=META_DIM, x_classes=X_MAX - X_MIN + 1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    epoch = 0
    best_val_loss = float("inf")
    logger = ExperimentLogger(args.runs_dir, args.run_name, config={
        "task": "imitation_learning",
        "data": args.data,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "save": args.save,
        "watch": args.watch,
        "device": str(device),
        "model": "HeadtrisImitationNet",
        "estimated_flops": None,
        "flops_note": "FLOPs are not estimated in v1 to avoid adding heavyweight dependencies.",
    })
    print(f"run_id={logger.run_id}")

    while True:
        data_path = Path(args.data)
        data = load_dataset(data_path)
        print(f"loaded usable={len(data.hold)} total={data.total_rows} skipped={data.skipped_rows}")
        epoch, final_metrics, best_val_loss = train_once(
            model,
            optimizer,
            data,
            args,
            device,
            logger=logger,
            dataset_files_count=dataset_file_count(data_path),
            start_epoch=epoch,
            best_val_loss=best_val_loss,
        )
        logger.write_summary({
            "best_val_loss": best_val_loss,
            "final_metrics": final_metrics,
            "checkpoint": str(args.save),
        })
        if not args.watch:
            break
        print("watch mode: sleeping 30 seconds before rescanning dataset...")
        time.sleep(30)

    print(f"saved checkpoint: {args.save}")
    if args.auto_report:
        run_auto_report(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
