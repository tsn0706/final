from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.experiment_logger import count_parameters, model_size_mb
from tools.model_policy_v2 import HeadtrisPolicyValueNetV2
from tools.policy_v2_features import META_DIM, X_CLASSES, X_MIN, MemmapPolicyDataset, PolicyV2JsonlDataset, split_dataset
from tools.train_policy_v2 import evaluate


DEFAULT_DATASET_DIR = ROOT / "dataset"
DEFAULT_MODEL = ROOT / "models" / "policy_v2_imitation.pt"


def action_from_labels(hold: int, rotation: int, x_class: int) -> dict[str, int | bool]:
    return {
        "hold": bool(hold),
        "rotation": int(rotation),
        "x": int(x_class) + X_MIN,
    }


@torch.no_grad()
def print_examples(model, dataset, device, limit: int = 8) -> None:
    printed = 0
    for board, meta, hold, rotation, x, value in dataset:
        board = board.unsqueeze(0).to(device)
        meta = meta.unsqueeze(0).to(device)
        outputs = model(board, meta)
        pred = action_from_labels(
            int(outputs["hold"].argmax(dim=1).item()),
            int(outputs["rotation"].argmax(dim=1).item()),
            int(outputs["x"].argmax(dim=1).item()),
        )
        true = action_from_labels(int(hold.item()), int(rotation.item()), int(x.item()))
        print(f"example {printed + 1}: true={true} predicted={pred} value_target={float(value.item()):.3f} value_pred={float(outputs['value'].item()):.3f}")
        printed += 1
        if printed >= limit:
            return


@torch.no_grad()
def inference_time_ms(model, loader, device, repeats: int = 10) -> float:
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


def load_model(path: Path, device):
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get("config") or {}
    model = HeadtrisPolicyValueNetV2(
        board_channels=int(config.get("board_channels", 10)),
        meta_dim=int(config.get("meta_dim", META_DIM)),
        x_classes=int(config.get("x_classes", X_CLASSES)),
        trunk_type=str(config.get("trunk_type", "mlp")),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Headtris policy v2 checkpoint.")
    parser.add_argument("--data", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--cache", default="")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--value-loss-weight", type=float, default=0.1)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional smoke-test limit for usable samples.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu")
        args.device = "cpu"
    device = torch.device(args.device)
    model, _ = load_model(Path(args.model), device)
    dataset = MemmapPolicyDataset(args.cache, max_samples=args.max_samples) if args.cache else PolicyV2JsonlDataset(args.data, max_samples=args.max_samples)
    _, val_set = split_dataset(dataset)
    loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    metrics = evaluate(model, loader, device, value_loss_weight=args.value_loss_weight)
    print(
        f"eval_loss={metrics['loss']:.4f} "
        f"policy_loss={metrics['policy_loss']:.4f} "
        f"value_loss={metrics['value_loss']:.4f} "
        f"hold_acc={metrics['hold_acc']:.4f} "
        f"rotation_acc={metrics['rotation_acc']:.4f} "
        f"x_acc={metrics['x_acc']:.4f} "
        f"joint_acc={metrics['joint_acc']:.4f} "
        f"inference_time_ms={inference_time_ms(model, loader, device):.4f} "
        f"model_size_mb={model_size_mb(Path(args.model), model)} "
        f"parameters_count={count_parameters(model)}"
    )
    print_examples(model, val_set, device, limit=args.examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
