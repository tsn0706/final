from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.model_imitation import HeadtrisImitationNet
from tools.train_imitation import META_DIM, X_MIN, dataset_paths, evaluate, iter_steps, load_dataset, split_dataset, step_to_sample


DEFAULT_DATASET_DIR = ROOT / "dataset"
DEFAULT_MODEL = ROOT / "models" / "imitation_v1.pt"


def action_from_labels(hold: int, rotation: int, x_class: int) -> dict[str, int | bool]:
    return {
        "hold": bool(hold),
        "rotation": int(rotation),
        "x": int(x_class) + X_MIN,
    }


@torch.no_grad()
def print_examples(model, dataset_input: Path, device, limit: int = 8) -> None:
    printed = 0
    for _, _, step in iter_steps(dataset_paths(dataset_input)):
        sample = step_to_sample(step)
        if sample is None:
            continue
        board, meta, hold, rotation, x = sample
        board_tensor = torch.tensor(board[None, :, :, :], dtype=torch.float32, device=device)
        meta_tensor = torch.tensor(meta[None, :], dtype=torch.float32, device=device)
        outputs = model(board_tensor, meta_tensor)
        pred = action_from_labels(
            int(outputs["hold"].argmax(dim=1).item()),
            int(outputs["rotation"].argmax(dim=1).item()),
            int(outputs["x"].argmax(dim=1).item()),
        )
        true = action_from_labels(hold, rotation, x)
        print(f"example {printed + 1}: true={true} predicted={pred}")
        printed += 1
        if printed >= limit:
            return


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Headtris imitation checkpoint.")
    parser.add_argument("--data", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    checkpoint = torch.load(args.model, map_location=device)
    config = checkpoint.get("config") or {}
    model = HeadtrisImitationNet(
        meta_dim=int(config.get("meta_dim", META_DIM)),
        x_classes=int(config.get("x_classes", 16)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    data = load_dataset(Path(args.data))
    _, val_set = split_dataset(data)
    loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    metrics = evaluate(model, loader, device)
    print(
        f"eval_loss={metrics['loss']:.4f} "
        f"hold_acc={metrics['hold_acc']:.4f} "
        f"rotation_acc={metrics['rotation_acc']:.4f} "
        f"x_acc={metrics['x_acc']:.4f} "
        f"joint_acc={metrics['joint_acc']:.4f}"
    )
    print_examples(model, Path(args.data), device, limit=args.examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
