from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_runs(runs_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(runs_dir.glob("*/metrics.csv")):
        df = pd.read_csv(path)
        if df.empty:
            continue
        df["run_id"] = path.parent.name
        frames.append(df)
    if not frames:
        raise SystemExit(f"No metrics.csv files found under {runs_dir}")
    return pd.concat(frames, ignore_index=True)


def save_line(df: pd.DataFrame, out: Path, y_columns: list[str], title: str, ylabel: str) -> None:
    plt.figure(figsize=(10, 6))
    for run_id, group in df.groupby("run_id"):
        for column in y_columns:
            if column in group:
                label = f"{run_id} {column}" if len(y_columns) > 1 else run_id
                plt.plot(group["epoch"], group[column], marker="o", linewidth=1.8, label=label)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.25)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out)
    plt.close()


def save_bar(df: pd.DataFrame, out: Path, column: str, title: str, ylabel: str) -> None:
    latest = df.sort_values("epoch").groupby("run_id").tail(1)
    if len(latest) < 2 or column not in latest:
        return
    plt.figure(figsize=(10, 6))
    plt.bar(latest["run_id"], latest[column])
    plt.title(title)
    plt.xlabel("Run")
    plt.ylabel(ylabel)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Headtris AI experiment metrics.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out", default="reports/figures")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out = Path(args.out)
    df = load_runs(runs_dir)

    save_line(df, out / "loss_curve.png", ["train_loss", "val_loss"], "Training and Validation Loss", "Loss")
    save_line(df, out / "train_vs_validation_loss.png", ["train_loss", "val_loss"], "Train vs Validation Loss", "Loss")
    save_line(df, out / "accuracy_curve.png", ["hold_acc", "rotation_acc", "x_acc"], "Action Head Accuracy", "Accuracy")
    save_line(df, out / "joint_accuracy_curve.png", ["joint_acc"], "Joint Action Accuracy", "Joint Accuracy")
    save_bar(df, out / "inference_time_comparison.png", "inference_time_ms", "Inference Time Comparison", "Inference time (ms)")
    save_bar(df, out / "model_size_comparison.png", "model_size_mb", "Model Size Comparison", "Model size (MB)")

    print(f"figures: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
