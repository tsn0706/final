from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "reports" / "benchmarks" / "policy_comparison.csv"
DEFAULT_FIGURES_DIR = ROOT / "reports" / "figures"
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_FIGURES_DIR / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def as_float(value: str | None):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def label_for(row: dict[str, str]) -> str:
    policy = row.get("policy_name") or "unknown"
    checkpoint = Path(row.get("checkpoint") or "").stem
    return f"{policy}\n{checkpoint}" if checkpoint else policy


def best_accuracy(row: dict[str, str]):
    for field in ("placement_acc", "top1_acc", "joint_acc", "hold_acc"):
        value = as_float(row.get(field))
        if value is not None:
            return value
    return None


def plot_bar(rows: list[dict[str, str]], metric: Callable[[dict[str, str]], float | None], title: str, ylabel: str, out: Path) -> None:
    items = [(label_for(row), metric(row)) for row in rows]
    items = [(label, value) for label, value in items if value is not None]
    fig, ax = plt.subplots(figsize=(max(6, len(items) * 1.8), 4))
    if items:
        labels = [label for label, _ in items]
        values = [value for _, value in items]
        ax.bar(labels, values, color="#3b82f6")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelrotation=25)
    else:
        ax.text(0.5, 0.5, "No metric data", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Headtris policy comparison charts.")
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out-dir", default=str(DEFAULT_FIGURES_DIR))
    args = parser.parse_args()

    rows = read_rows(Path(args.csv))
    out_dir = Path(args.out_dir)
    plot_bar(rows, best_accuracy, "Policy Accuracy Comparison", "Accuracy", out_dir / "policy_accuracy_comparison.png")
    plot_bar(rows, lambda row: as_float(row.get("illegal_action_rate")), "Illegal Action Rate", "Rate", out_dir / "illegal_action_rate.png")
    plot_bar(rows, lambda row: as_float(row.get("inference_time_ms")), "Inference Time", "Milliseconds", out_dir / "inference_time.png")
    plot_bar(rows, lambda row: as_float(row.get("action_efficiency")), "Action Efficiency", "Efficiency", out_dir / "action_efficiency.png")
    print(f"wrote {out_dir / 'policy_accuracy_comparison.png'}")
    print(f"wrote {out_dir / 'illegal_action_rate.png'}")
    print(f"wrote {out_dir / 'inference_time.png'}")
    print(f"wrote {out_dir / 'action_efficiency.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
