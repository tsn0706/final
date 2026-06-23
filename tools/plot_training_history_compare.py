from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "reports" / "figures_training_compare"
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = (ROOT / resolved).resolve()
    return resolved


def latest_policy_v3_run(runs_report_dir: Path) -> Path:
    candidates = sorted(
        (path for path in runs_report_dir.iterdir() if path.is_dir() and "policy_v3" in path.name.lower()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise SystemExit(f"No policy_v3 run found under {runs_report_dir}")
    return candidates[0]


def read_history(run_dir: Path) -> list[dict[str, object]]:
    metrics_csv = run_dir / "metrics.csv"
    if metrics_csv.exists():
        with metrics_csv.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    metrics_json = run_dir / "metrics.json"
    if metrics_json.exists():
        data = json.loads(metrics_json.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
    raise SystemExit(f"No metrics.csv or metrics.json found in {run_dir}")


def as_float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def as_int(value, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def collect_points(history: list[dict[str, object]], field: str) -> list[tuple[int, float]]:
    points = []
    for index, row in enumerate(history, 1):
        value = as_float(row.get(field))
        if value is None:
            continue
        points.append((as_int(row.get("epoch"), index), value))
    return points


def missing_fields(history: list[dict[str, object]], fields: list[str]) -> list[str]:
    missing = []
    for field in fields:
        if not any(as_float(row.get(field)) is not None for row in history):
            missing.append(field)
    return missing


def print_missing(label: str, history: list[dict[str, object]], fields: list[str]) -> None:
    missing = missing_fields(history, fields)
    if missing:
        print(f"{label} missing fields: {', '.join(missing)}")


def plot_lines(series: list[tuple[str, list[tuple[int, float]]]], title: str, ylabel: str, out: Path) -> bool:
    valid = [(label, points) for label, points in series if points]
    if not valid:
        print(f"skipped {out} (no metric data)")
        return False
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for label, points in valid:
        ax.plot([epoch for epoch, _ in points], [value for _, value in points], marker="o", linewidth=1.7, label=label)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")
    return True


def run_name(path: Path) -> str:
    return path.name


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot V2 vs V3 training history curves from shared/runs_report.")
    parser.add_argument("--v2-run", default=str(ROOT.parent / "shared" / "runs_report" / "20260610_061241_policy_v2_imitation"))
    parser.add_argument("--v3-run", default="", help="Policy V3 run directory. Defaults to latest policy_v3 run under --runs-report-dir.")
    parser.add_argument("--runs-report-dir", default=str(ROOT.parent / "shared" / "runs_report"))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    v2_run = resolve_path(args.v2_run)
    runs_report_dir = resolve_path(args.runs_report_dir)
    v3_run = resolve_path(args.v3_run) if args.v3_run else latest_policy_v3_run(runs_report_dir)
    out_dir = resolve_path(args.out_dir)

    if not v2_run.exists():
        raise SystemExit(f"V2 run not found: {v2_run}")
    if not v3_run.exists():
        raise SystemExit(f"V3 run not found: {v3_run}")

    v2_history = read_history(v2_run)
    v3_history = read_history(v3_run)

    print(f"v2_run: {v2_run}")
    print(f"v3_run: {v3_run}")
    print(f"v2_epochs: {len(v2_history)}")
    print(f"v3_epochs: {len(v3_history)}")

    print_missing("V2", v2_history, ["train_loss", "val_loss", "joint_acc", "hold_acc", "rotation_acc", "x_acc"])
    print_missing("V3", v3_history, ["train_loss", "val_loss", "top1_acc", "top3_acc", "top5_acc"])

    v2_label = run_name(v2_run)
    v3_label = run_name(v3_run)
    plots = [
        (
            "v2_v3_train_loss_curve.png",
            [(f"{v2_label} train_loss", collect_points(v2_history, "train_loss")), (f"{v3_label} train_loss", collect_points(v3_history, "train_loss"))],
            "V2 vs V3 Train Loss",
            "Train Loss",
        ),
        (
            "v2_v3_val_loss_curve.png",
            [(f"{v2_label} val_loss", collect_points(v2_history, "val_loss")), (f"{v3_label} val_loss", collect_points(v3_history, "val_loss"))],
            "V2 vs V3 Validation Loss",
            "Validation Loss",
        ),
        (
            "v2_v3_train_vs_val_loss.png",
            [
                (f"{v2_label} train_loss", collect_points(v2_history, "train_loss")),
                (f"{v2_label} val_loss", collect_points(v2_history, "val_loss")),
                (f"{v3_label} train_loss", collect_points(v3_history, "train_loss")),
                (f"{v3_label} val_loss", collect_points(v3_history, "val_loss")),
            ],
            "V2 vs V3 Train vs Validation Loss",
            "Loss",
        ),
        (
            "v2_joint_vs_v3_top1_curve.png",
            [(f"{v2_label} joint_acc", collect_points(v2_history, "joint_acc")), (f"{v3_label} top1_acc", collect_points(v3_history, "top1_acc"))],
            "V2 Joint Accuracy vs V3 Top-1 Accuracy",
            "Accuracy",
        ),
        (
            "v3_topk_curve.png",
            [
                (f"{v3_label} top1_acc", collect_points(v3_history, "top1_acc")),
                (f"{v3_label} top3_acc", collect_points(v3_history, "top3_acc")),
                (f"{v3_label} top5_acc", collect_points(v3_history, "top5_acc")),
            ],
            "V3 Top-K Accuracy",
            "Accuracy",
        ),
    ]
    written = 0
    for filename, series, title, ylabel in plots:
        if plot_lines(series, title, ylabel, out_dir / filename):
            written += 1
    print(f"figures_written: {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
