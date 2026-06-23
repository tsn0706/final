from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "reports" / "benchmarks" / "policy_comparison.csv"
DEFAULT_FIGURES_DIR = ROOT / "reports" / "figures"
DEFAULT_RUNS_REPORT_DIR = ROOT.parent / "shared" / "runs_report"
FILTER_FIELDS = ["policy_name", "policy_version", "experiment_name", "checkpoint", "dataset", "run_name", "policy_display_name"]
REPORT_TYPES = ["all", "benchmark", "run", "train", "eval", "analysis"]
PROFILES = {
    "all": {"include": [], "exclude": []},
    "final_report": {
        "include": ["policy_v2_imitation", "policy_v3_full"],
        "exclude": ["smoke", "50k", "debug", "last"],
    },
    "v3_ablation": {"include": ["policy_v3"], "exclude": ["smoke"]},
    "debug": {"include": [], "exclude": []},
}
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


def as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_keywords(value: str) -> list[str]:
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def profile_keywords(profile: str) -> tuple[list[str], list[str]]:
    if profile not in PROFILES:
        raise SystemExit(f"Unknown profile: {profile}. Choose one of: {', '.join(PROFILES)}")
    preset = PROFILES[profile]
    return list(preset["include"]), list(preset["exclude"])


def row_filter_text(row: dict[str, str]) -> str:
    return " ".join(str(row.get(field) or "") for field in FILTER_FIELDS).lower()


def include_row(row: dict[str, str], include: list[str], exclude: list[str]) -> bool:
    text = row_filter_text(row)
    if include and not any(keyword in text for keyword in include):
        return False
    if exclude and any(keyword in text for keyword in exclude):
        return False
    return True


def filter_rows(rows: list[dict[str, str]], include: list[str], exclude: list[str]) -> list[dict[str, str]]:
    return [row for row in rows if include_row(row, include, exclude)]


def filter_report_type(rows: list[dict[str, str]], report_type: str) -> list[dict[str, str]]:
    if report_type == "all":
        return rows
    return [row for row in rows if (row.get("report_type") or "") == report_type]


def checkpoint_stem(value: str) -> str:
    if not value:
        return ""
    path = PureWindowsPath(value)
    stem = path.stem
    if stem.lower() in {"last", "best"} and len(path.parts) >= 3:
        return path.parts[-3]
    return stem


def label_for(row: dict[str, str]) -> str:
    for field in ["experiment_name", "policy_display_name"]:
        value = (row.get(field) or "").strip()
        if value:
            return value
    checkpoint = checkpoint_stem(row.get("checkpoint") or "")
    if checkpoint:
        return checkpoint
    return row.get("policy_name") or "unknown"


def iter_run_dirs(runs_report_dir: Path) -> list[Path]:
    if not runs_report_dir.exists():
        return []
    return sorted(path for path in runs_report_dir.iterdir() if path.is_dir())


def read_run_history(run_dir: Path) -> list[dict[str, object]]:
    metrics_json = run_dir / "metrics.json"
    if metrics_json.exists():
        try:
            data = json.loads(metrics_json.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [row for row in data if isinstance(row, dict)]
        except json.JSONDecodeError:
            pass
    metrics_csv = run_dir / "metrics.csv"
    if metrics_csv.exists():
        with metrics_csv.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    return []


def run_label(run_dir: Path) -> str:
    return run_dir.name


def run_policy_kind(run_dir: Path) -> str:
    name = run_dir.name.lower()
    if "policy_v2" in name:
        return "policy_v2"
    if "policy_v3" in name:
        return "policy_v3"
    return name


def include_run(run_dir: Path, include: list[str], exclude: list[str]) -> bool:
    text = str(run_dir).lower()
    if include and not any(keyword in text for keyword in include):
        return False
    if exclude and any(keyword in text for keyword in exclude):
        return False
    return True


def load_run_histories(runs_report_dir: Path, include: list[str] | None = None, exclude: list[str] | None = None) -> list[tuple[Path, list[dict[str, object]]]]:
    include = include or []
    exclude = exclude or []
    histories = []
    for run_dir in iter_run_dirs(runs_report_dir):
        if not include_run(run_dir, include, exclude):
            continue
        history = read_run_history(run_dir)
        if history:
            histories.append((run_dir, history))
    return histories


def collect_series(rows: list[dict[str, str]], fields: list[str]):
    labels = [label_for(row) for row in rows]
    series = []
    for field in fields:
        values = [as_float(row.get(field)) for row in rows]
        if any(value is not None for value in values):
            series.append((field, values))
    return labels, series


def plot_grouped_bars(rows: list[dict[str, str]], fields: list[str], title: str, ylabel: str, out: Path) -> None:
    labels, series = collect_series(rows, fields)
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.8), 4.8))
    if labels and series:
        x_positions = list(range(len(labels)))
        width = min(0.8 / max(1, len(series)), 0.25)
        offsets = [(i - (len(series) - 1) / 2) * width for i in range(len(series))]
        for offset, (field, values) in zip(offsets, series):
            y = [0.0 if value is None else value for value in values]
            ax.bar([x + offset for x in x_positions], y, width=width, label=field)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No metric data", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_history_metric(histories: list[tuple[Path, list[dict[str, object]]]], metric: str, title: str, ylabel: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    plotted = False
    for run_dir, history in histories:
        points = []
        for index, row in enumerate(history, 1):
            epoch = as_int(row.get("epoch")) or index
            value = as_float(row.get(metric))
            if value is not None:
                points.append((epoch, value))
        if points:
            plotted = True
            ax.plot([epoch for epoch, _ in points], [value for _, value in points], marker="o", linewidth=1.6, label=run_label(run_dir))
    if plotted:
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, f"No {metric} history", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_train_vs_validation_loss(histories: list[tuple[Path, list[dict[str, object]]]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    plotted = False
    for run_dir, history in histories:
        for metric, style in [("train_loss", "-"), ("val_loss", "--")]:
            points = []
            for index, row in enumerate(history, 1):
                epoch = as_int(row.get("epoch")) or index
                value = as_float(row.get(metric))
                if value is not None:
                    points.append((epoch, value))
            if points:
                plotted = True
                ax.plot(
                    [epoch for epoch, _ in points],
                    [value for _, value in points],
                    linestyle=style,
                    marker="o",
                    linewidth=1.5,
                    label=f"{run_label(run_dir)} {metric}",
                )
    if plotted:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No train/validation loss history", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("Train vs Validation Loss")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_v2_vs_v3_loss(histories: list[tuple[Path, list[dict[str, object]]]], out: Path) -> bool:
    selected = []
    seen = set()
    for run_dir, history in histories:
        label = run_policy_kind(run_dir)
        if label in {"policy_v2", "policy_v3"} and label not in seen:
            selected.append((run_dir, history))
            seen.add(label)
    if {"policy_v2", "policy_v3"} - seen:
        return False
    plot_history_metric(selected, "val_loss", "V2 vs V3 Validation Loss", "Loss", out)
    return True


def plot_topk_curve(rows: list[dict[str, str]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    plotted = False
    for row in rows:
        points = []
        for k, field in [(1, "top1_acc"), (3, "top3_acc"), (5, "top5_acc"), (10, "top10_acc")]:
            value = as_float(row.get(field))
            if value is not None:
                points.append((k, value))
        if points:
            plotted = True
            ax.plot([k for k, _ in points], [value for _, value in points], marker="o", label=label_for(row))
    if plotted:
        ax.set_xlabel("K")
        ax.set_ylabel("Accuracy")
        ax.set_xticks([1, 3, 5, 10])
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No top-k data", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("Top-K Accuracy Curve")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Headtris policy comparison charts.")
    parser.add_argument("--comparison-csv", "--csv", dest="comparison_csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out-dir", default=str(DEFAULT_FIGURES_DIR))
    parser.add_argument("--runs-report-dir", default=str(DEFAULT_RUNS_REPORT_DIR))
    parser.add_argument("--include", default="", help="Comma-separated keywords. Keep rows/runs whose names contain any keyword.")
    parser.add_argument("--exclude", default="", help="Comma-separated keywords. Drop rows/runs whose names contain any keyword.")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="all")
    parser.add_argument("--report-type", choices=REPORT_TYPES, default="all")
    args = parser.parse_args()

    profile_include, profile_exclude = profile_keywords(args.profile)
    include = profile_include + parse_keywords(args.include)
    exclude = profile_exclude + parse_keywords(args.exclude)
    input_rows = filter_rows(read_rows(Path(args.comparison_csv)), include, exclude)
    effective_report_type = args.report_type
    if effective_report_type == "all":
        csv_report_types = {row.get("report_type") for row in input_rows if row.get("report_type")}
        if len(csv_report_types) == 1:
            effective_report_type = next(iter(csv_report_types))
    rows = filter_report_type(input_rows, effective_report_type)
    out_dir = Path(args.out_dir)
    histories = []
    if effective_report_type in {"all", "run"}:
        histories = load_run_histories(Path(args.runs_report_dir), include=include, exclude=exclude)
    specs = [
        ("policy_loss_comparison.png", ["loss", "val_loss", "train_loss"], "Policy Loss Comparison", "Loss"),
        ("policy_accuracy_comparison.png", ["top1_acc", "top3_acc", "top5_acc", "top10_acc", "hold_acc", "rotation_acc", "x_acc", "joint_acc"], "Policy Accuracy Comparison", "Accuracy"),
        ("illegal_action_rate.png", ["illegal_action_rate"], "Illegal Action Rate", "Rate"),
        ("action_efficiency.png", ["action_efficiency"], "Action Efficiency", "Efficiency"),
        ("inference_time.png", ["inference_time_ms"], "Inference Time", "Milliseconds"),
        ("model_size_comparison.png", ["model_size_mb"], "Model Size Comparison", "MB"),
        ("parameter_count_comparison.png", ["parameters_count"], "Parameter Count Comparison", "Parameters"),
        ("candidate_count_distribution.png", ["min_legal_placements", "p50", "p90", "p95", "p99", "max_legal_placements"], "Candidate Count Distribution", "Candidates"),
    ]
    for filename, fields, title, ylabel in specs:
        out = out_dir / filename
        plot_grouped_bars(rows, fields, title, ylabel, out)
        print(f"wrote {out}")
    topk_out = out_dir / "topk_accuracy_curve.png"
    plot_topk_curve(rows, topk_out)
    print(f"wrote {topk_out}")
    history_specs = [
        ("loss_curve.png", "val_loss", "Validation Loss Curve", "Loss"),
        ("top1_curve.png", "top1_acc", "Top-1 Accuracy Curve", "Accuracy"),
        ("top3_curve.png", "top3_acc", "Top-3 Accuracy Curve", "Accuracy"),
        ("top5_curve.png", "top5_acc", "Top-5 Accuracy Curve", "Accuracy"),
    ]
    for filename, metric, title, ylabel in history_specs:
        out = out_dir / filename
        plot_history_metric(histories, metric, title, ylabel, out)
        print(f"wrote {out}")
    train_val_out = out_dir / "train_vs_validation_loss.png"
    plot_train_vs_validation_loss(histories, train_val_out)
    print(f"wrote {train_val_out}")
    v2_v3_out = out_dir / "v2_vs_v3_loss_curve.png"
    if plot_v2_vs_v3_loss(histories, v2_v3_out):
        print(f"wrote {v2_v3_out}")
    else:
        if v2_v3_out.exists():
            v2_v3_out.unlink()
        print(f"skipped {v2_v3_out} (requires both policy_v2 and policy_v3 history)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
