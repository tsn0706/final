from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


IDENTITY_FIELDS = [
    "policy_name",
    "policy_version",
    "checkpoint",
    "dataset",
    "samples",
    "date",
    "experiment_name",
    "split",
    "report_type",
]

LOSS_FIELDS = [
    "loss",
    "train_loss",
    "val_loss",
    "policy_loss",
    "value_loss",
]

ACCURACY_FIELDS = [
    "top1_acc",
    "top3_acc",
    "top5_acc",
    "top10_acc",
    "hold_acc",
    "rotation_acc",
    "x_acc",
    "joint_acc",
    "placement_acc",
]

ACTION_SPACE_FIELDS = [
    "total_action_space",
    "avg_legal_placements",
    "min_legal_placements",
    "max_legal_placements",
    "action_efficiency",
    "invalid_action_space_rate",
    "illegal_action_rate",
    "teacher_label_missing_rate",
]

CANDIDATE_DISTRIBUTION_FIELDS = [
    "p50",
    "p90",
    "p95",
    "p99",
    "count_over_80",
    "count_over_96",
    "count_over_128",
]

PERFORMANCE_FIELDS = [
    "inference_time_ms",
    "model_size_mb",
    "parameters_count",
]

LIVE_GAMEPLAY_FIELDS = [
    "games",
    "win_rate",
    "avg_pieces",
    "top_out_rate",
    "avg_attack",
    "avg_apm",
    "avg_combo",
    "avg_b2b",
]

SEARCH_BASELINE_FIELDS = [
    "avg_decision_ms",
    "nodes",
    "depth",
    "placement_match_rate",
]

POLICY_REPORT_FIELDS = (
    IDENTITY_FIELDS
    + LOSS_FIELDS
    + ACCURACY_FIELDS
    + ACTION_SPACE_FIELDS
    + CANDIDATE_DISTRIBUTION_FIELDS
    + PERFORMANCE_FIELDS
    + LIVE_GAMEPLAY_FIELDS
    + SEARCH_BASELINE_FIELDS
)


ALIASES = {
    "checkpoint": ["checkpoint", "model"],
    "dataset": ["data", "cache", "dataset"],
    "samples": ["samples", "sampled_rows", "total_decisions", "num_samples", "dataset_steps_count"],
    "date": ["created_at", "date", "timestamp"],
    "experiment_name": ["experiment_name", "run_name", "run_id", "name"],
    "report_type": ["report_type"],
    "loss": ["loss", "val_loss", "eval_loss"],
    "top1_acc": ["top1_acc", "placement_acc", "placement_accuracy"],
    "top3_acc": ["top3_acc"],
    "top5_acc": ["top5_acc"],
    "top10_acc": ["top10_acc"],
    "hold_acc": ["hold_acc", "hold_accuracy"],
    "rotation_acc": ["rotation_acc", "rotation_accuracy"],
    "x_acc": ["x_acc", "x_accuracy"],
    "joint_acc": ["joint_acc", "joint_accuracy", "placement_accuracy"],
    "placement_acc": ["placement_acc", "placement_accuracy", "top1_acc"],
    "total_action_space": ["total_action_space", "v2_total_action_space"],
    "action_efficiency": ["action_efficiency", "avg_action_efficiency"],
    "invalid_action_space_rate": ["invalid_action_space_rate", "avg_invalid_action_space_rate"],
    "inference_time_ms": ["inference_time_ms", "inference_time_ms_per_decision"],
    "avg_decision_ms": ["avg_decision_ms", "decision_time_ms", "inference_time_ms_per_decision"],
}


NESTED_KEYS = [
    "metrics",
    "final_metrics",
    "final",
    "val_metrics",
    "eval_metrics",
    "best",
    "summary",
    "config",
    "args",
    "offline",
    "action_space",
    "candidate_distribution",
    "performance",
    "live_gameplay",
    "search",
    "search_baseline",
]


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def empty_policy_report() -> dict[str, Any]:
    return {field: None for field in POLICY_REPORT_FIELDS}


def meaningful(value: Any) -> bool:
    return value is not None and value != ""


def scalar_or_none(value: Any):
    if isinstance(value, (dict, list, tuple)):
        return None
    return value if meaningful(value) else None


def flatten_report(data: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}

    def visit(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_prefix = f"{prefix}.{key}" if prefix else str(key)
                visit(child_prefix, child)
        elif prefix:
            flat[prefix] = value

    visit("", data)
    return flat


def first_flat(flat: dict[str, Any], *keys: str):
    for key in keys:
        value = scalar_or_none(flat.get(key))
        if value is not None:
            return value
    for parent in NESTED_KEYS:
        for key in keys:
            value = scalar_or_none(flat.get(f"{parent}.{key}"))
            if value is not None:
                return value
    return None


def infer_policy_name(path: Path, data: dict[str, Any], flat: dict[str, Any]) -> str | None:
    for key in ("policy_name", "policy", "policy_version"):
        value = first_flat(flat, key)
        if value:
            return str(value)
    name = path.stem.lower()
    if "policy_v4" in name:
        return "policy_v4"
    if "policy_v3" in name:
        return "policy_v3"
    if "policy_v2" in name:
        return "policy_v2"
    if "cold_clear" in name:
        return "cold_clear"
    return path.stem


def infer_policy_version(path: Path, flat: dict[str, Any]) -> str | None:
    value = first_flat(flat, "policy_version", "cache_meta.policy_version")
    if value:
        return str(value)
    name = path.stem.lower()
    if "policy_v4" in name:
        return "policy_v4"
    if "policy_v3" in name:
        return "policy_v3"
    if "policy_v2" in name:
        return "policy_v2"
    return None


def field_value(field: str, flat: dict[str, Any]):
    keys = ALIASES.get(field, [field])
    return first_flat(flat, *keys)


def normalize_policy_report(path: str | Path, data: dict[str, Any] | None = None) -> dict[str, Any]:
    path = Path(path)
    if data is None:
        data = load_json(path)
    flat = flatten_report(data)
    row = empty_policy_report()

    row["policy_name"] = infer_policy_name(path, data, flat)
    row["policy_version"] = infer_policy_version(path, flat)

    for field in POLICY_REPORT_FIELDS:
        if row.get(field) is not None:
            continue
        row[field] = field_value(field, flat)

    dataset_value = row.get("dataset")
    if isinstance(dataset_value, dict):
        row["dataset"] = None
    if row["samples"] is None:
        row["samples"] = first_flat(flat, "split.test_samples", "dataset.total", "cache_meta.num_samples")
    if row["placement_acc"] is None:
        row["placement_acc"] = row.get("top1_acc") or row.get("joint_acc")
    if row["loss"] is None:
        row["loss"] = row.get("val_loss") or row.get("train_loss")

    return row


def load_policy_run_report(run_dir: str | Path) -> dict[str, Any] | None:
    run_dir = Path(run_dir)
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return None
    data = load_json(summary_path)
    config_path = run_dir / "config.json"
    if config_path.exists():
        try:
            data["config"] = load_json(config_path)
        except json.JSONDecodeError:
            data["config"] = {}
    data.setdefault("experiment_name", run_dir.name)
    data.setdefault("run_id", run_dir.name)
    lower_name = run_dir.name.lower()
    if not data.get("policy_name"):
        if "policy_v2" in lower_name:
            data["policy_name"] = "policy_v2"
        elif "policy_v3" in lower_name:
            data["policy_name"] = "policy_v3"
    if not data.get("policy_version"):
        data["policy_version"] = data.get("policy_name")
    data.setdefault("date", datetime.fromtimestamp(run_dir.stat().st_mtime, tz=timezone.utc).isoformat())
    if not data.get("checkpoint"):
        best_checkpoint = run_dir / "checkpoints" / "best.pt"
        last_checkpoint = run_dir / "checkpoints" / "last.pt"
        if best_checkpoint.exists():
            data["checkpoint"] = str(best_checkpoint)
        elif last_checkpoint.exists():
            data["checkpoint"] = str(last_checkpoint)
    return data


def normalize_policy_run(run_dir: str | Path) -> dict[str, Any] | None:
    data = load_policy_run_report(run_dir)
    if data is None:
        return None
    return normalize_policy_report(Path(run_dir) / "summary.json", data)


def csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)
