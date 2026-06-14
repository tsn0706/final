from __future__ import annotations

import json
from pathlib import Path
from typing import Any


IDENTITY_FIELDS = [
    "policy_name",
    "policy_version",
    "checkpoint",
    "dataset",
    "samples",
    "date",
]

OFFLINE_FIELDS = [
    "loss",
    "top1_acc",
    "top3_acc",
    "top5_acc",
    "hold_acc",
    "rotation_acc",
    "x_acc",
    "joint_acc",
    "placement_acc",
]

ACTION_SPACE_FIELDS = [
    "total_action_space",
    "avg_legal_placements",
    "action_efficiency",
    "invalid_action_space_rate",
    "illegal_action_rate",
    "teacher_label_missing_rate",
]

PERFORMANCE_FIELDS = [
    "inference_time_ms",
    "model_size_mb",
    "parameters_count",
]

POLICY_REPORT_FIELDS = IDENTITY_FIELDS + OFFLINE_FIELDS + ACTION_SPACE_FIELDS + PERFORMANCE_FIELDS


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def empty_policy_report() -> dict[str, Any]:
    return {field: None for field in POLICY_REPORT_FIELDS}


def first_present(data: dict[str, Any], *keys: str):
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def nested(data: dict[str, Any], *keys: str):
    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def infer_policy_name(path: Path, data: dict[str, Any]) -> str | None:
    for key in ("policy_name", "policy", "policy_version"):
        value = data.get(key)
        if value:
            return str(value)
    name = path.stem.lower()
    if "policy_v3" in name:
        return "policy_v3"
    if "policy_v2" in name:
        return "policy_v2"
    if "cold_clear" in name:
        return "cold_clear"
    return path.stem


def infer_policy_version(path: Path, data: dict[str, Any]) -> str | None:
    value = data.get("policy_version") or nested(data, "cache_meta", "policy_version")
    if value:
        return str(value)
    name = path.stem.lower()
    if "policy_v3" in name:
        return "policy_v3"
    if "policy_v2" in name:
        return "policy_v2"
    return None


def normalize_policy_report(path: str | Path, data: dict[str, Any] | None = None) -> dict[str, Any]:
    path = Path(path)
    if data is None:
        data = load_json(path)
    row = empty_policy_report()

    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    split = data.get("split") if isinstance(data.get("split"), dict) else {}
    dataset_info = data.get("dataset") if isinstance(data.get("dataset"), dict) else {}

    row["policy_name"] = infer_policy_name(path, data)
    row["policy_version"] = infer_policy_version(path, data)
    row["checkpoint"] = first_present(data, "checkpoint", "model")
    row["dataset"] = first_present(data, "data", "cache")
    if row["dataset"] is None and not isinstance(data.get("dataset"), dict):
        row["dataset"] = data.get("dataset")
    row["samples"] = first_present(data, "samples", "sampled_rows", "total_decisions")
    if row["samples"] is None:
        row["samples"] = split.get("test_samples") or dataset_info.get("total")
    row["date"] = first_present(data, "created_at", "date")

    row["loss"] = first_present(data, "loss") or metrics.get("val_loss") or metrics.get("loss")
    row["top1_acc"] = first_present(data, "top1_acc") or metrics.get("top1_acc")
    row["top3_acc"] = first_present(data, "top3_acc") or metrics.get("top3_acc")
    row["top5_acc"] = first_present(data, "top5_acc") or metrics.get("top5_acc")
    row["hold_acc"] = first_present(data, "hold_acc", "hold_accuracy") or metrics.get("hold_acc")
    row["rotation_acc"] = first_present(data, "rotation_acc", "rotation_accuracy") or metrics.get("rotation_acc")
    row["x_acc"] = first_present(data, "x_acc", "x_accuracy") or metrics.get("x_acc")
    row["joint_acc"] = first_present(data, "joint_acc", "placement_accuracy") or metrics.get("joint_acc")
    row["placement_acc"] = first_present(data, "placement_acc", "placement_accuracy") or row["top1_acc"]

    row["total_action_space"] = first_present(data, "total_action_space", "v2_total_action_space")
    row["avg_legal_placements"] = first_present(data, "avg_legal_placements", "avg_candidate_count")
    row["action_efficiency"] = first_present(data, "action_efficiency", "avg_action_efficiency")
    row["invalid_action_space_rate"] = first_present(data, "invalid_action_space_rate", "avg_invalid_action_space_rate")
    row["illegal_action_rate"] = first_present(data, "illegal_action_rate")
    row["teacher_label_missing_rate"] = first_present(data, "teacher_label_missing_rate")

    row["inference_time_ms"] = first_present(data, "inference_time_ms", "inference_time_ms_per_decision") or metrics.get("inference_time_ms")
    row["model_size_mb"] = first_present(data, "model_size_mb") or metrics.get("model_size_mb")
    row["parameters_count"] = first_present(data, "parameters_count") or metrics.get("parameters_count")

    return row


def csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)
