from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


METRIC_FIELDS = [
    "epoch",
    "steps",
    "train_loss",
    "val_loss",
    "hold_acc",
    "rotation_acc",
    "x_acc",
    "joint_acc",
    "learning_rate",
    "dataset_files_count",
    "dataset_steps_count",
    "inference_time_ms",
    "model_size_mb",
    "parameters_count",
    "estimated_flops",
    "flops_note",
]


def safe_name(value: str | None, fallback: str = "imitation_v1") -> str:
    text = (value or fallback).strip().lower()
    text = re.sub(r"[^a-z0-9_.-]+", "_", text)
    return text.strip("_") or fallback


def make_run_id(run_name: str | None = None) -> str:
    suffix = safe_name(run_name)
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{suffix}"


def count_parameters(model: Any) -> int:
    return int(sum(param.numel() for param in model.parameters()))


def model_size_mb(path: Path | None = None, model: Any | None = None) -> float | None:
    if path and path.exists():
        return round(path.stat().st_size / (1024 * 1024), 4)
    if model is not None:
        total_bytes = sum(param.numel() * param.element_size() for param in model.parameters())
        total_bytes += sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
        return round(total_bytes / (1024 * 1024), 4)
    return None


class ExperimentLogger:
    def __init__(self, runs_dir: str | Path = "runs", run_name: str | None = None, config: dict[str, Any] | None = None):
        self.runs_dir = Path(runs_dir)
        self.run_id = make_run_id(run_name)
        self.run_dir = self.runs_dir / self.run_id
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.metrics_csv = self.run_dir / "metrics.csv"
        self.metrics_json = self.run_dir / "metrics.json"
        self.config_json = self.run_dir / "config.json"
        self.summary_json = self.run_dir / "summary.json"
        self.metrics: list[dict[str, Any]] = []

        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.write_json(self.config_json, config or {})
        self.write_metrics_csv()
        self.write_json(self.metrics_json, self.metrics)

    def write_json(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_metrics_csv(self) -> None:
        self.metrics_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=METRIC_FIELDS)
            writer.writeheader()
            for row in self.metrics:
                writer.writerow({field: row.get(field) for field in METRIC_FIELDS})

    def log_epoch(self, row: dict[str, Any]) -> None:
        clean = {field: row.get(field) for field in METRIC_FIELDS}
        self.metrics.append(clean)
        self.write_metrics_csv()
        self.write_json(self.metrics_json, self.metrics)

    def write_summary(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        best = None
        if self.metrics:
            best = min(self.metrics, key=lambda row: float(row.get("val_loss") or 0))
        summary = {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "epochs": len(self.metrics),
            "best": best,
            "final": self.metrics[-1] if self.metrics else None,
            "estimated_flops": None,
            "flops_note": "FLOPs are not estimated in v1 to avoid adding heavyweight dependencies.",
        }
        if extra:
            summary.update(extra)
        self.write_json(self.summary_json, summary)
        return summary
