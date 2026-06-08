from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.experiment_logger import count_parameters
from tools.model_imitation import HeadtrisImitationNet
from tools.train_imitation import META_DIM, evaluate, load_dataset, split_dataset


FIELDS = [
    "model_name",
    "bits",
    "model_size_mb",
    "inference_time_ms",
    "hold_acc",
    "rotation_acc",
    "x_acc",
    "joint_acc",
    "model_size_reduction_pct",
    "inference_time_reduction_pct",
    "accuracy_drop_pct",
    "checkpoint",
    "status",
    "pruning_status",
]


def load_model(path: Path, device) -> tuple[HeadtrisImitationNet, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint.get("config") or {}
    model = HeadtrisImitationNet(
        meta_dim=int(config.get("meta_dim", META_DIM)),
        x_classes=int(config.get("x_classes", 16)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def save_state(path: Path, model, extra: dict[str, Any]) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), **extra}, path)
    return round(path.stat().st_size / (1024 * 1024), 4)


@torch.no_grad()
def inference_time_ms(model, loader, device, repeats: int = 5) -> float:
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
    return round((time.perf_counter() - started) * 1000 / repeats, 4)


def row_for(model_name: str, bits: str, model, loader, device, size_mb: float, checkpoint: str, status: str, pruning_status: str = "") -> dict[str, Any]:
    metrics = evaluate(model, loader, device)
    return {
        "model_name": model_name,
        "bits": bits,
        "model_size_mb": size_mb,
        "inference_time_ms": inference_time_ms(model, loader, device),
        "hold_acc": metrics["hold_acc"],
        "rotation_acc": metrics["rotation_acc"],
        "x_acc": metrics["x_acc"],
        "joint_acc": metrics["joint_acc"],
        "model_size_reduction_pct": 0.0,
        "inference_time_reduction_pct": 0.0,
        "accuracy_drop_pct": 0.0,
        "checkpoint": checkpoint,
        "status": status,
        "pruning_status": pruning_status,
    }


def write_outputs(out_csv: Path, rows: list[dict[str, Any]]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    json_path = out_csv.with_suffix(".json")
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = out_csv.with_suffix(".md")
    lines = ["# Model Comparison", "", "|" + "|".join(FIELDS) + "|", "|" + "|".join(["---"] * len(FIELDS)) + "|"]
    for row in rows:
        lines.append("|" + "|".join(str(row.get(field, "")) for field in FIELDS) + "|")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_relative_metrics(rows: list[dict[str, Any]]) -> None:
    baseline = rows[0]
    base_size = float(baseline.get("model_size_mb") or 0)
    base_time = float(baseline.get("inference_time_ms") or 0)
    base_acc = float(baseline.get("joint_acc") or 0)
    for row in rows:
        size = float(row.get("model_size_mb") or 0)
        infer = float(row.get("inference_time_ms") or 0)
        acc = float(row.get("joint_acc") or 0)
        row["model_size_reduction_pct"] = round((base_size - size) / base_size * 100, 3) if base_size else 0.0
        row["inference_time_reduction_pct"] = round((base_time - infer) / base_time * 100, 3) if base_time else 0.0
        row["accuracy_drop_pct"] = round((base_acc - acc) / base_acc * 100, 3) if base_acc else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Headtris imitation model variants.")
    parser.add_argument("--model", default="models/imitation_v1.pt")
    parser.add_argument("--data", default="dataset")
    parser.add_argument("--out", default="reports/model_comparison.csv")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    data = load_dataset(Path(args.data))
    _, val_set = split_dataset(data)
    loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    model_path = Path(args.model)
    out_csv = Path(args.out)
    variants_dir = out_csv.parent / "model_variants"

    model, checkpoint = load_model(model_path, device)
    rows = []
    fp32_size = round(model_path.stat().st_size / (1024 * 1024), 4)
    rows.append(row_for("FP32 baseline", "32", model, loader, device, fp32_size, str(model_path), "ok"))

    if device.type == "cuda":
        fp16 = copy.deepcopy(model).half().to(device)
        fp16_path = variants_dir / "imitation_fp16.pt"
        fp16_size = save_state(fp16_path, fp16, {"config": checkpoint.get("config"), "variant": "fp16"})
        rows.append(row_for("FP16", "16", fp16, loader, device, fp16_size, str(fp16_path), "ok"))
    else:
        rows.append({
            **{field: "" for field in FIELDS},
            "model_name": "FP16",
            "bits": "16",
            "status": "unsupported_cpu",
            "pruning_status": "",
        })

    try:
        int8 = torch.quantization.quantize_dynamic(copy.deepcopy(model).cpu(), {torch.nn.Linear}, dtype=torch.qint8)
        int8_path = variants_dir / "imitation_int8_dynamic.pt"
        int8_size = save_state(int8_path, int8, {"config": checkpoint.get("config"), "variant": "int8_dynamic"})
        rows.append(row_for("INT8 dynamic quantization", "8", int8, loader, torch.device("cpu"), int8_size, str(int8_path), "ok"))
    except Exception as exc:
        rows.append({
            **{field: "" for field in FIELDS},
            "model_name": "INT8 dynamic quantization",
            "bits": "8",
            "status": f"unsupported:{exc}",
            "pruning_status": "",
        })

    rows.append({
        **{field: "" for field in FIELDS},
        "model_name": "Magnitude pruning",
        "bits": "32",
        "status": "not_available",
        "pruning_status": "not_implemented",
    })

    add_relative_metrics(rows)
    write_outputs(out_csv, rows)
    print(f"comparison: {out_csv}")
    print(f"parameters_count: {count_parameters(model)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
