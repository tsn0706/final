from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


DEFAULT_CACHE = ROOT / "dataset_cache" / "policy_v4_reachable_full"
DEFAULT_HARD_CACHE = ROOT / "dataset_cache" / "policy_v4_hard_audit_v2_smoke"
DEFAULT_BASE_MODEL = ROOT / "models" / "policy_v4_reachable_e20.pt"
DEFAULT_REPORT_DIR = ROOT / "reports" / "benchmarks" / "policy_v4_hard_finetune_sweep"
RATIOS = [0.05, 0.1, 0.2, 0.3]


def ratio_tag(ratio: float) -> str:
    return f"r{int(round(ratio * 100)):03d}"


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def run_command(command: list[str], cwd: Path) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), check=True)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def metric_row(ratio: float, model_path: Path, train_summary: Path, eval_summary: Path) -> dict[str, Any]:
    train = load_json(train_summary)
    eval_data = load_json(eval_summary)
    train_metrics = train.get("final_metrics") or train.get("metrics") or {}
    return {
        "hard_ratio": ratio,
        "model": rel(model_path),
        "train_summary": rel(train_summary),
        "eval_summary": rel(eval_summary),
        "train_loss": train_metrics.get("train_loss"),
        "val_loss": train_metrics.get("val_loss"),
        "val_top1": train_metrics.get("top1_acc"),
        "val_top5": train_metrics.get("top5_acc"),
        "test_loss": eval_data.get("loss"),
        "test_top1": eval_data.get("top1_acc"),
        "test_top5": eval_data.get("top5_acc"),
        "legal_prediction_rate": eval_data.get("legal_prediction_rate"),
        "samples": train.get("samples"),
        "hard_train": (train.get("dataset") or {}).get("hard_train"),
        "normal_train": (train.get("dataset") or {}).get("normal_train"),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a small Policy V4 hard-cache fine-tune ratio sweep.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--hard-cache", default=str(DEFAULT_HARD_CACHE))
    parser.add_argument("--base-model", default=str(DEFAULT_BASE_MODEL))
    parser.add_argument("--ratios", default=",".join(str(value) for value in RATIOS))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--out-json", default=str(ROOT / "reports" / "benchmarks" / "policy_v4_hard_finetune_sweep.json"))
    parser.add_argument("--out-csv", default=str(ROOT / "reports" / "benchmarks" / "policy_v4_hard_finetune_sweep.csv"))
    args = parser.parse_args()

    ratios = [float(item.strip()) for item in args.ratios.split(",") if item.strip()]
    report_dir = Path(args.report_dir)
    if not report_dir.is_absolute():
        report_dir = ROOT / report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for ratio in ratios:
        tag = ratio_tag(ratio)
        model_path = ROOT / "models" / f"policy_v4_hard_sweep_{tag}.pt"
        train_summary = report_dir / f"train_{tag}.json"
        eval_summary = report_dir / f"eval_{tag}.json"
        run_name = f"policy_v4_hard_sweep_{tag}"

        run_command(
            [
                sys.executable,
                "tools/train_policy_v4.py",
                "--cache",
                args.cache,
                "--hard-cache",
                args.hard_cache,
                "--hard-ratio",
                str(ratio),
                "--resume",
                args.base_model,
                "--epochs",
                str(args.epochs),
                "--max-samples",
                str(args.max_samples),
                "--batch-size",
                str(args.batch_size),
                "--device",
                args.device,
                "--output",
                rel(model_path),
                "--summary",
                rel(train_summary),
                "--run-name",
                run_name,
            ],
            ROOT,
        )
        run_command(
            [
                sys.executable,
                "tools/evaluate_policy_v4.py",
                "--cache",
                args.cache,
                "--model",
                rel(model_path),
                "--split",
                "test",
                "--batch-size",
                str(args.batch_size),
                "--device",
                args.device,
                "--summary",
                rel(eval_summary),
            ],
            ROOT,
        )
        rows.append(metric_row(ratio, model_path, train_summary, eval_summary))

    base_eval_summary = report_dir / "eval_base.json"
    run_command(
        [
            sys.executable,
            "tools/evaluate_policy_v4.py",
            "--cache",
            args.cache,
            "--model",
            args.base_model,
            "--split",
            "test",
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.device,
            "--summary",
            rel(base_eval_summary),
        ],
        ROOT,
    )
    base_eval = load_json(base_eval_summary)
    base_top1 = float(base_eval.get("top1_acc", 0.0) or 0.0)
    base_top5 = float(base_eval.get("top5_acc", 0.0) or 0.0)
    for row in rows:
        row["base_test_top1"] = base_top1
        row["base_test_top5"] = base_top5
        row["delta_test_top1"] = None if row["test_top1"] is None else float(row["test_top1"]) - base_top1
        row["delta_test_top5"] = None if row["test_top5"] is None else float(row["test_top5"]) - base_top5

    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    if not out_json.is_absolute():
        out_json = ROOT / out_json
    if not out_csv.is_absolute():
        out_csv = ROOT / out_csv
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model": args.base_model,
        "cache": args.cache,
        "hard_cache": args.hard_cache,
        "epochs": int(args.epochs),
        "max_samples": int(args.max_samples),
        "batch_size": int(args.batch_size),
        "device": args.device,
        "base_eval_summary": rel(base_eval_summary),
        "base_test_top1": base_top1,
        "base_test_top5": base_top5,
        "elapsed_seconds": time.perf_counter() - started,
        "results": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(out_csv, rows)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
