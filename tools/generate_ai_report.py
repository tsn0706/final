from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_summary() -> str:
    summary = read_json(Path("reports/dataset_summary.json"))
    if summary:
        return (
            f"- Dataset files: {len(summary.get('files', []))}\n"
            f"- Matches: {summary.get('total_matches')}\n"
            f"- Steps: {summary.get('total_steps')}\n"
            f"- Bad data: {sum(item.get('count', 0) for item in (summary.get('bad_data') or {}).values())}"
        )
    files = list(Path("dataset").glob("*.jsonl"))
    return f"- Dataset files: {len(files)}\n- Dataset summary JSON not found. Run `tools/inspect_dataset.py` for details."


def load_run_summaries(runs_dir: Path) -> list[dict]:
    summaries = []
    for path in sorted(runs_dir.glob("*/summary.json")):
        data = read_json(path)
        if data:
            summaries.append(data)
    return summaries


def load_comparison(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def comparison_table(rows: list[dict]) -> str:
    if not rows:
        return "No model comparison file found."
    fields = ["model_name", "bits", "model_size_mb", "inference_time_ms", "joint_acc", "status", "pruning_status"]
    lines = ["|" + "|".join(fields) + "|", "|" + "|".join(["---"] * len(fields)) + "|"]
    for row in rows:
        lines.append("|" + "|".join(str(row.get(field, "")) for field in fields) + "|")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Headtris AI training report.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--comparison", default="reports/model_comparison.csv")
    parser.add_argument("--out", default="reports/ai_training_report.md")
    args = parser.parse_args()

    summaries = load_run_summaries(Path(args.runs_dir))
    comparison = load_comparison(Path(args.comparison))
    best = None
    finals = []
    for summary in summaries:
        if summary.get("best"):
            candidate = summary["best"]
            if best is None or float(candidate.get("val_loss") or 0) < float(best.get("val_loss") or 0):
                best = candidate
        if summary.get("final"):
            finals.append(summary["final"])

    final_joint = [float(row.get("joint_acc") or 0) for row in finals]
    report = [
        "# Headtris AI Training Report",
        "",
        "## Dataset Summary",
        dataset_summary(),
        "",
        "## Training Curve Summary",
        f"- Runs found: {len(summaries)}",
        f"- Average final joint accuracy: {mean(final_joint):.4f}" if final_joint else "- Average final joint accuracy: n/a",
        "- FLOPs: not estimated in v1; no heavyweight FLOPs dependency is required.",
        "",
        "## Best Model Metrics",
        json.dumps(best, ensure_ascii=False, indent=2) if best else "No best model metrics found.",
        "",
        "## Model Compression Comparison",
        comparison_table(comparison),
        "",
        "## Experiment Conclusion",
        "The current pipeline measures imitation quality for Cold Clear action labels. The main success metric is joint accuracy across hold, rotation, and x heads.",
        "",
        "## Next Steps",
        "- Add a live inference adapter after offline metrics are stable.",
        "- Add richer labels such as y or placement cells.",
        "- Add RL only after reward shaping and deterministic environment resets are ready.",
    ]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
