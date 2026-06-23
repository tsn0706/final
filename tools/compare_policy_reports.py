from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_report_schema import POLICY_REPORT_FIELDS, csv_value, normalize_policy_report, normalize_policy_run


DEFAULT_REPORTS_DIR = ROOT / "reports" / "benchmarks"
DEFAULT_OUT = DEFAULT_REPORTS_DIR / "policy_comparison.csv"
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


def report_paths(reports_dir: Path) -> list[Path]:
    ignored = {"policy_comparison.json", "policy_comparison_summary.json"}
    return sorted(path for path in reports_dir.glob("*.json") if path.name not in ignored)


def run_paths(runs_report_dir: Path) -> list[Path]:
    if not runs_report_dir.exists():
        return []
    return sorted(path for path in runs_report_dir.iterdir() if path.is_dir() and (path / "summary.json").exists())


def parse_keywords(value: str) -> list[str]:
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def filter_text(row: dict) -> str:
    parts = []
    for field in FILTER_FIELDS:
        value = row.get(field)
        if value is not None:
            parts.append(str(value))
    return " ".join(parts).lower()


def profile_keywords(profile: str) -> tuple[list[str], list[str]]:
    if profile not in PROFILES:
        raise SystemExit(f"Unknown profile: {profile}. Choose one of: {', '.join(PROFILES)}")
    preset = PROFILES[profile]
    return list(preset["include"]), list(preset["exclude"])


def classify_report_path(path: Path) -> str:
    name = path.name.lower()
    if name.startswith("benchmark_policy_") and name.endswith(".json"):
        return "benchmark"
    if name.endswith("_train_summary.json"):
        return "train"
    if name.endswith("_eval_summary.json"):
        return "eval"
    if "candidate_counts" in name:
        return "analysis"
    return "analysis"


def matches_report_type(row: dict, report_type: str) -> bool:
    return report_type == "all" or row.get("report_type") == report_type


def apply_filters(rows: list[dict], include: list[str], exclude: list[str]) -> list[dict]:
    filtered = []
    for row in rows:
        text = filter_text(row)
        if include and not any(keyword in text for keyword in include):
            continue
        if exclude and any(keyword in text for keyword in exclude):
            continue
        filtered.append(row)
    return filtered


def parse_datetime(value) -> datetime:
    if not value:
        return datetime.min
    text = str(value)
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text)
    except ValueError:
        return datetime.min


def dedupe_latest(rows: list[dict]) -> list[dict]:
    best: dict[tuple[str, str, str, str, str], dict] = {}
    order: list[tuple[str, str, str, str, str]] = []
    for row in rows:
        key = (
            str(row.get("policy_name") or ""),
            str(row.get("checkpoint") or ""),
            str(row.get("dataset") or ""),
            str(row.get("split") or ""),
            str(row.get("report_type") or ""),
        )
        if key not in best:
            best[key] = row
            order.append(key)
            continue
        if parse_datetime(row.get("date")) >= parse_datetime(best[key].get("date")):
            best[key] = row
    return [best[key] for key in order]


def build_comparison(reports_dir: Path, runs_report_dir: Path | None = None) -> list[dict]:
    rows = []
    for path in report_paths(reports_dir):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"skip invalid json: {path} ({exc})", file=sys.stderr)
            continue
        row = normalize_policy_report(path, data)
        row["report_type"] = classify_report_path(path)
        row["run_name"] = data.get("run_name") or data.get("run_id") or path.stem
        row["policy_display_name"] = data.get("policy_display_name")
        rows.append(row)
    if runs_report_dir is not None:
        for run_dir in run_paths(runs_report_dir):
            row = normalize_policy_run(run_dir)
            if row is not None:
                row["report_type"] = "run"
                row["run_name"] = run_dir.name
                rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=POLICY_REPORT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field)) for field in POLICY_REPORT_FIELDS})


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize Headtris policy benchmark JSON reports into one CSV.")
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument("--runs-report-dir", default=str(DEFAULT_RUNS_REPORT_DIR))
    parser.add_argument("--no-runs-report", action="store_true", help="Only read benchmark JSON reports.")
    parser.add_argument("--include", default="", help="Comma-separated keywords. Keep rows whose policy/experiment/checkpoint/dataset names contain any keyword.")
    parser.add_argument("--exclude", default="", help="Comma-separated keywords. Drop rows whose policy/experiment/checkpoint/dataset names contain any keyword.")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="all")
    parser.add_argument("--report-type", choices=REPORT_TYPES, default="all")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    runs_report_dir = None if args.no_runs_report else Path(args.runs_report_dir)
    rows = build_comparison(Path(args.reports_dir), runs_report_dir=runs_report_dir)
    profile_include, profile_exclude = profile_keywords(args.profile)
    include = profile_include + parse_keywords(args.include)
    exclude = profile_exclude + parse_keywords(args.exclude)
    rows = apply_filters(rows, include, exclude)
    rows = [row for row in rows if matches_report_type(row, args.report_type)]
    rows = dedupe_latest(rows)
    write_csv(Path(args.out), rows)
    print(f"reports: {len(rows)}")
    print(f"profile: {args.profile}")
    print(f"report_type: {args.report_type}")
    if include:
        print(f"include: {', '.join(include)}")
    if exclude:
        print(f"exclude: {', '.join(exclude)}")
    if runs_report_dir is not None:
        print(f"runs_report: {runs_report_dir}")
    print(f"wrote {Path(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
