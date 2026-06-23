from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_report_schema import normalize_policy_run


DEFAULT_RUNS_REPORT_DIR = ROOT.parent / "shared" / "runs_report"


def iter_run_dirs(runs_report_dir: Path) -> list[Path]:
    if not runs_report_dir.exists():
        return []
    return sorted(path for path in runs_report_dir.iterdir() if path.is_dir() and (path / "summary.json").exists())


def import_v2_runs(runs_report_dir: Path) -> list[dict]:
    rows = []
    for run_dir in iter_run_dirs(runs_report_dir):
        row = normalize_policy_run(run_dir)
        if row is None:
            continue
        name = str(row.get("policy_name") or run_dir.name).lower()
        version = str(row.get("policy_version") or "").lower()
        if "policy_v2" not in name and "policy_v2" not in version and "policy_v2" not in run_dir.name.lower():
            continue
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Import Policy V2 run reports from shared/runs_report into the unified policy report schema.")
    parser.add_argument("--runs-report-dir", default=str(DEFAULT_RUNS_REPORT_DIR))
    parser.add_argument("--out", default="", help="Optional JSON output path. By default, print to stdout only.")
    args = parser.parse_args()

    rows = import_v2_runs(Path(args.runs_report_dir))
    payload = {
        "runs_report_dir": str(Path(args.runs_report_dir)),
        "v2_runs": len(rows),
        "reports": rows,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"v2_runs={len(rows)}")
        print(f"wrote {out}")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
