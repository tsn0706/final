from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_report_schema import POLICY_REPORT_FIELDS, csv_value, normalize_policy_report


DEFAULT_REPORTS_DIR = ROOT / "reports" / "benchmarks"
DEFAULT_OUT = DEFAULT_REPORTS_DIR / "policy_comparison.csv"


def report_paths(reports_dir: Path) -> list[Path]:
    ignored = {"policy_comparison.json"}
    return sorted(path for path in reports_dir.glob("*.json") if path.name not in ignored)


def build_comparison(reports_dir: Path) -> list[dict]:
    rows = []
    for path in report_paths(reports_dir):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"skip invalid json: {path} ({exc})", file=sys.stderr)
            continue
        row = normalize_policy_report(path, data)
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
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    rows = build_comparison(Path(args.reports_dir))
    write_csv(Path(args.out), rows)
    print(f"reports: {len(rows)}")
    print(f"wrote {Path(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
