from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_v4_features import board_rows
from tools.render_audit_sample import apply_candidate_and_clear, load_records, parse_board


DEFAULT_INPUT = ROOT / "runs_report" / "policy_v4_audit_v1_stricter" / "20260625_013126" / "decisions.jsonl"
DEFAULT_OUTPUT = ROOT / "runs_report" / "policy_v4_audit_labels" / "v2_top20_manual_labels.json"
DEFAULT_TRUE_BAD_RANKS = {1, 5, 6, 12, 16, 17}


def _parse_rank_set(raw: str) -> set[int]:
    ranks: set[int] = set()
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        ranks.add(int(chunk))
    return ranks


def _rows_to_strings(rows: list[list[str]] | None) -> list[str] | None:
    if rows is None:
        return None
    return ["".join(row) for row in rows]


def _normalized_board(board: Any) -> Any:
    rows = board_rows(board)
    return rows if rows is not None else board


def _record_board_after(record: dict[str, Any]) -> list[str] | None:
    stored = parse_board(record.get("board_after"))
    if stored is not None:
        return _rows_to_strings(stored)
    before = parse_board(record.get("board_before", record.get("board")))
    selected = record.get("selected_candidate") or {}
    if before is None or not selected.get("cells"):
        return None
    return _rows_to_strings(apply_candidate_and_clear(before, record))


def _reason_distribution(labels: list[dict[str, Any]], label: str) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for item in labels:
        if item.get("label") != label:
            continue
        for reason in item.get("reasons") or []:
            counter[str(reason)] += 1
    return dict(counter.most_common())


def build_labels(records: list[dict[str, Any]], *, top_n: int, true_bad_ranks: set[int]) -> dict[str, Any]:
    top_records = sorted(records, key=lambda record: float(record.get("severity", 0.0) or 0.0), reverse=True)[:top_n]
    labels: list[dict[str, Any]] = []
    for rank, record in enumerate(top_records, 1):
        label = "true_bad" if rank in true_bad_ranks else "false_positive"
        labels.append(
            {
                "line_no": record.get("_line_no"),
                "rank": rank,
                "label": label,
                "severity": record.get("severity"),
                "reasons": record.get("reasons") or [],
                "selected_candidate": record.get("selected_candidate"),
                "board": _normalized_board(record.get("board_before", record.get("board"))),
                "board_after": _record_board_after(record),
            }
        )

    true_bad_count = sum(1 for item in labels if item["label"] == "true_bad")
    false_positive_count = sum(1 for item in labels if item["label"] == "false_positive")
    denominator = max(1, len(labels))
    return {
        "input_top_n": top_n,
        "true_bad_ranks": sorted(true_bad_ranks),
        "labels": labels,
        "summary": {
            "records": len(labels),
            "true_bad_count": true_bad_count,
            "false_positive_count": false_positive_count,
            "true_bad_rate": true_bad_count / denominator,
            "false_positive_rate": false_positive_count / denominator,
            "true_bad_reason_distribution": _reason_distribution(labels, "true_bad"),
            "false_positive_reason_distribution": _reason_distribution(labels, "false_positive"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create manual labels for top Policy V4 audit samples.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--true-bad-ranks", default=",".join(str(rank) for rank in sorted(DEFAULT_TRUE_BAD_RANKS)))
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    payload = build_labels(
        load_records(input_path),
        top_n=max(1, int(args.top_n)),
        true_bad_ranks=_parse_rank_set(args.true_bad_ranks),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"input": str(input_path), "output": str(output_path), **payload["summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
