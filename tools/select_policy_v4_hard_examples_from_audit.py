from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_manual_label import _normalized_board, _record_board_after
from tools.render_audit_sample import load_records


DEFAULT_AUDIT = ROOT / "runs_report" / "policy_v4_audit_v1_stricter" / "20260625_013126" / "decisions.jsonl"
DEFAULT_LABELS = ROOT / "runs_report" / "policy_v4_audit_labels" / "v2_top20_manual_labels.json"
DEFAULT_OUT_JSONL = ROOT / "runs_report" / "policy_v4_hard_candidates" / "audit_hard_candidates.jsonl"
DEFAULT_OUT_SUMMARY = ROOT / "runs_report" / "policy_v4_hard_candidates" / "audit_hard_candidates_summary.json"


def _reason_set(record: dict[str, Any]) -> set[str]:
    return {str(reason) for reason in (record.get("reasons") or [])}


def _reason_key(reasons: set[str]) -> str:
    return "+".join(sorted(reasons)) if reasons else "none"


def classify_record(record: dict[str, Any]) -> tuple[bool, str, str]:
    reasons = _reason_set(record)
    holes = "holes_increase" in reasons
    covered = "covered_holes_increase" in reasons
    dig = "dig_access_reduction" in reasons
    reachable_loss = "reachable_holes_loss" in reasons
    high_stack = "high_stack_without_clear" in reasons

    if holes and dig:
        return True, "high", "must_collect: holes_increase + dig_access_reduction"
    if holes and reachable_loss:
        return True, "high", "high_priority: holes_increase + reachable_holes_loss"
    if dig and high_stack:
        return True, "high", "high_priority: dig_access_reduction + high_stack_without_clear"

    if reasons == {"covered_holes_increase"}:
        return False, "excluded", "excluded: only covered_holes_increase"
    if covered and high_stack and not holes and not dig:
        return False, "excluded", "excluded: covered_holes_increase + high_stack_without_clear without holes/dig"

    if dig:
        return True, "medium", "medium_priority: dig_access_reduction"
    if holes:
        return True, "medium", "medium_priority: holes_increase"
    if reachable_loss:
        return True, "medium", "medium_priority: reachable_holes_loss"

    return False, "excluded", "excluded: no hard-example rule matched"


def _load_label_payload(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"labels": [], "summary": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _manual_label_stats(labels: list[dict[str, Any]]) -> dict[str, Any]:
    by_rule: dict[str, Counter[str]] = defaultdict(Counter)
    by_reason_combo: dict[str, Counter[str]] = defaultdict(Counter)
    overall: Counter[str] = Counter()
    for item in labels:
        label = str(item.get("label") or "unknown")
        record_like = {"reasons": item.get("reasons") or []}
        _, _, rule = classify_record(record_like)
        by_rule[rule][label] += 1
        by_reason_combo[_reason_key(_reason_set(record_like))][label] += 1
        overall[label] += 1

    def pack(counter: Counter[str]) -> dict[str, Any]:
        total = sum(counter.values())
        false_positive = counter.get("false_positive", 0)
        true_bad = counter.get("true_bad", 0)
        return {
            "total": total,
            "true_bad": true_bad,
            "false_positive": false_positive,
            "true_bad_rate": true_bad / total if total else None,
            "false_positive_rate": false_positive / total if total else None,
        }

    return {
        "overall": pack(overall),
        "by_selection_reason": {key: pack(value) for key, value in sorted(by_rule.items())},
        "by_reason_combination": {key: pack(value) for key, value in sorted(by_reason_combo.items())},
    }


def _estimate_selected_false_positive_risk(
    candidates: list[dict[str, Any]],
    manual_stats: dict[str, Any],
) -> dict[str, Any]:
    default_rate = (manual_stats.get("overall") or {}).get("false_positive_rate")
    if default_rate is None:
        default_rate = 0.0
    by_rule = manual_stats.get("by_selection_reason") or {}
    risks: list[float] = []
    missing_rules: Counter[str] = Counter()
    for candidate in candidates:
        reason = str(candidate.get("selection_reason") or "")
        rule_rate = (by_rule.get(reason) or {}).get("false_positive_rate")
        if rule_rate is None:
            missing_rules[reason] += 1
            rule_rate = float(default_rate)
        risks.append(float(rule_rate))
    return {
        "estimated_false_positive_risk": sum(risks) / len(risks) if risks else 0.0,
        "manual_label_default_false_positive_rate": default_rate,
        "rules_without_manual_support": dict(missing_rules.most_common()),
    }


def _candidate_payload(record: dict[str, Any], priority: str, selection_reason: str) -> dict[str, Any]:
    return {
        "line_no": record.get("_line_no"),
        "severity": record.get("severity"),
        "reasons": record.get("reasons") or [],
        "board": _normalized_board(record.get("board_before", record.get("board"))),
        "board_after": _record_board_after(record),
        "selected_candidate": record.get("selected_candidate"),
        "hard_priority": priority,
        "selection_reason": selection_reason,
    }


def select_candidates(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for record in records:
        keep, priority, reason = classify_record(record)
        payload = _candidate_payload(record, priority, reason)
        if keep:
            selected.append(payload)
        else:
            rejected.append(payload)
    return selected, rejected


def _distribution(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    counter = Counter(str(item.get(key) or "none") for item in items)
    return dict(counter.most_common())


def _reason_distribution(items: list[dict[str, Any]]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for item in items:
        for reason in item.get("reasons") or []:
            counter[str(reason)] += 1
    return dict(counter.most_common())


def _reason_combo_distribution(items: list[dict[str, Any]]) -> dict[str, int]:
    counter = Counter(_reason_key(_reason_set(item)) for item in items)
    return dict(counter.most_common())


def build_summary(
    *,
    records: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    manual_stats: dict[str, Any],
) -> dict[str, Any]:
    risk = _estimate_selected_false_positive_risk(selected, manual_stats)
    total = len(records)
    return {
        "total_audit_records": total,
        "selected_hard_candidates": len(selected),
        "selected_rate": len(selected) / total if total else 0.0,
        "rejected_records": len(rejected),
        "reason_distribution": _reason_distribution(selected),
        "reason_combination_distribution": _reason_combo_distribution(selected),
        "priority_distribution": _distribution(selected, "hard_priority"),
        "selection_reason_distribution": _distribution(selected, "selection_reason"),
        "rejected_reason_distribution": _distribution(rejected, "selection_reason"),
        "estimated_false_positive_risk_based_on_manual_labels": risk,
        "manual_label_stats": manual_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Select Policy V4 hard-example candidates from audit records.")
    parser.add_argument("--audit", default=str(DEFAULT_AUDIT))
    parser.add_argument("--labels", default=str(DEFAULT_LABELS))
    parser.add_argument("--out-jsonl", default=str(DEFAULT_OUT_JSONL))
    parser.add_argument("--out-summary", default=str(DEFAULT_OUT_SUMMARY))
    args = parser.parse_args()

    audit_path = Path(args.audit)
    labels_path = Path(args.labels)
    out_jsonl = Path(args.out_jsonl)
    out_summary = Path(args.out_summary)
    if not audit_path.is_absolute():
        audit_path = ROOT / audit_path
    if not labels_path.is_absolute():
        labels_path = ROOT / labels_path
    if not out_jsonl.is_absolute():
        out_jsonl = ROOT / out_jsonl
    if not out_summary.is_absolute():
        out_summary = ROOT / out_summary

    records = load_records(audit_path)
    selected, rejected = select_candidates(records)
    labels = _load_label_payload(labels_path).get("labels") or []
    manual_stats = _manual_label_stats(labels)
    summary = build_summary(records=records, selected=selected, rejected=rejected, manual_stats=manual_stats)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for item in selected:
            fh.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "audit": str(audit_path),
                "labels": str(labels_path),
                "out_jsonl": str(out_jsonl),
                "out_summary": str(out_summary),
                **summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
