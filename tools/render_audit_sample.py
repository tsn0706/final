from __future__ import annotations

import argparse
import html
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.policy_v4_decision_audit import summarize_jsonl
from tools.policy_v4_features import BOARD_HEIGHT, BOARD_WIDTH, board_rows
from tools.placement_coordinate_systems import normalize_cells


FIELD_CHECKS = [
    "board",
    "board_before",
    "board_after",
    "teacher_candidate_index",
    "selected_candidate_index",
    "teacher_rank_in_logits",
    "game_id",
    "decision_index",
    "placement_index",
    "move_count",
    "timestamp",
]


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        raise SystemExit(f"Audit jsonl not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            record["_line_no"] = line_no
            records.append(record)
    return records


def parse_board(board: Any) -> list[list[str]] | None:
    rows = board_rows(board)
    if rows is None:
        return None
    return [list(row) for row in rows]


def apply_candidate_and_clear(rows: list[list[str]], record: dict[str, Any]) -> list[list[str]]:
    out = [row[:] for row in rows]
    selected = record.get("selected_candidate") or {}
    piece = str(selected.get("piece") or record.get("piece") or "G")
    for x, y in normalize_cells(selected.get("cells")):
        if 0 <= x < BOARD_WIDTH and 0 <= y < BOARD_HEIGHT:
            out[y][x] = piece

    kept: list[list[str]] = []
    for row in out:
        if all(cell != "." for cell in row):
            continue
        kept.append(row)
    while len(kept) < BOARD_HEIGHT:
        kept.append(["."] * BOARD_WIDTH)
    return kept[:BOARD_HEIGHT]


def board_grid_html(rows: list[list[str]] | None, *, highlight: set[tuple[int, int]] | None = None) -> str:
    if rows is None:
        return '<div class="missing-board">board snapshot not available</div>'
    highlight = highlight or set()
    cells: list[str] = []
    for y in range(BOARD_HEIGHT - 1, -1, -1):
        row = rows[y]
        for x in range(BOARD_WIDTH):
            value = row[x]
            classes = ["cell"]
            if value != ".":
                classes.append("filled")
            if (x, y) in highlight:
                classes.append("selected")
            title = f"x={x} y={y} value={value}"
            cells.append(f'<div class="{" ".join(classes)}" title="{html.escape(title)}"></div>')
    return '<div class="board-grid">' + "".join(cells) + "</div>"


def kv(label: str, value: Any) -> str:
    return f"<dt>{html.escape(label)}</dt><dd>{html.escape(str(value))}</dd>"


def dict_list(items: dict[str, Any]) -> str:
    if not items:
        return "<p class=\"muted\">none</p>"
    return "<ul>" + "".join(f"<li><code>{html.escape(str(key))}</code>: {html.escape(str(value))}</li>" for key, value in items.items()) + "</ul>"


def field_presence(records: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    keys = set().union(*(record.keys() for record in records)) if records else set()
    present = [field for field in FIELD_CHECKS if field in keys]
    missing = [field for field in FIELD_CHECKS if field not in keys]
    return present, missing


def selected_candidate_index(record: dict[str, Any]) -> Any:
    if "selected_candidate_index" in record:
        return record.get("selected_candidate_index")
    selected = record.get("selected_candidate") or {}
    return selected.get("candidate_index")


def render_case(record: dict[str, Any], ordinal: int) -> str:
    selected = record.get("selected_candidate") or {}
    board_before = parse_board(record.get("board_before", record.get("board")))
    if "board_after" in record:
        board_after = parse_board(record.get("board_after"))
        after_note = "stored board_after"
    elif board_before is not None and selected.get("cells"):
        board_after = apply_candidate_and_clear(board_before, record)
        after_note = "reconstructed from board + selected_candidate cells"
    else:
        board_after = None
        after_note = "board snapshot not available"

    selected_cells = set(normalize_cells(selected.get("cells")))
    top5 = record.get("top5_candidates") or []
    top5_rows = []
    for candidate in top5:
        top5_rows.append(
            "<tr>"
            f"<td>{html.escape(str(candidate.get('candidate_index')))}</td>"
            f"<td>{html.escape(str(candidate.get('piece')))}</td>"
            f"<td>{html.escape(str(candidate.get('rotation')))}</td>"
            f"<td>{html.escape(str(candidate.get('x')))}</td>"
            f"<td>{html.escape(str(candidate.get('y')))}</td>"
            f"<td>{html.escape(str(candidate.get('score')))}</td>"
            f"<td>{html.escape(str(candidate.get('holes_delta')))}</td>"
            f"<td>{html.escape(str(candidate.get('covered_holes_delta')))}</td>"
            f"<td>{html.escape(str(candidate.get('lines_cleared')))}</td>"
            "</tr>"
        )

    return f"""
    <section class="case">
      <h2>#{ordinal} severity {html.escape(str(record.get('severity')))}</h2>
      <div class="case-meta">
        <dl>
          {kv('line_no', record.get('_line_no'))}
          {kv('reasons', ', '.join(record.get('reasons') or []))}
          {kv('selected_piece', selected.get('piece') or record.get('selected_piece') or record.get('piece'))}
          {kv('hold_piece', record.get('hold'))}
          {kv('next_queue', record.get('queue'))}
          {kv('selection_mode', record.get('selection_mode'))}
          {kv('candidate_index', selected_candidate_index(record))}
          {kv('candidate_count', (record.get('action') or {}).get('candidate_count'))}
        </dl>
        <dl>
          {kv('holes_before', record.get('holes_before'))}
          {kv('holes_after', record.get('holes_after'))}
          {kv('covered_holes_before', record.get('covered_holes_before'))}
          {kv('covered_holes_after', record.get('covered_holes_after'))}
          {kv('i_dependency_before', record.get('i_dependency_before'))}
          {kv('i_dependency_after', record.get('i_dependency_after'))}
          {kv('reachable_holes_before', record.get('reachable_holes_before'))}
          {kv('reachable_holes_after', record.get('reachable_holes_after'))}
          {kv('dig_access_score_before', record.get('dig_access_score_before'))}
          {kv('dig_access_score_after', record.get('dig_access_score_after'))}
          {kv('dig_access_reduction', record.get('dig_access_reduction'))}
          {kv('max_height_before', record.get('max_height_before'))}
          {kv('max_height_after', record.get('max_height_after'))}
        </dl>
      </div>
      <div class="boards">
        <div>
          <h3>Before Board</h3>
          {board_grid_html(board_before, highlight=selected_cells)}
        </div>
        <div>
          <h3>After Board <span>{html.escape(after_note)}</span></h3>
          {board_grid_html(board_after)}
        </div>
      </div>
      <details>
        <summary>Top 5 candidates</summary>
        <table class="top5">
          <thead><tr><th>idx</th><th>piece</th><th>rot</th><th>x</th><th>y</th><th>score</th><th>holes d</th><th>covered d</th><th>lines</th></tr></thead>
          <tbody>{''.join(top5_rows)}</tbody>
        </table>
      </details>
    </section>
    """


def render_html(records: list[dict[str, Any]], summary: dict[str, Any], top_n: int, input_path: Path) -> str:
    present, missing = field_presence(records)
    top_records = sorted(records, key=lambda record: float(record.get("severity", 0.0) or 0.0), reverse=True)[:top_n]
    cases = "\n".join(render_case(record, index + 1) for index, record in enumerate(top_records))
    records_by_reason = summary.get("records_by_reason") or {}
    records_by_combo = summary.get("records_by_reason_combination") or {}
    records_by_dig = summary.get("records_by_dig_access_reduction") or {}
    buckets = summary.get("severity_buckets") or {}
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Policy V4 Audit Top {top_n}</title>
  <style>
    :root {{ color-scheme: light; font-family: Inter, Segoe UI, Arial, sans-serif; }}
    body {{ margin: 24px; background: #f6f7f9; color: #1d2430; }}
    h1 {{ margin: 0 0 8px; }}
    h2 {{ margin: 0 0 12px; }}
    h3 {{ margin: 0 0 8px; font-size: 14px; }}
    h3 span {{ color: #687386; font-weight: 500; }}
    code {{ background: #eef1f5; padding: 1px 4px; border-radius: 4px; }}
    .summary, .case {{ background: white; border: 1px solid #dfe3ea; border-radius: 8px; padding: 16px; margin: 0 0 16px; }}
    .summary-grid {{ display: grid; grid-template-columns: repeat(3, minmax(220px, 1fr)); gap: 16px; }}
    .case-meta {{ display: grid; grid-template-columns: repeat(2, minmax(260px, 1fr)); gap: 12px; }}
    dl {{ display: grid; grid-template-columns: 170px 1fr; gap: 6px 10px; margin: 0; }}
    dt {{ color: #687386; }}
    dd {{ margin: 0; overflow-wrap: anywhere; }}
    .boards {{ display: grid; grid-template-columns: repeat(2, max-content); gap: 18px; margin-top: 16px; align-items: start; }}
    .board-grid {{ display: grid; grid-template-columns: repeat(10, 13px); grid-template-rows: repeat(40, 13px); gap: 1px; background: #cbd2dc; border: 1px solid #aab4c2; padding: 2px; width: max-content; }}
    .cell {{ width: 13px; height: 13px; background: #fff; box-sizing: border-box; }}
    .cell.filled {{ background: #2d3748; }}
    .cell.selected {{ outline: 2px solid #f59e0b; outline-offset: -2px; background: #fbbf24; }}
    .missing-board {{ width: 180px; min-height: 80px; display: grid; place-items: center; color: #9b1c1c; background: #fff5f5; border: 1px solid #fecaca; border-radius: 6px; padding: 12px; }}
    .muted {{ color: #687386; }}
    .top5 {{ border-collapse: collapse; margin-top: 10px; }}
    .top5 th, .top5 td {{ border: 1px solid #dfe3ea; padding: 4px 6px; font-size: 12px; }}
    details {{ margin-top: 12px; }}
    ul {{ margin: 6px 0 0; padding-left: 18px; }}
  </style>
</head>
<body>
  <h1>Policy V4 Audit Top {top_n}</h1>
  <p class="muted">Input: <code>{html.escape(str(input_path))}</code></p>
  <section class="summary">
    <h2>Summary</h2>
    <div class="summary-grid">
      <div>
        <dl>
          {kv('records', summary.get('records'))}
          {kv('avg_severity', summary.get('avg_severity'))}
          {kv('max_severity', summary.get('max_severity'))}
          {kv('games', summary.get('games'))}
          {kv('total_placements', summary.get('total_placements'))}
          {kv('audit_rate', summary.get('audit_rate'))}
          {kv('avg_dig_access_reduction', summary.get('avg_dig_access_reduction'))}
        </dl>
      </div>
      <div>
        <h3>Severity buckets</h3>
        {dict_list(buckets)}
      </div>
      <div>
        <h3>Field check</h3>
        <p>Present: {html.escape(', '.join(present) or 'none')}</p>
        <p>Missing: {html.escape(', '.join(missing) or 'none')}</p>
      </div>
      <div>
        <h3>Records by reason</h3>
        {dict_list(records_by_reason)}
      </div>
      <div>
        <h3>Records by reason combination</h3>
        {dict_list(records_by_combo)}
      </div>
      <div>
        <h3>Records by dig access reduction</h3>
        {dict_list(records_by_dig)}
      </div>
    </div>
  </section>
  {cases}
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Render severe Policy V4 audit samples into an HTML report.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    records = load_records(input_path)
    summary = summarize_jsonl(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html(records, summary, max(1, int(args.top_n)), input_path), encoding="utf-8")

    present, missing = field_presence(records)
    reconstructable = any(record.get("board") is not None and (record.get("selected_candidate") or {}).get("cells") for record in records)
    print(
        json.dumps(
            {
                "input": str(input_path),
                "output": str(output_path),
                "records": len(records),
                "top_n": max(1, int(args.top_n)),
                "field_present": present,
                "field_missing": missing,
                "can_reconstruct_after_board_from_existing_fields": reconstructable,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
