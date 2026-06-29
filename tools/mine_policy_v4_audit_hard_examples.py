from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.evaluate_policy_v4 import load_model
from tools.infer_policy_v4 import load_cache_row, load_cache_source_contexts, select_cache_candidate
from tools.policy_v4_decision_audit import board_hash, build_audit_record
from tools.render_audit_sample import apply_candidate_and_clear, parse_board
from tools.train_policy_v4 import DEFAULT_CACHE, MemmapPolicyV4Dataset


DEFAULT_MODEL = ROOT / "models" / "policy_v4_reachable_e20.pt"
DEFAULT_OUT = ROOT / "runs_report" / "policy_v4_offline_hard_mining" / "hard_candidates.jsonl"
SELECTION_MODES = {"argmax", "rerank"}


def rows_to_strings(rows: list[list[str]] | None) -> list[str] | None:
    if rows is None:
        return None
    return ["".join(row) for row in rows]


def reconstructed_board_after(record: dict[str, Any]) -> list[str] | None:
    before = parse_board(record.get("board"))
    if before is None:
        return None
    return rows_to_strings(apply_candidate_and_clear(before, record))


def hard_rule(reasons: list[str]) -> tuple[bool, str]:
    reason_set = set(reasons)
    if {"holes_increase", "dig_access_reduction"} <= reason_set:
        return True, "holes_increase + dig_access_reduction"
    if {"holes_increase", "reachable_holes_loss"} <= reason_set:
        return True, "holes_increase + reachable_holes_loss"
    if {"dig_access_reduction", "high_stack_without_clear"} <= reason_set:
        return True, "dig_access_reduction + high_stack_without_clear"
    return False, "no hard rule matched"


def teacher_rank(logits: torch.Tensor, valid_count: int, target_index: int) -> int | None:
    if target_index < 0 or target_index >= valid_count:
        return None
    ordered = torch.argsort(logits[0, :valid_count], descending=True).detach().cpu().tolist()
    try:
        return int(ordered.index(int(target_index)) + 1)
    except ValueError:
        return None


def cache_position(dataset: MemmapPolicyV4Dataset, sample_index: int) -> tuple[int, int]:
    return int(sample_index) // int(dataset.shard_size), int(sample_index) % int(dataset.shard_size)


@torch.no_grad()
def predict_cache_samples(
    *,
    model: Any,
    dataset: MemmapPolicyV4Dataset,
    indices: list[int],
    device: torch.device,
    selection_mode: str,
    top_k: int,
    batch_size: int,
) -> dict[int, dict[str, Any]]:
    if selection_mode != "argmax":
        predictions: dict[int, dict[str, Any]] = {}
        iterator = tqdm(indices, desc="Policy V4 offline prediction", unit="sample", dynamic_ncols=True) if tqdm else indices
        for sample_index in iterator:
            board, meta, placements, placement_mask, target, placement_count = load_cache_row(dataset, int(sample_index))
            board = board.to(device)
            meta = meta.to(device)
            placements = placements.to(device)
            placement_mask = placement_mask.to(device)
            target = target.to(device)
            logits = model(board, meta, placements, placement_mask)
            valid_count = int(placement_count.item())
            selected_index, changed = select_cache_candidate(
                logits,
                placements,
                valid_count,
                selection_mode=selection_mode,
                top_k=top_k,
            )
            predictions[int(sample_index)] = {
                "scores": logits[0, :valid_count].detach().cpu(),
                "selected_index": int(selected_index),
                "target_index": int(target.item()),
                "valid_count": valid_count,
                "argmax_index": int(torch.argmax(logits[0, :valid_count]).item()),
                "changed": bool(changed),
            }
        return predictions

    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=max(1, int(batch_size)), shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    predictions: dict[int, dict[str, Any]] = {}
    progress = tqdm(loader, desc="Policy V4 offline prediction", unit="batch", dynamic_ncols=True) if tqdm else loader
    offset = 0
    for board, meta, placements, placement_mask, target, placement_count in progress:
        batch_indices = indices[offset : offset + int(board.size(0))]
        offset += int(board.size(0))
        board = board.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        placements = placements.to(device, non_blocking=True)
        placement_mask = placement_mask.to(device, non_blocking=True)
        logits = model(board, meta, placements, placement_mask)
        for row, sample_index in enumerate(batch_indices):
            valid_count = int(placement_count[row].item())
            row_scores = logits[row, :valid_count].detach().cpu()
            selected_index = int(torch.argmax(row_scores).item())
            predictions[int(sample_index)] = {
                "scores": row_scores,
                "selected_index": selected_index,
                "target_index": int(target[row].item()),
                "valid_count": valid_count,
                "argmax_index": selected_index,
                "changed": False,
            }
    return predictions


def compact_hard_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_sample_index": record.get("source_sample_index"),
        "cache_shard_id": record.get("cache_shard_id"),
        "cache_row_index": record.get("cache_row_index"),
        "board_hash": record.get("board_hash"),
        "selected_candidate_index": record.get("selected_candidate_index"),
        "target_candidate_index": record.get("target_candidate_index"),
        "teacher_rank_in_logits": record.get("teacher_rank_in_logits"),
        "severity": record.get("severity"),
        "reasons": record.get("reasons") or [],
        "board": record.get("board"),
        "board_after": record.get("board_after"),
        "selected_candidate": record.get("selected_candidate"),
        "hard_priority": "high",
        "selection_reason": record.get("selection_reason"),
        "selection_mode": record.get("selection_mode"),
        "argmax_candidate_index": record.get("argmax_candidate_index"),
        "rerank_changed": record.get("rerank_changed"),
    }


@torch.no_grad()
def mine(args: argparse.Namespace) -> dict[str, Any]:
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu", file=sys.stderr)
        args.device = "cpu"
    device = torch.device(args.device)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    summary_path = Path(args.summary) if args.summary else out_path.with_name("summary.json")
    if not summary_path.is_absolute():
        summary_path = ROOT / summary_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = MemmapPolicyV4Dataset(args.cache)
    max_samples = min(len(dataset), int(args.max_samples) if args.max_samples and args.max_samples > 0 else len(dataset))
    indices = list(range(max_samples))

    model, _checkpoint = load_model(args.model, dataset, device)
    predictions = predict_cache_samples(
        model=model,
        dataset=dataset,
        indices=indices,
        device=device,
        selection_mode=args.selection_mode,
        top_k=args.top_k,
        batch_size=args.batch_size,
    )
    contexts = load_cache_source_contexts(dataset, indices)

    scanned = 0
    selected = 0
    reason_counter: Counter[str] = Counter()
    combo_counter: Counter[str] = Counter()
    selection_counter: Counter[str] = Counter()
    started = time.perf_counter()

    iterator = tqdm(indices, desc="Policy V4 offline audit mining", unit="sample", dynamic_ncols=True) if tqdm else indices
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for sample_index in iterator:
            prediction = predictions[int(sample_index)]
            valid_count = int(prediction["valid_count"])
            selected_index = int(prediction["selected_index"])
            target_index = int(prediction["target_index"])
            state, candidates = contexts[int(sample_index)]
            if selected_index >= len(candidates):
                scanned += 1
                continue
            shard_id, row_index = cache_position(dataset, int(sample_index))
            selection_debug = {
                "argmax_index": int(prediction["argmax_index"]),
                "changed": bool(prediction["changed"]),
            }
            audit_context = {
                "source_sample_index": int(sample_index),
                "cache_shard_id": int(shard_id),
                "cache_row_index": int(row_index),
                "target_candidate_index": target_index,
                "placement_count": valid_count,
                "selected_piece": candidates[selected_index].get("piece"),
            }
            record = build_audit_record(
                state=state,
                candidates=candidates,
                scores=prediction["scores"][: len(candidates)].numpy(),
                selected_index=int(selected_index),
                selection_mode=args.selection_mode,
                action={
                    "source": "policy-v4-offline-audit-mining",
                    "selection_mode": args.selection_mode,
                    "candidate_index": int(selected_index),
                    "candidate_count": len(candidates),
                },
                selection_debug=selection_debug,
                audit_context=audit_context,
                level="v2",
                min_severity=0.0,
            )
            scanned += 1
            if record is None:
                continue
            keep, selection_reason = hard_rule(record.get("reasons") or [])
            if not keep:
                continue
            record["source_sample_index"] = int(sample_index)
            record["cache_shard_id"] = int(shard_id)
            record["cache_row_index"] = int(row_index)
            record["board_hash"] = record.get("board_hash") or board_hash(state.get("board"))
            record["selected_candidate_index"] = int(selected_index)
            record["target_candidate_index"] = target_index
            record["teacher_rank_in_logits"] = teacher_rank(prediction["scores"].unsqueeze(0), valid_count, target_index)
            record["selection_reason"] = selection_reason
            record["board_after"] = reconstructed_board_after(record)
            compact = compact_hard_record(record)
            fh.write(json.dumps(compact, ensure_ascii=False, separators=(",", ":")) + "\n")
            selected += 1
            for reason in compact["reasons"]:
                reason_counter[str(reason)] += 1
            combo_counter["+".join(sorted(compact["reasons"]))] += 1
            selection_counter[selection_reason] += 1

    elapsed = time.perf_counter() - started
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cache": str(Path(args.cache)),
        "model": str(Path(args.model)),
        "selection_mode": args.selection_mode,
        "top_k": int(args.top_k),
        "scanned_samples": scanned,
        "selected_hard_candidates": selected,
        "selected_rate": selected / max(1, scanned),
        "reason_distribution": dict(reason_counter.most_common()),
        "reason_combination_distribution": dict(combo_counter.most_common()),
        "selection_reason_distribution": dict(selection_counter.most_common()),
        "out": str(out_path),
        "summary": str(summary_path),
        "elapsed_seconds": elapsed,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine Policy V4 hard examples by running offline audit rules on cache samples.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--selection-mode", choices=sorted(SELECTION_MODES), default="argmax")
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--summary", default="")
    args = parser.parse_args()
    print(json.dumps(mine(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
