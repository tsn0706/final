from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.cold_clear.cold_clear_eval import ColdClearEvaluator
from tools.evaluate_policy_v4 import load_model as load_checkpoint_model
from tools.infer_policy_v4 import load_cache_row, load_cache_source_contexts, metrics_from_feature_row
from tools.train_policy_v4 import DEFAULT_CACHE, DEFAULT_REPORTS_DIR, MemmapPolicyV4Dataset, deterministic_split_indices, topk_correct


DEFAULT_MODEL = ROOT / "models" / "policy_v4_reachable_e20.pt"
DEFAULT_OUT_JSON = DEFAULT_REPORTS_DIR / "policy_v4_cc_eval_sweep.json"
DEFAULT_OUT_CSV = DEFAULT_REPORTS_DIR / "policy_v4_cc_eval_sweep.csv"
ALPHAS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
TOP_KS = [4, 8, 12, 24, 48]
SCORE_SOURCES = ["total_value", "reward", "attack", "mixed"]


@dataclass(frozen=True)
class Combo:
    alpha: float
    top_k: int
    score_source: str

    @property
    def key(self) -> tuple[float, int, str]:
        return self.alpha, self.top_k, self.score_source


def normalize_values(values: list[float]) -> list[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float32)
    spread = float(arr.max() - arr.min())
    if spread <= 1e-6:
        return [0.0 for _ in values]
    return ((arr - float(arr.mean())) / spread).astype(np.float32).tolist()


def cc_score_value(result: dict[str, Any], score_source: str) -> float:
    if not result.get("ok"):
        return 0.0
    if score_source == "mixed":
        return float(result.get("total_value", 0.0)) + float(result.get("reward", 0.0)) + 100.0 * float(result.get("attack", 0.0))
    return float(result.get(score_source, 0.0))


def init_accumulator(combo: Combo) -> dict[str, Any]:
    return {
        "samples": 0,
        "alpha": combo.alpha,
        "top_k": combo.top_k,
        "score_source": combo.score_source,
        "legal_prediction_count": 0,
        "cc_eval_call_count": 0,
        "cc_eval_call_success_count": 0,
        "cc_eval_invalid_count": 0,
        "rerank_changed_count": 0,
        "argmax_correct_count": 0,
        "cc_eval_correct_count": 0,
        "lines_cleared_argmax_total": 0.0,
        "lines_cleared_cc_eval_total": 0.0,
        "holes_argmax_total": 0.0,
        "holes_cc_eval_total": 0.0,
        "inference_ms_total": 0.0,
    }


def finalize_accumulator(acc: dict[str, Any]) -> dict[str, Any]:
    samples = max(1, int(acc["samples"]))
    calls = max(1, int(acc["cc_eval_call_count"]))
    return {
        "samples": int(acc["samples"]),
        "alpha": float(acc["alpha"]),
        "top_k": int(acc["top_k"]),
        "score_source": str(acc["score_source"]),
        "legal_prediction_rate": acc["legal_prediction_count"] / samples,
        "cc_eval_call_success_rate": acc["cc_eval_call_success_count"] / calls,
        "cc_eval_invalid_count": int(acc["cc_eval_invalid_count"]),
        "rerank_changed_rate": acc["rerank_changed_count"] / samples,
        "argmax_top1_acc": acc["argmax_correct_count"] / samples,
        "cc_eval_top1_acc": acc["cc_eval_correct_count"] / samples,
        "avg_lines_cleared_argmax": acc["lines_cleared_argmax_total"] / samples,
        "avg_lines_cleared_cc_eval": acc["lines_cleared_cc_eval_total"] / samples,
        "avg_holes_argmax": acc["holes_argmax_total"] / samples,
        "avg_holes_cc_eval": acc["holes_cc_eval_total"] / samples,
        "avg_inference_ms": acc["inference_ms_total"] / samples,
    }


def select_with_cc_scores(
    scores: np.ndarray,
    argmax_index: int,
    top_indices: list[int],
    cc_results_by_index: dict[int, dict[str, Any]],
    combo: Combo,
) -> tuple[int, int, int]:
    candidate_indices = top_indices[: max(1, combo.top_k)]
    logits_top = [float(scores[index]) for index in candidate_indices]
    cc_values = [cc_score_value(cc_results_by_index.get(index, {}), combo.score_source) for index in candidate_indices]
    normalized_logits = normalize_values(logits_top)
    normalized_cc = normalize_values(cc_values)

    best_index = argmax_index
    best_final = -float("inf")
    success_count = 0
    invalid_count = 0
    for pos, index in enumerate(candidate_indices):
        result = cc_results_by_index.get(index, {})
        if result.get("ok"):
            success_count += 1
        else:
            invalid_count += 1
        final_score = float(normalized_logits[pos]) + float(combo.alpha) * float(normalized_cc[pos])
        if result.get("ok") and final_score > best_final:
            best_final = final_score
            best_index = int(index)

    if best_final == -float("inf"):
        best_index = argmax_index
    return best_index, success_count, invalid_count


@torch.no_grad()
def run_sweep(args) -> list[dict[str, Any]]:
    device = torch.device(args.device)
    dataset = MemmapPolicyV4Dataset(args.cache)
    splits = deterministic_split_indices(len(dataset), seed=args.seed)
    indices = splits[args.split] if args.split != "all" else list(range(len(dataset)))
    if args.samples and args.samples > 0:
        indices = indices[: int(args.samples)]

    combos = [Combo(alpha, top_k, score_source) for score_source in SCORE_SOURCES for top_k in TOP_KS for alpha in ALPHAS]
    accumulators = {combo.key: init_accumulator(combo) for combo in combos}
    max_top_k = max(TOP_KS)

    model, checkpoint = load_checkpoint_model(args.model, dataset, device)
    evaluator = ColdClearEvaluator(args.cold_clear_lib)
    contexts = load_cache_source_contexts(dataset, indices)

    iterator = tqdm(indices, desc="Policy V4 CC eval sweep", unit="sample", dynamic_ncols=True) if tqdm else indices
    for row_number, index in enumerate(iterator, 1):
        board, meta, placements, placement_mask, target, placement_count = load_cache_row(dataset, int(index))
        board = board.to(device)
        meta = meta.to(device)
        placements = placements.to(device)
        placement_mask = placement_mask.to(device)
        target = target.to(device)

        started = time.perf_counter()
        logits = model(board, meta, placements, placement_mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - started) * 1000

        valid_count = int(placement_count.item())
        scores = logits[0, :valid_count].detach().cpu().numpy()
        argmax_index = int(np.argmax(scores))
        target_index = int(target.item())
        top_indices = [int(index) for index in np.argsort(scores)[::-1][: max(1, min(max_top_k, valid_count))]]

        state, candidates = contexts[int(index)]
        cc_results_by_index: dict[int, dict[str, Any]] = {}
        for candidate_index in top_indices:
            if candidate_index >= len(candidates):
                cc_results_by_index[candidate_index] = {"ok": False, "returned": False, "error": "candidate_index_missing"}
            else:
                cc_results_by_index[candidate_index] = evaluator.score_candidate(state, candidates[candidate_index])

        argmax_metrics = metrics_from_feature_row(placements[0, argmax_index].detach().cpu().numpy())
        argmax_correct = topk_correct(logits, target, 1)

        for combo in combos:
            selected_index, success_count, invalid_count = select_with_cc_scores(scores, argmax_index, top_indices, cc_results_by_index, combo)
            selected_metrics = metrics_from_feature_row(placements[0, selected_index].detach().cpu().numpy())
            acc = accumulators[combo.key]
            acc["samples"] += 1
            acc["legal_prediction_count"] += int(bool(placement_mask[0, selected_index].item()))
            acc["cc_eval_call_count"] += min(combo.top_k, len(top_indices))
            acc["cc_eval_call_success_count"] += success_count
            acc["cc_eval_invalid_count"] += invalid_count
            acc["rerank_changed_count"] += int(selected_index != argmax_index)
            acc["argmax_correct_count"] += argmax_correct
            acc["cc_eval_correct_count"] += int(selected_index == target_index)
            acc["lines_cleared_argmax_total"] += argmax_metrics["lines_cleared"]
            acc["lines_cleared_cc_eval_total"] += selected_metrics["lines_cleared"]
            acc["holes_argmax_total"] += argmax_metrics["holes"]
            acc["holes_cc_eval_total"] += selected_metrics["holes"]
            acc["inference_ms_total"] += inference_ms

        if tqdm:
            first = finalize_accumulator(accumulators[combos[0].key])
            iterator.set_postfix(samples=row_number, top1=f"{first['cc_eval_top1_acc']:.4f}")
        elif row_number % 100 == 0:
            print(f"samples={row_number}", flush=True)

    results = [finalize_accumulator(accumulators[combo.key]) for combo in combos]
    results.sort(key=lambda row: (row["score_source"], row["top_k"], row["alpha"]))
    return results


def write_reports(results: list[dict[str, Any]], out_json: Path, out_csv: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mixed_score_definition": "total_value + reward + 100 * attack",
        "results": results,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = [
        "samples",
        "alpha",
        "top_k",
        "score_source",
        "legal_prediction_rate",
        "cc_eval_call_success_rate",
        "cc_eval_invalid_count",
        "rerank_changed_rate",
        "argmax_top1_acc",
        "cc_eval_top1_acc",
        "avg_lines_cleared_argmax",
        "avg_lines_cleared_cc_eval",
        "avg_holes_argmax",
        "avg_holes_cc_eval",
        "avg_inference_ms",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key) for key in fieldnames})


def print_summary(results: list[dict[str, Any]]) -> None:
    best_top1 = max(results, key=lambda row: (row["cc_eval_top1_acc"], -row["avg_holes_cc_eval"], row["avg_lines_cleared_cc_eval"]))
    least_holes = min(results, key=lambda row: (row["avg_holes_cc_eval"], -row["cc_eval_top1_acc"], -row["avg_lines_cleared_cc_eval"]))
    most_lines = max(results, key=lambda row: (row["avg_lines_cleared_cc_eval"], row["cc_eval_top1_acc"], -row["avg_holes_cc_eval"]))
    fastest = min(results, key=lambda row: row["avg_inference_ms"])
    slowest = max(results, key=lambda row: row["avg_inference_ms"])
    print(
        json.dumps(
            {
                "best_top1": best_top1,
                "least_holes": least_holes,
                "most_lines": most_lines,
                "fastest": fastest,
                "slowest": slowest,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep Policy V4 cc-eval-rerank parameters offline.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--split", choices=["val", "test", "all"], default="test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cold-clear-lib", default="")
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-csv", default=str(DEFAULT_OUT_CSV))
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu", file=sys.stderr)
        args.device = "cpu"

    results = run_sweep(args)
    write_reports(results, Path(args.out_json), Path(args.out_csv))
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
