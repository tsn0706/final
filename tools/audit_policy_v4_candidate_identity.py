from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
from tools.infer_policy_v4 import (
    action_from_candidate,
    candidate_feature_rows,
    load_cache_row,
    load_cache_source_contexts,
    select_cache_candidate,
    select_cache_candidate_cc_eval,
)
from tools.placement_coordinate_systems import (
    cold_clear_cells_from_origin,
    cold_clear_origin_from_cells,
    normalize_cells,
)
from tools.train_policy_v4 import DEFAULT_CACHE, MemmapPolicyV4Dataset, deterministic_split_indices


SELECTION_MODES = {"argmax", "rerank", "cc-eval-rerank"}
DEFAULT_MODEL = ROOT / "models" / "policy_v4_reachable_e20.pt"


def cells_hash(cells: Any) -> str:
    normalized = normalize_cells(cells)
    payload = json.dumps(normalized, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def stable_candidate_id(candidate: dict[str, Any]) -> dict[str, Any]:
    cells = normalize_cells(candidate.get("cells"))
    return {
        "piece": candidate.get("piece"),
        "rotation": int(candidate.get("rotation", 0)) % 4,
        "x": int(candidate.get("x", 0)),
        "y": int(candidate.get("y", 0)),
        "cells": [list(cell) for cell in cells],
        "cells_hash": cells_hash(cells),
    }


def mismatch_example(
    kind: str,
    sample_index: int,
    candidate_index: int,
    candidate: dict[str, Any] | None,
    *,
    v4_hash: str | None = None,
    cc_hash: str | None = None,
    returned_hash: str | None = None,
    detail: str = "",
) -> dict[str, Any]:
    identity = stable_candidate_id(candidate or {})
    return {
        "kind": kind,
        "sample_index": int(sample_index),
        "candidate_index": int(candidate_index),
        "v4_candidate_hash": v4_hash,
        "cc_converted_hash": cc_hash,
        "returned_expectedCells_hash": returned_hash,
        "piece": identity.get("piece"),
        "rotation": identity.get("rotation"),
        "x": identity.get("x"),
        "y": identity.get("y"),
        "cells": identity.get("cells"),
        "detail": detail,
    }


def cache_features_match(cache_row: np.ndarray, rebuilt_row: np.ndarray) -> bool:
    return bool(cache_row.shape == rebuilt_row.shape and np.allclose(cache_row, rebuilt_row, rtol=1e-5, atol=1e-6))


def cc_roundtrip_cells(candidate: dict[str, Any]) -> tuple[tuple[tuple[int, int], ...] | None, str | None]:
    piece = candidate.get("piece")
    if not isinstance(piece, str):
        return None, "invalid_piece"
    rotation = int(candidate.get("rotation", 0)) % 4
    origin = cold_clear_origin_from_cells(piece, rotation, candidate.get("cells"))
    if origin is None:
        return None, "cannot_convert_origin"
    return cold_clear_cells_from_origin(piece, rotation, origin[0], origin[1]), None


@torch.no_grad()
def audit(args) -> dict[str, Any]:
    device = torch.device(args.device)
    dataset = MemmapPolicyV4Dataset(args.cache)
    splits = deterministic_split_indices(len(dataset), seed=args.seed)
    indices = splits[args.split] if args.split != "all" else list(range(len(dataset)))
    if args.samples and args.samples > 0:
        indices = indices[: int(args.samples)]

    model, _checkpoint = load_checkpoint_model(args.model, dataset, device)
    contexts = load_cache_source_contexts(dataset, indices)
    evaluator = ColdClearEvaluator(args.cold_clear_lib) if args.selection_mode == "cc-eval-rerank" else None

    samples = 0
    candidates_checked = 0
    v4_to_candidate_mismatch_count = 0
    cc_roundtrip_mismatch_count = 0
    returned_action_mismatch_count = 0
    first_mismatch_examples: list[dict[str, Any]] = []

    iterator = tqdm(indices, desc="Auditing Policy V4 candidate identity", unit="sample", dynamic_ncols=True) if tqdm else indices
    for index in iterator:
        board, meta, placements, placement_mask, target, placement_count = load_cache_row(dataset, int(index))
        state, candidates = contexts[int(index)]
        valid_count = int(placement_count.item())
        rebuilt_features = candidate_feature_rows(state, candidates)
        cache_features = placements[0, :valid_count].detach().cpu().numpy()

        board = board.to(device)
        meta = meta.to(device)
        placements_device = placements.to(device)
        placement_mask_device = placement_mask.to(device)
        logits = model(board.to(device), meta.to(device), placements_device, placement_mask_device)
        valid_scores = logits[0, :valid_count]

        if args.selection_mode == "cc-eval-rerank":
            if evaluator is None:
                raise RuntimeError("cc-eval-rerank requested without Cold Clear evaluator.")
            selected_index, _selection_debug = select_cache_candidate_cc_eval(
                logits,
                valid_count,
                state,
                candidates,
                evaluator,
                top_k=args.top_k,
                cc_alpha=args.cc_alpha,
            )
        else:
            selected_index, _changed = select_cache_candidate(
                logits,
                placements_device,
                valid_count,
                selection_mode=args.selection_mode,
                top_k=args.top_k,
            )

        for candidate_index in range(valid_count):
            candidate = candidates[candidate_index] if candidate_index < len(candidates) else None
            candidate_hash = cells_hash(candidate.get("cells") if candidate else None)
            candidates_checked += 1

            if candidate is None or candidate_index >= len(rebuilt_features) or not cache_features_match(cache_features[candidate_index], rebuilt_features[candidate_index]):
                v4_to_candidate_mismatch_count += 1
                if len(first_mismatch_examples) < args.max_examples:
                    first_mismatch_examples.append(
                        mismatch_example(
                            "v4_to_candidate",
                            int(index),
                            candidate_index,
                            candidate,
                            v4_hash=candidate_hash,
                            detail="cache placement feature row does not match rebuilt candidate feature row",
                        )
                    )

            cc_cells, cc_error = cc_roundtrip_cells(candidate or {})
            cc_hash = cells_hash(cc_cells) if cc_cells is not None else None
            if evaluator is not None and candidate is not None:
                try:
                    evaluator.score_candidate(state, candidate)
                except Exception as exc:
                    cc_error = f"cc_score_placement_exception:{type(exc).__name__}:{exc}"
                    cc_hash = None
            if cc_cells is None or cc_hash != candidate_hash:
                cc_roundtrip_mismatch_count += 1
                if len(first_mismatch_examples) < args.max_examples:
                    first_mismatch_examples.append(
                        mismatch_example(
                            "cc_roundtrip",
                            int(index),
                            candidate_index,
                            candidate,
                            v4_hash=candidate_hash,
                            cc_hash=cc_hash,
                            detail=cc_error or "Cold Clear roundtrip cells hash mismatch",
                        )
                    )

        selected_candidate = candidates[int(selected_index)] if int(selected_index) < len(candidates) else None
        selected_hash = cells_hash(selected_candidate.get("cells") if selected_candidate else None)
        action = action_from_candidate(selected_candidate or {}, float(valid_scores[int(selected_index)].detach().cpu().item()))
        returned_hash = cells_hash(action.get("expectedCells"))
        if returned_hash != selected_hash:
            returned_action_mismatch_count += 1
            if len(first_mismatch_examples) < args.max_examples:
                first_mismatch_examples.append(
                    mismatch_example(
                        "returned_action",
                        int(index),
                        int(selected_index),
                        selected_candidate,
                        v4_hash=selected_hash,
                        returned_hash=returned_hash,
                        detail="selected candidate cells and returned action expectedCells differ",
                    )
                )

        samples += 1
        if tqdm:
            iterator.set_postfix(
                v4=v4_to_candidate_mismatch_count,
                cc=cc_roundtrip_mismatch_count,
                ret=returned_action_mismatch_count,
            )

    return {
        "cache": str(Path(args.cache)),
        "model": str(Path(args.model)),
        "split": args.split,
        "selection_mode": args.selection_mode,
        "top_k": int(args.top_k),
        "samples": samples,
        "candidates_checked": candidates_checked,
        "v4_to_candidate_mismatch_count": v4_to_candidate_mismatch_count,
        "cc_roundtrip_mismatch_count": cc_roundtrip_mismatch_count,
        "returned_action_mismatch_count": returned_action_mismatch_count,
        "first_mismatch_examples": first_mismatch_examples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Policy V4 candidate identity through V4, Cold Clear eval, and returned action.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--split", choices=["val", "test", "all"], default="test")
    parser.add_argument("--selection-mode", choices=sorted(SELECTION_MODES), default="cc-eval-rerank")
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--cc-alpha", type=float, default=0.5)
    parser.add_argument("--cold-clear-lib", default="")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-examples", type=int, default=10)
    args = parser.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"requested device={args.device} but CUDA is not available; falling back to cpu", file=sys.stderr)
        args.device = "cpu"

    result = audit(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
