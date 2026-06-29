from __future__ import annotations

import sys
import os
import time
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.infer_policy_v4 import (
    action_from_candidate,
    candidate_feature_rows,
    checkpoint_max_placements,
    load_model,
    predict_single_state,
    select_cache_candidate_cc_eval,
    state_to_base_tensors,
    tensors_from_feature_rows,
)
from tools.policy_v3_placements import reachable_grounded_placements
from tools.policy_v4_decision_audit import append_decision_event, audit_decision, audit_enabled


DEFAULT_POLICY_V4_MODEL = ROOT / "models" / "policy_v4_reachable_e20.pt"
POLICY_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PolicyV4Adapter:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_POLICY_V4_MODEL,
        device: str | torch.device = POLICY_DEVICE,
        selection_mode: str = "argmax",
        top_k: int = 12,
    ):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.selection_mode = selection_mode
        self.top_k = int(top_k)
        self._model = None
        self._checkpoint: dict[str, Any] | None = None
        self._cc_evaluator = None
        self._cc_evaluator_error: str | None = None
        self._audit_session_id = f"policy_v4_{int(time.time())}_{os.getpid()}"
        self._audit_decision_index = 0

    def status(self) -> dict[str, Any]:
        return {
            "available": self.model_path.exists(),
            "model": str(self.model_path),
            "kind": "policy-v4",
            "device": str(self.device),
            "loaded": self._model is not None,
            "selection_mode": self.selection_mode,
            "top_k": self.top_k,
            "cc_eval_available": self._cc_evaluator is not None,
            "cc_eval_error": self._cc_evaluator_error,
        }

    def load(self) -> None:
        if self._model is not None and self._checkpoint is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"Policy V4 model not found: {self.model_path}")
        self._model, self._checkpoint = load_model(self.model_path, device=self.device)

    def _load_cc_evaluator(self):
        if self._cc_evaluator is not None:
            return self._cc_evaluator
        lib_path = os.getenv("COLD_CLEAR_LIB")
        if not lib_path:
            raise RuntimeError("COLD_CLEAR_LIB is not set")
        try:
            from backend.cold_clear.cold_clear_eval import ColdClearEvaluator

            self._cc_evaluator = ColdClearEvaluator(lib_path)
            self._cc_evaluator_error = None
            return self._cc_evaluator
        except Exception as exc:
            self._cc_evaluator = None
            self._cc_evaluator_error = str(exc)
            raise

    def _fallback_selection_mode(self) -> str:
        return self.selection_mode if self.selection_mode in {"argmax", "rerank"} else "argmax"

    def _next_audit_context(
        self,
        snapshot: dict[str, Any],
        *,
        placement_count: int,
        selected_piece: str | None,
    ) -> dict[str, Any]:
        def first_present(*keys: str) -> Any:
            for key in keys:
                if key in snapshot and snapshot.get(key) is not None:
                    return snapshot.get(key)
            return None

        self._audit_decision_index += 1
        game_id = (
            snapshot.get("game_id")
            or snapshot.get("gameId")
            or snapshot.get("round_id")
            or snapshot.get("roundId")
            or os.getenv("HEADTRIS_POLICY_V4_AUDIT_GAME_ID")
            or self._audit_session_id
        )
        session_game_index = snapshot.get("session_game_index") or snapshot.get("sessionGameIndex") or os.getenv("HEADTRIS_POLICY_V4_AUDIT_GAME_INDEX") or 0
        decision_index = self._audit_decision_index
        source_sample_index = first_present("source_sample_index", "sourceSampleIndex", "cache_global_index", "cacheGlobalIndex")
        cache_shard_id = first_present("cache_shard_id", "cacheShardId", "shard_id", "shardId")
        cache_row_index = first_present("cache_row_index", "cacheRowIndex", "row_id", "rowId")
        return {
            "game_id": game_id,
            "session_game_index": int(session_game_index),
            "decision_index": decision_index,
            "placement_index": decision_index,
            "move_count": decision_index,
            "piece_index": decision_index,
            "placement_count": int(placement_count),
            "selected_piece": selected_piece,
            "source_sample_index": None if source_sample_index is None else int(source_sample_index),
            "cache_shard_id": None if cache_shard_id is None else int(cache_shard_id),
            "cache_row_index": None if cache_row_index is None else int(cache_row_index),
            "source_replay_row": snapshot.get("source_replay_row") or snapshot.get("sourceReplayRow") or snapshot.get("replay_row_id") or snapshot.get("replayRowId"),
        }

    def _decide_default(
        self,
        snapshot: dict[str, Any],
        *,
        selection_mode: str,
        top_k: int,
        debug: bool,
    ) -> dict[str, Any]:
        action = predict_single_state(
            snapshot,
            model=self._model,
            checkpoint=self._checkpoint,
            model_path=self.model_path,
            device=self.device,
            selection_mode=selection_mode,
            top_k=top_k,
            debug=debug,
        )
        if audit_enabled():
            self._audit_action(snapshot, action, selection_mode=selection_mode)
        return action

    @torch.no_grad()
    def _audit_action(self, snapshot: dict[str, Any], action: dict[str, Any], *, selection_mode: str) -> None:
        try:
            board_tensor, meta_tensor, normalized = state_to_base_tensors(snapshot, self.device)
            candidates = reachable_grounded_placements(normalized, hold=None, include_path=True)
            if not candidates:
                return
            max_placements = checkpoint_max_placements(self._checkpoint or {})
            feature_rows = candidate_feature_rows(normalized, candidates)
            placement_tensor, mask_tensor = tensors_from_feature_rows(feature_rows, max_placements, self.device)
            logits = self._model(board_tensor, meta_tensor, placement_tensor, mask_tensor)
            scores = logits[0, : len(candidates)].detach().cpu().numpy()
            selected_index = int(action.get("candidate_index"))
            if selected_index < 0 or selected_index >= len(candidates):
                return
            audit_context = self._next_audit_context(
                snapshot,
                placement_count=len(candidates),
                selected_piece=candidates[selected_index].get("piece"),
            )
            record = audit_decision(
                state=normalized,
                candidates=candidates,
                scores=scores,
                selected_index=selected_index,
                selection_mode=selection_mode,
                action=action,
                selection_debug=action.get("selection_debug") if isinstance(action.get("selection_debug"), dict) else None,
                audit_context=audit_context,
            )
            append_decision_event(
                audit_recorded=record is not None,
                selection_mode=selection_mode,
                audit_context=audit_context,
                action=action,
            )
        except Exception as exc:
            if debug := os.getenv("HEADTRIS_POLICY_V4_AUDIT_DEBUG"):
                print(f"[policy-v4-audit] skipped: {exc}", file=sys.stderr)

    @torch.no_grad()
    def _decide_cc_eval(
        self,
        snapshot: dict[str, Any],
        *,
        top_k: int,
        cc_alpha: float,
        debug: bool,
    ) -> dict[str, Any]:
        evaluator = self._load_cc_evaluator()
        board_tensor, meta_tensor, normalized = state_to_base_tensors(snapshot, self.device)
        candidates = reachable_grounded_placements(normalized, hold=None, include_path=True)
        if not candidates:
            raise ValueError("Policy V4 found no reachable candidates.")

        max_placements = checkpoint_max_placements(self._checkpoint or {})
        feature_rows = candidate_feature_rows(normalized, candidates)
        placement_tensor, mask_tensor = tensors_from_feature_rows(feature_rows, max_placements, self.device)

        started = time.perf_counter()
        logits = self._model(board_tensor, meta_tensor, placement_tensor, mask_tensor)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - started) * 1000

        selected_index, selection_debug = select_cache_candidate_cc_eval(
            logits,
            len(candidates),
            normalized,
            candidates,
            evaluator,
            top_k=top_k,
            cc_alpha=cc_alpha,
        )
        if selected_index >= len(candidates):
            raise ValueError(f"Policy V4 selected padded candidate index: {selected_index}")

        score = float(logits[0, selected_index].detach().cpu().item())
        action = action_from_candidate(candidates[selected_index], score)
        action.update(
            {
                "candidate_index": selected_index,
                "candidate_count": len(candidates),
                "reachable_candidate_count": len(candidates),
                "grounded_candidate_count": None,
                "inference_ms": inference_ms,
                "selection_mode": "cc-eval-rerank",
                "argmax_candidate_index": selection_debug.get("argmax_index"),
                "rerank_changed": selection_debug.get("changed", False),
                "cc_alpha": float(cc_alpha),
                "top_k": int(top_k),
            }
        )
        if debug:
            action["selection_debug"] = selection_debug
        if audit_enabled():
            scores = logits[0, : len(candidates)].detach().cpu().numpy()
            audit_context = self._next_audit_context(
                snapshot,
                placement_count=len(candidates),
                selected_piece=candidates[selected_index].get("piece"),
            )
            record = audit_decision(
                state=normalized,
                candidates=candidates,
                scores=scores,
                selected_index=selected_index,
                selection_mode="cc-eval-rerank",
                action=action,
                selection_debug=selection_debug,
                audit_context=audit_context,
            )
            append_decision_event(
                audit_recorded=record is not None,
                selection_mode="cc-eval-rerank",
                audit_context=audit_context,
                action=action,
            )
        return action

    def decide(
        self,
        snapshot: dict[str, Any],
        selection_mode: str | None = None,
        top_k: int | None = None,
        debug: bool = False,
    ) -> dict[str, Any]:
        try:
            self.load()
            mode = selection_mode or os.getenv("HEADTRIS_POLICY_V4_SELECTION_MODE") or self.selection_mode
            k = int(top_k or os.getenv("HEADTRIS_POLICY_V4_TOP_K") or self.top_k)
            if mode == "cc-eval-rerank":
                try:
                    alpha = float(os.getenv("HEADTRIS_POLICY_V4_CC_ALPHA") or 0.5)
                    action = self._decide_cc_eval(snapshot, top_k=k, cc_alpha=alpha, debug=debug)
                except Exception as cc_exc:
                    fallback_mode = self._fallback_selection_mode()
                    action = self._decide_default(snapshot, selection_mode=fallback_mode, top_k=k, debug=debug)
                    action["selection_mode_requested"] = "cc-eval-rerank"
                    action["selection_mode_fallback"] = fallback_mode
                    action["cc_eval_error"] = str(cc_exc)
            else:
                action = self._decide_default(snapshot, selection_mode=mode, top_k=k, debug=debug)
        except Exception as exc:
            return {"ok": False, "error": str(exc), "source": "policy-v4"}
        return {"ok": True, **action}


_DEFAULT_ADAPTER = PolicyV4Adapter()


def status() -> dict[str, Any]:
    return _DEFAULT_ADAPTER.status()


def decide(
    snapshot: dict[str, Any],
    selection_mode: str | None = None,
    top_k: int | None = None,
    debug: bool = False,
) -> dict[str, Any]:
    return _DEFAULT_ADAPTER.decide(snapshot, selection_mode=selection_mode, top_k=top_k, debug=debug)
