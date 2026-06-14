# Headtris Policy V3 Master Plan

## Current Repository State

Status: Policy V2 / V2.1 tooling exists. Policy V3 is not implemented yet.

Current local data/model directories in the AI worktree are junctions to shared data:

- `dataset/` -> `../shared/dataset`
- `dataset_cache/` -> `../shared/dataset_cache`
- `models/` -> `../shared/models`
- `replays/` -> `../shared/replays`

Do not write generated V3 cache/model outputs into source-controlled paths. Use the shared junctions for local artifacts.

Existing V2 files:

- `tools/policy_v2_features.py`
- `tools/build_policy_cache.py`
- `tools/model_policy_v2.py`
- `tools/train_policy_v2.py`
- `tools/evaluate_policy_v2.py`
- `tools/infer_policy_v2.py`
- `tools/benchmark_policy.py`
- `backend/policy_v2_adapter.py`
- `frontend/js/bot.js` for remote policy action handling and placement diagnostics

Existing V2.1 full cache metadata:

- `feature_version`: `policy_v2_1`
- samples: `882473`
- source rows skipped: `461`
- board shape: `[10, 40, 10]`
- meta shape: `[58]`
- label heads: `hold`, `rotation`, `x`, `value`

## V2 Limitation

Policy V2 predicts a factorized action:

- `hold`
- `rotation`
- `x`

This can produce actions that do not correspond to a grounded legal placement. `tools/benchmark_policy.py` already contains the action-space analysis helpers and reports illegal action metrics for V2.

Policy V3 replaces coordinate prediction with legal placement scoring:

- enumerate all legal grounded placements
- score each candidate placement
- choose the highest-scoring legal placement

Expected live illegal action rate from the model output should be 0%, assuming the backend and frontend use compatible placement geometry.

## V3 Phase 1 Scope

Phase 1 should be offline-only:

- Build V3 feature and cache tooling.
- Train/evaluate a placement-scoring model.
- Do not connect V3 to live gameplay yet.
- Do not change frontend behavior except later policy interface work explicitly requested.

## Input Schema

Use the current V2/V2.1 state encoding as the baseline unless a separate feature migration is intentionally scheduled.

### Board Tensor

Current code uses:

```text
shape = [10, 40, 10]
dtype = uint8 in cache, float32 in model tensors
```

Channels from `tools/policy_v2_features.py`:

0. occupied
1. garbage
2. I cells
3. O cells
4. T cells
5. S cells
6. Z cells
7. J cells
8. L cells
9. danger/spawn zone, depending on feature version

The older proposed `[8, 40, 10]` board tensor is stale unless V3 intentionally creates a new feature version and migration path.

### Meta Features

Current code uses:

```text
shape = [58]
dtype = float32
```

Fields from `tools/policy_v2_features.py`:

- current piece one-hot: 7
- hold piece one-hot including null: 8
- next 5 queue pieces: 35
- pending garbage normalized: 1
- combo normalized: 1
- b2b: 1
- can_hold: 1
- aggregate height normalized: 1
- max height normalized: 1
- holes normalized: 1
- bumpiness normalized: 1

The older proposed `[57]` meta vector is stale. It omitted fields that now exist in V2/V2.1.

## Placement Candidates

Candidate placement identity should include at minimum:

```text
hold
piece
rotation
x
y
cells
```

Target generation should match the teacher label using `action.expectedCells`:

1. Read `step["self_state"]` and `step["action"]`.
2. Determine the candidate piece:
   - no hold: current piece
   - hold with held piece: held piece
   - hold without held piece: first queue piece
3. Enumerate grounded legal placements for hold and no-hold candidates.
4. Convert each candidate to cells.
5. Normalize candidate cells and `action.expectedCells`.
6. Target is the matching candidate index.
7. If no match, increment `teacher_label_missing` and skip the sample.

Existing references to reuse carefully:

- Python: `tools/benchmark_policy.py` has `SHAPES`, `blocks`, `grounded_legal_placements`, and legality checks.
- Frontend: `frontend/js/bot.js` has `enumerateGroundedPlacements()` and `actionFromExpectedCells()`.

V3 should move shared Python placement geometry into a reusable tool module rather than importing from `benchmark_policy.py`.

## Placement Features

Initial V3 can start with compact deterministic features and extend later. Recommended Phase 1 placement feature vector:

- hold flag
- rotation one-hot or scalar
- x normalized
- y normalized
- landing piece one-hot
- lines cleared one-hot: none, single, double, triple, quad
- holes before/after or holes delta
- aggregate height before/after or delta
- max height after
- bumpiness after
- well depth after
- attack estimate if already reliable
- combo continuation
- b2b continuation

T-spin labels should not be trusted until the Python simulator can reproduce Headtris T-spin detection consistently.

## V3 Model Architecture

Recommended baseline:

```text
board [B, 10, 40, 10]
  -> CNN encoder
  -> board embedding [B, 128]

meta [B, 58]
  -> MLP encoder
  -> meta embedding [B, 64]

state embedding [B, 192]

placement features [B, K, P]
  -> placement MLP
  -> placement embedding [B, K, 64]

repeat state embedding to [B, K, 192]
concat -> [B, K, 256]
score MLP -> logits [B, K]
mask invalid padded placements
CrossEntropyLoss(logits, target_index)
```

`K` should be padded to `max_placements`. Keep the first implementation conservative and validate the observed maximum before hard-coding `80`.

## Cache Format

Use a V3-specific cache format instead of modifying V2 cache readers.

Recommended files per cache/shard:

```text
boards.uint8.memmap              shape=(N,10,40,10)
metas.float32.memmap             shape=(N,58)
placements.float32.memmap        shape=(N,max_placements,P)
placement_masks.uint8.memmap     shape=(N,max_placements)
targets.int64.memmap             shape=(N)
placement_counts.int64.memmap    shape=(N)
```

Recommended `meta.json` additions:

- `cache_format_version`: new value or V3-specific discriminator
- `policy_version`: `policy_v3`
- `feature_version`: likely `policy_v3_0`
- `board_shape`
- `meta_shape`
- `placement_feature_dim`
- `max_placements`
- `num_samples`
- `source_rows_seen`
- `source_rows_skipped`
- `teacher_label_missing_count`
- `teacher_label_missing_rate`
- `leakage_guard.expectedCells_used_as_input`: `false`
- `leakage_guard.expectedCells_used_as_target_only`: `true`

## Dataset Split

Current V2 split is train/validation only via `split_dataset(..., val_ratio=0.1)`.

V3 should use a stable train/validation/test split:

- Train: 80%
- Validation: 10%
- Test: 10%

Keep the split deterministic by seed and avoid mixing rows from the same replay across splits if replay-level leakage becomes a concern.

## Evaluation Metrics

Offline:

- Top-1 placement accuracy
- Top-3 placement accuracy
- Top-5 placement accuracy
- Cross entropy
- Teacher label missing rate
- Average legal placements
- Max legal placements
- Inference time per decision
- Model size
- Parameter count

Live/arena later:

- Illegal action rate
- Average game length
- Average attack per minute
- Death rate
- Win/loss versus Cold Clear or fixed baselines

## Planned Implementation Order

Phase 1: V3 offline placement scoring

1. Create `tools/policy_v3_placements.py`
   - Python source of truth for piece geometry, grounded placement enumeration, cell normalization, board simulation helpers, and placement feature extraction.
   - Validate against sampled `action.expectedCells`.

2. Create `tools/policy_v3_features.py`
   - Reuse current V2 board/meta builders where compatible.
   - Add `step_to_v3_sample()`.
   - Add V3 memmap dataset reader and cache validator.

3. Create `tools/build_policy_v3_cache.py`
   - Build V3 memmap cache under `dataset_cache/`.
   - Record skipped rows and teacher-label-missing stats.
   - Add smoke mode with `--max-samples`.

4. Create `tools/model_policy_v3.py`
   - Board encoder + meta encoder + placement encoder + masked scoring head.

5. Create `tools/train_policy_v3.py`
   - CrossEntropyLoss over masked placement logits.
   - Report top-k metrics.
   - Save checkpoint to `models/policy_v3_placement.pt` or a requested path.

6. Create `tools/evaluate_policy_v3.py`
   - Evaluate cache/checkpoint.
   - Print top-k, timing, model size, parameter count, and sample predictions.

7. Extend `tools/benchmark_policy.py` for `--policy policy_v3`
   - Compare V2 factorized action metrics against V3 placement scoring.
   - Keep live arena integration separate.

Phase 2: V3 backend/frontend integration, only after offline validation

1. Add `tools/infer_policy_v3.py`.
2. Add `backend/policy_v3_adapter.py`.
3. Extend `/api/ai/decide` to support `kind == "policy-v3"`.
4. Update `frontend/js/bot.js` policy interface only as needed for selecting `policy-v3-api`.
5. Run visible selfplay smoke tests and inspect policy diagnostics.

## Risks

- Geometry drift between Python and frontend placement logic can cause offline-valid predictions to fail in `game.forcePlacement()`.
- `expectedCells` must be target-only. It must never become a model input.
- The proposed old `[8,40,10]` / `[57]` schema is not compatible with existing V2/V2.1 caches or checkpoints.
- `max_placements = 80` may be too low. Measure first on the real dataset.
- T-spin and attack features can be wrong if Python simulation does not match Headtris rules.
- Shared junction outputs can affect other worktrees if overwritten.
- Cache builds over the full dataset are large and should be smoke-tested first.

## Test Plan

No live gameplay integration in Phase 1.

Recommended smoke tests:

```powershell
python tools/build_policy_v3_cache.py --data dataset --out dataset_cache/policy_v3_smoke --max-samples 1000 --overwrite
python tools/train_policy_v3.py --cache dataset_cache/policy_v3_smoke --epochs 1 --batch-size 64 --save models/policy_v3_smoke.pt
python tools/evaluate_policy_v3.py --cache dataset_cache/policy_v3_smoke --model models/policy_v3_smoke.pt --max-samples 1000
```

Recommended validation tests:

```powershell
python tools/build_policy_v3_cache.py --data dataset --out dataset_cache/policy_v3_full --overwrite
python tools/train_policy_v3.py --cache dataset_cache/policy_v3_full --epochs 10 --batch-size 256 --save models/policy_v3_placement.pt
python tools/evaluate_policy_v3.py --cache dataset_cache/policy_v3_full --model models/policy_v3_placement.pt
python tools/benchmark_policy.py --policy policy_v3 --cache dataset_cache/policy_v3_full --model models/policy_v3_placement.pt
```

Later live smoke tests after explicit integration approval:

```text
http://127.0.0.1:5000/api/health
http://127.0.0.1:5000/?selfplay=1&visible=1&autoRestart=0&stepDelayMs=200
http://127.0.0.1:5000/?selfplay=1&visible=0&autoRestart=1&workers=1&speedMultiplier=10&seed=1000
```

## Future Research

V3.1:

- Add placement channel or per-candidate board-after tensor.
- Add richer garbage pressure features.

V3.2:

- Top-K ranking loss.
- Pairwise ranking against weaker placements.

V4:

- Reinforcement learning.
- Self-play.
- PPO or league training after a stable environment wrapper exists.
