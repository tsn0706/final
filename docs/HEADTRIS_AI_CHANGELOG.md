# Headtris AI Changelog

This file records major AI workflow milestones so future work can quickly recover
what changed, when, and why.

## 2026-06-19

### Policy V3 Reachable Cache

- Completed reachable-only Policy V3 cache generation.
- Built cache from reachable SRS+ placement candidates instead of grounded-only candidates.
- Added explicit teacher skip accounting:
  - `teacher_spawn_death_count`
  - `teacher_label_missing_count`
- Confirmed reachable cache statistics:
  - `num_samples`: 922,264
  - `avg_reachable_candidates`: 46.364
  - `teacher_spawn_death_count`: 91
  - `teacher_label_missing_count`: 13
- Added analysis tools for reachable missing cases and BFS frontier inspection.

## 2026-06-20

### Policy V3 Reachable Inference

- Switched Policy V3 live inference to reachable-only candidates.
- Added backend response fields for reachability verification:
  - `candidate_source`
  - `reachable_only`
  - `reachable_verified`
  - `grounded_candidate_count`
  - `reachable_candidate_count`
- Added selected candidate reachable path capture:
  - `reachable_path`
  - `reachable_path_length`
  - `reachable_path_last_state`
- Added frontend failure capture for Policy V3 mapping, reachability, and forcePlacement issues.

## 2026-06-21

### AI vs AI Tooling

- Added generic AI battle tooling.
- Supported AI kinds:
  - `builtin-basic`
  - `cold-clear-api`
  - `policy-v2-api`
  - `policy-v3-api`
- Added JSON/JSONL battle outputs for summary and per-game records.
- Added documentation for AI vs AI battle usage.

## 2026-06-23

### Shared Experiment Outputs

- Moved runtime/debug logs into shared storage:
  - `shared/logs`
- Linked worktree log directories:
  - `AI/logs -> shared/logs`
  - `develop/logs -> shared/logs`
- Confirmed generated artifacts remain ignored by git.

### Demo And Launcher Workflow

- Added lightweight launcher exe workflow.
- Kept Torch, CUDA, `.venv`, and models external to the exe.
- Added temporary ngrok demo scripts and documentation.
- Added URL option to disable selfplay dataset/replay saving:
  - `saveMatches=0`
  - `saveDataset=0`
  - `saveReplay=0`

### Policy V4 Feature Reset

- Promoted the older 8-channel / 57-meta proposal from V3 into Policy V4.
- Kept Policy V3 as the implemented 10-channel / 58-meta baseline.
- Added V4 feature/cache/model foundations:
  - `tools/policy_v4_features.py`
  - `tools/build_policy_v4_cache.py`
  - `tools/model_policy_v4.py`
- V4 cache generation defaults to reachable SRS+ candidates.
