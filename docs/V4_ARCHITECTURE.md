# Headtris Policy V4 Architecture

## Status

Policy V4 is the planned feature-schema reset after Policy V3.

Policy V3 remains the current production baseline:

- board tensor: `[B, 10, 40, 10]`
- meta vector: `[B, 58]`
- placement features: `[B, K, 19]`
- candidate source: reachable-only for live inference and reachable cache variants

Policy V4 keeps the V3 placement-scoring idea, but changes the state feature schema to the cleaner 8-channel board tensor and 57-dimensional meta vector described below.

## Goal

Policy V4 scores only reachable legal placements.

```text
state
  -> reachable SRS+ placement candidates
  -> deterministic placement features
  -> score each candidate
  -> argmax
```

This is intentionally a new policy version because changing board/meta dimensions makes V3 checkpoints and V3 caches incompatible.

## Input Schema

```text
Board Tensor       [B, 8, 40, 10]
Meta Vector        [B, 57]
Placement Features [B, K, 19]
```

`K` is padded per cache/model configuration. The recommended reachable cache value is `max_placements = 96`.

## Board Tensor

```text
Board [B, 8, 40, 10]
```

Channels:

```text
0 Occupied
1 Garbage
2 Hole Mask
3 Surface Mask
4 Ghost
5 Spawn Zone
6 Danger Zone
7 Height Map
```

Channel notes:

- `Occupied`: all non-empty board cells.
- `Garbage`: garbage cells only.
- `Hole Mask`: empty cells below the highest occupied cell in the same column.
- `Surface Mask`: top occupied cell of each non-empty column.
- `Ghost`: current piece landing position from the current transform, falling straight down.
- `Spawn Zone`: rows 20-23.
- `Danger Zone`: rows 16-23.
- `Height Map`: binary filled column-height mask.

## Meta Vector

```text
Meta [B, 57]
```

Layout:

```text
Current Piece:  7
Hold Piece:     8
Next 5 Queue:  35
Combo:          1
B2B:            1
Pending Queue:  5
----------------
Total:         57
```

Piece order:

```text
I, O, T, S, Z, J, L
```

Hold order:

```text
Empty, I, O, T, S, Z, J, L
```

Pending queue stores the first five raw incoming garbage values, padded with zeroes.

## Placement Features

V4 reuses the V3 placement feature vector:

```text
Placement Features [B, K, 19]
```

Feature order:

```text
0  lines_cleared_none
1  lines_cleared_single
2  lines_cleared_double
3  lines_cleared_triple
4  lines_cleared_quad
5  holes_created
6  holes_removed
7  height_change
8  aggregate_height
9  bumpiness
10 well_depth
11 tspin_possible
12 tspin_mini
13 tspin_full
14 b2b_result
15 combo_continue
16 combo_bonus
17 b2b_bonus
18 attack_sent_after_table
```

`action.expectedCells` is target-only. It must never be used as model input.

## Candidate Generation

Policy V4 uses reachable placements by default:

```text
reachable_grounded_placements(state, hold=None)
```

Reachability is SRS+ BFS from spawn with:

```text
LEFT
RIGHT
SOFT_DROP
CW
CCW
ROT_180
```

If hold produces a spawn-invalid piece, that candidate is excluded. In cache building, teacher rows that require such a hold are counted separately as `teacher_spawn_death_count`.

## Model

Baseline architecture:

```text
Board [B, 8, 40, 10]
  -> CNN Encoder
  -> Board Embedding [B, 128]

Meta [B, 57]
  -> MLP Encoder
  -> Meta Embedding [B, 64]

State Embedding [B, 192]

Placement Features [B, K, 19]
  -> Placement MLP
  -> Placement Embedding [B, K, 64]

concat(State, Placement) [B, K, 256]
  -> Final MLP
  -> Score [B, K]
```

Padding candidates are masked before loss/argmax.

## Cache

V4 cache files per shard:

```text
boards.uint8.memmap           shape=(N,8,40,10)
metas.float32.memmap          shape=(N,57)
placements.float32.memmap     shape=(N,max_placements,19)
placement_masks.uint8.memmap  shape=(N,max_placements)
targets.int64.memmap          shape=(N,)
placement_counts.int64.memmap shape=(N,)
```

Recommended smoke command:

```bat
.\.venv\Scripts\python.exe tools\build_policy_v4_cache.py --data dataset --out dataset_cache\policy_v4_reachable_smoke --max-samples 5000 --shard-size 5000 --max-placements 96 --overwrite
```

Recommended full cache name:

```text
dataset_cache/policy_v4_reachable_full
```
