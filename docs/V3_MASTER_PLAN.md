# Headtris Policy V3 Master Plan

## Status

Current Version: Policy V2 Complete

Policy V2 Results:

* Dataset: 858,082 samples
* Joint Accuracy: 51.82%
* Inference: ~7 ms
* Parameters: 1.37M
* Average Legal Placements: 68.57
* Action Efficiency: 53.57%
* Invalid Action Space: 46.43%
* Illegal Action Rate: 1.42%
* Teacher Label Missing Rate: 0%

Conclusion:

Policy V2 uses a factorized action space:

Hold × Rotation × X

The model can generate actions that do not correspond to any legal placement.

Benchmark results show that approximately 46% of the action space is invalid.

Therefore Policy V3 will replace coordinate prediction with legal placement scoring.

---

# Policy V3 Goal

Replace:

hold
rotation
x

With:

Legal Placement Selection

The model must score all legal placements and choose the best one.

---

# Dataset Split

Train: 80%

Validation: 10%

Test: 10%

---

# Board Tensor

Shape:

[8, 40, 10]

Channels:

0 Occupied

1 Garbage

2 Hole Mask

3 Surface Mask

4 Ghost

5 Spawn Zone

6 Danger Zone

7 Height Map

Datatype:

uint8

---

# Meta Features

Shape:

[57]

Current Piece

7 dimensions

Hold Piece

8 dimensions

Next 5 Queue

35 dimensions

Combo

1 dimension

B2B

1 dimension

Pending Garbage Queue

5 dimensions

Datatype:

float32

---

# Placement Features

Shape:

[19]

Line Clear Type

5 dimensions

No Clear

Single

Double

Triple

Quad

Board Features

holes_created

holes_removed

height_change

aggregate_height

bumpiness

well_depth

T-Spin Features

tspin_possible

tspin_mini

tspin_full

Chain Features

b2b_result

combo_continue

Attack Features

combo_bonus

b2b_bonus

attack_sent_after_table

Datatype:

float32

---

# Policy V3 Architecture

Board Tensor

↓

CNN Encoder

↓

Board Embedding [128]

Meta Vector

↓

MLP Encoder

↓

Meta Embedding [64]

Concatenate

↓

State Embedding [192]

Placement Features

↓

Placement MLP

↓

Placement Embedding [64]

State Embedding

↓

Repeat K Times

↓

[B, K, 192]

Concatenate

↓

[B, K, 256]

Final MLP

↓

Score [B, K]

Argmax

↓

Best Legal Placement

---

# Target Generation

Input:

action.expectedCells

Procedure:

Enumerate all legal placements.

Convert each placement to cells.

Match cells against expectedCells.

Target:

placement_index

If no match:

teacher_label_missing++

skip sample

---

# Cache Format

boards.uint8.memmap

shape=(N,8,40,10)

metas.float32.memmap

shape=(N,57)

placements.float32.memmap

shape=(N,max_placements,19)

placement_masks.uint8.memmap

shape=(N,max_placements)

targets.int64.memmap

shape=(N)

placement_counts.int64.memmap

shape=(N)

Default:

max_placements = 80

---

# Training Objective

CrossEntropyLoss

Input:

Score[B,K]

Target:

placement_index

---

# Evaluation Metrics

Top-1 Accuracy

Top-3 Accuracy

Top-5 Accuracy

Inference Time

Average Game Length

Average Attack Per Minute

Illegal Action Rate

Expected Goal:

Illegal Action Rate = 0%

---

# Planned Implementation Order

Phase 1

Action Space Analysis

Status: Completed

Phase 2

build_policy_v3_cache.py

Status: Planned

Phase 3

model_policy_v3.py

Status: Planned

Phase 4

train_policy_v3.py

Status: Planned

Phase 5

evaluate_policy_v3.py

Status: Planned

Phase 6

Policy V3 Arena Integration

Status: Planned

---

# Future Research

V3.1

Placement Channel

V3.2

Top-K Ranking Loss

V4

Reinforcement Learning

Self Play

PPO

League Training
