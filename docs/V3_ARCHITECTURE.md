# Headtris Policy V3 Architecture

## 1. Purpose

Policy V3 replaces Policy V2's factorized action prediction:

```text
hold / rotation / x
```

with legal placement scoring:

```text
Current state
↓
Enumerate all legal grounded placements
↓
Score each legal placement
↓
Choose the highest-scoring placement
```

The goal is to remove invalid action generation by design.

---

## 2. High-Level Input Schema

```text
Board Tensor       [B, 8, 40, 10]
Meta Vector        [B, 57]
Placement Features [B, K, 19]
```

Where:

- `B` = batch size
- `K` = number of legal placement candidates for each state
- Output = `Score [B, K]`
- Final action = `argmax(score)`

---

## 3. Dataset Split

```text
Train: 80%
Val:   10%
Test:  10%
```

Purpose:

- Train: model optimization
- Validation: model selection and hyperparameter tuning
- Test: final V2 vs V3 comparison

---

## 4. Board Tensor

### Shape

```text
Board [B, 8, 40, 10]
```

Single sample:

```text
Board [8, 40, 10]
```

### Channels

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

### Channel Meaning

#### 0. Occupied

Marks all occupied board cells.

#### 1. Garbage

Marks garbage cells.

#### 2. Hole Mask

Marks empty cells that have at least one occupied cell above them in the same column.

#### 3. Surface Mask

Marks the top contour / surface of the stack.

#### 4. Ghost

Marks the ghost landing position of the current piece.

#### 5. Spawn Zone

Marks the spawn zone.

#### 6. Danger Zone

Marks high-risk rows.

#### 7. Height Map

Encodes column height information spatially.

---

## 5. Meta Vector

### Shape

```text
Meta [B, 57]
```

Single sample:

```text
Meta [57]
```

### Composition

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

### Current Piece [7]

Order:

```text
I, O, T, S, Z, J, L
```

Examples:

```text
I = [1,0,0,0,0,0,0]
O = [0,1,0,0,0,0,0]
T = [0,0,1,0,0,0,0]
S = [0,0,0,1,0,0,0]
Z = [0,0,0,0,1,0,0]
J = [0,0,0,0,0,1,0]
L = [0,0,0,0,0,0,1]
```

### Hold Piece [8]

Order:

```text
Empty, I, O, T, S, Z, J, L
```

Examples:

```text
Empty = [1,0,0,0,0,0,0,0]
I     = [0,1,0,0,0,0,0,0]
O     = [0,0,1,0,0,0,0,0]
T     = [0,0,0,1,0,0,0,0]
S     = [0,0,0,0,1,0,0,0]
Z     = [0,0,0,0,0,1,0,0]
J     = [0,0,0,0,0,0,1,0]
L     = [0,0,0,0,0,0,0,1]
```

### Next 5 Queue [35]

Each queue piece uses the same 7-piece one-hot order:

```text
I, O, T, S, Z, J, L
```

```text
5 × 7 = 35
```

### Combo [1]

Use raw combo value.

### B2B [1]

Use raw B2B value or boolean-compatible numeric value.

### Pending Queue [5]

```text
[p1, p2, p3, p4, p5]
```

Each value is raw incoming garbage amount in that queue slot.

---

## 6. Placement Features

### Shape

```text
Placement Features [B, K, 19]
```

Single placement:

```text
Placement Features [19]
```

Each legal placement candidate receives one 19-dimensional feature vector.

### Feature Definition

#### Lines Cleared One-Hot [5]

```text
0 = No Clear = [1,0,0,0,0]
1 = Single   = [0,1,0,0,0]
2 = Double   = [0,0,1,0,0]
3 = Triple   = [0,0,0,1,0]
4 = Quad     = [0,0,0,0,1]
```

#### Board Delta Features [3]

```text
holes_created  [1]
holes_removed  [1]
height_change  [1]
```

Definitions:

```text
holes_created = number of new holes produced by this placement
holes_removed = number of holes removed by this placement
height_change = new_max_height - old_max_height
```

#### Board Shape Features [3]

```text
aggregate_height [1]
bumpiness         [1]
well_depth        [1]
```

Definitions:

```text
aggregate_height = Σ column_heights
bumpiness = Σ |height[i] - height[i+1]|
well_depth = total well depth
```

#### T-Spin Features [3]

```text
tspin_possible [1]
tspin_mini     [1]
tspin_full     [1]
```

These should only be trusted once Python T-spin detection matches Headtris live rules.

#### Chain Features [2]

```text
b2b_result      [1]
combo_continue  [1]
```

#### Attack Features [3]

```text
combo_bonus              [1]
b2b_bonus                [1]
attack_sent_after_table  [1]
```

### Dimension Check

```text
lines_cleared_onehot     5
holes_created            1
holes_removed            1
height_change            1
aggregate_height         1
bumpiness                1
well_depth               1
tspin_possible           1
tspin_mini               1
tspin_full               1
b2b_result               1
combo_continue           1
combo_bonus              1
b2b_bonus                1
attack_sent_after_table  1
--------------------------
Total                    19
```

---

## 7. Legal Placement Candidates

Policy V3 does not directly predict:

```text
hold / rotation / x
```

Instead, for each state:

1. Enumerate all legal grounded placements.
2. Build placement features for each candidate.
3. Score each candidate.
4. Select the highest-scoring legal candidate.

Each candidate must contain:

```text
hold
piece
rotation
x
y
cells
placement_features
```

`K` is variable:

```text
K = number of legal placements
```

Training uses padding and a placement mask.

---

## 8. Target Generation

Teacher data comes from Cold Clear selfplay.

The selfplay dataset contains:

```text
self_state
action.expectedCells
```

Target generation:

1. Read `self_state`.
2. Enumerate all legal grounded placements.
3. Convert each candidate placement to occupied cells.
4. Normalize candidate cells.
5. Normalize `action.expectedCells`.
6. Find the matching placement.
7. The matching index becomes `target_index`.

Example:

```text
Legal placements: 0, 1, 2, ..., 17, ..., 67
Cold Clear expectedCells matches placement 17.

target_index = 17
```

If no candidate matches `expectedCells`, skip the sample and increment:

```text
teacher_label_missing_count
```

Leakage rule:

```text
expectedCells may be used as target only.
expectedCells must never be used as model input.
```

---

## 9. Model Architecture

### Board Encoder

```text
Board [B, 8, 40, 10]
↓
CNN Encoder
↓
Board Embedding [B, 128]
```

### Meta Encoder

```text
Meta [B, 57]
↓
MLP Encoder
↓
Meta Embedding [B, 64]
```

### State Embedding

```text
Board Embedding [B, 128]
Meta Embedding  [B, 64]
↓
Concat
↓
State Embedding [B, 192]
```

### Placement Encoder

```text
Placement Features [B, K, 19]
↓
Placement MLP
↓
Placement Embedding [B, K, 64]
```

### State-Placement Fusion

```text
State Embedding [B, 192]
↓
repeat K times
↓
[B, K, 192]

State Embedding      [B, K, 192]
Placement Embedding  [B, K, 64]
↓
Concat
↓
[B, K, 256]
```

### Scoring Head

```text
[B, K, 256]
↓
Final MLP
↓
Score [B, K]
```

Selected placement:

```text
argmax(Score)
```

---

## 10. Architecture Diagram

```text
Board Tensor
  ↓ CNN
Board Embedding ┐
                 ├→ State Embedding ┐
Meta Vector      │                  │
  ↓ MLP          ┘                  ↓
Meta Embedding                 concat with
                              Placement Embedding
Placement Features                  ↓
  ↓ MLP                         Final MLP
Placement Embedding                  ↓
                                  Score
```

Expanded:

```text
Board [B, 8, 40, 10]
↓
CNN Encoder
↓
Board Embedding [B, 128]

Meta [B, 57]
↓
MLP Encoder
↓
Meta Embedding [B, 64]

Concat
↓
State Embedding [B, 192]

Placement Features [B, K, 19]
↓
Placement MLP
↓
Placement Embedding [B, K, 64]

State Embedding copied K times
↓
[B, K, 192]

Concat(State, Placement)
↓
[B, K, 256]

Final MLP
↓
Score [B, K]

Argmax
↓
Best Legal Placement
```

---

## 11. Training Objective

Policy V3 is trained with supervised imitation learning.

Teacher:

```text
Cold Clear selfplay
```

Input:

```text
Board
Meta
Legal Placement Features
```

Target:

```text
target_index
```

Loss:

```text
CrossEntropyLoss(Score[B,K], target_index)
```

Padding placements must be masked so they cannot be selected.

---

## 12. Evaluation Metrics

Offline:

```text
Top-1 Placement Accuracy
Top-3 Placement Accuracy
Top-5 Placement Accuracy
Cross Entropy Loss
Teacher Label Missing Rate
Average Legal Placements
Max Legal Placements
Inference Time Per Decision
Model Size
Parameter Count
```

Live after integration:

```text
Illegal Action Rate
Average Pieces Survived
Average Attack
Average APM
Death Rate
Win Rate vs Baselines
```

Expected core improvement:

```text
Policy V2 illegal action rate > 0
Policy V3 illegal action rate = 0
```

---

## 13. V2 vs V3 Research Difference

### Policy V2

```text
Board + Meta
↓
CNN + MLP
↓
hold head
rotation head
x head
```

Problems:

```text
Factorized Action Space
Independent Action Heads
Invalid Action Generation
No Legal Action Mask
```

V2 action space:

```text
2 × 4 × 16 = 128
```

Benchmark result:

```text
Average legal placements: 68.57
Action efficiency: 53.57%
Invalid action space: 46.43%
Illegal action rate: 1.42%
Teacher label missing rate: 0%
```

### Policy V3

```text
Board + Meta + Placement Features
↓
Legal Placement Scoring
↓
Best Legal Placement
```

Advantages:

```text
Only scores legal placements
No invalid action generation
Action space matches actual Tetris decision space
More suitable for imitation learning and later RL
```

---

## 14. Implementation Notes

Recommended files:

```text
tools/policy_v3_placements.py
tools/policy_v3_features.py
tools/build_policy_v3_cache.py
tools/model_policy_v3.py
tools/train_policy_v3.py
tools/evaluate_policy_v3.py
tools/infer_policy_v3.py
backend/policy_v3_adapter.py
```

Phase 1 should be offline only:

```text
cache → train → evaluate
```

Live integration should only happen after offline validation.

---

## 15. Important Risks

### Geometry Drift

Python placement enumeration must match frontend `forcePlacement()` behavior.

### expectedCells Leakage

`action.expectedCells` must be target-only and must not become an input feature.

### T-Spin Feature Accuracy

T-spin features are high risk unless Python T-spin detection exactly matches Headtris.

### max_placements

Do not hard-code `max_placements = 80` until measuring the real dataset.

### Cache Size

Avoid storing full per-placement board tensors in V3.0.

Use compact placement features first.

Placement Channel can be added in V3.1.

---

## 16. Recommended Phase Plan

### V3.0

```text
Board [8,40,10]
Meta [57]
Placement Features [19]
Legal Placement Scoring
```

No placement channel.

### V3.1

Add:

```text
Placement Channel
Candidate board-after tensor
Richer garbage pressure features
```

### V3.2

Add:

```text
Top-K ranking loss
Pairwise ranking loss
```

### V4

Add:

```text
Reinforcement Learning
Self-play
PPO or league training
```
