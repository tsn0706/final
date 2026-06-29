# Policy V4 Status

## 1. Stable Version

- Commit: `db0c0fd2`
- Label: Policy V4 complete pipeline and reranker

## 2. Current Main Model

- Model: `models/policy_v4_reachable_e20.pt`
- Best checkpoint epoch: `17`

## 3. V4 Metrics

- Test top1: `58.6%`
- Test top5: `92.1%`
- Legal rate: `100%`

## 4. V4 Cache

- Cache: `dataset_cache/policy_v4_reachable_full`
- Samples: `934,422`
- Board: `8x40x10`
- Meta: `57`
- Placement features: `19`
- Reachable-only: `true`

## 5. Current Training Features

- Scheduler: yes
- Weight Decay: yes
- Early Stopping: yes
- Reachable-only cache: yes
- Hard Example Mining: no

## 6. Known Issues

- T piece misuse.
- Double I dependency.
- Covers existing holes.
- Poor judgement on when to downstack or clear.
- T-spin / overhang behavior is unstable.

## 7. Reranker Result

Heuristic rerank:

- Holes decreased.
- Lines cleared increased.
- Top1 decreased, which is expected for this style of heuristic rerank.

## 8. Cold Clear Evaluator POC

- Worktree: `AI-coldclear-api`
- Branch: `feature/coldclear-evaluator-api`
- DLL path: `cold-clear-master/target/release/cold_clear.dll`
- Do not overwrite: `backend/cold_clear/cold_clear.dll`

## 9. Recommended cc-eval Settings

- `selection_mode`: `cc-eval-rerank`
- `top_k`: `8`
- `alpha`: `0.5`
- `score_source`: `total_value`

## 10. Next Steps

- Decision Audit Tool.
- Hard Example Mining.
- V4 / V4+CC / Cold Clear live benchmark.
