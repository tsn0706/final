# AI Plan

Headtris currently uses Cold Clear as the reference AI and exports replay/dataset data for future learning systems.

## Current AI Tracks

- Cold Clear integration for live decisions
- Visible Cold Clear vs Cold Clear selfplay
- Headless selfplay for faster dataset generation
- Replay output in `replays/*.htrm`
- Step dataset output in `dataset/*.jsonl`
- Dataset inspection, filtering, and conversion tools
- First imitation learning trainer and evaluation tools
- Experiment logging, charts, and model comparison reports

## Planned AI Tracks

- No T-Spin style opponent
- Cheese Digger / downstack opponent
- Imitation model integration after offline validation
- Reinforcement learning after stable simulation and reward design
- Model comparison across FP32, FP16, INT8, and pruning

## Boundaries

- Do not modify game rules to make AI training easier.
- Do not disable gravity, spawn behavior, or player/AI parity.
- Do not connect experimental models into live gameplay unless requested.
- Keep Cold Clear behavior changes separate from dataset/training tools.

## Model Experiment Notes

The first imitation model predicts:

- hold
- rotation
- x position

Future versions may add:

- y position
- timing
- attack-aware rewards
- garbage defense labels
- policy/value heads for RL

Generated model files and training runs should remain local unless a small, intentional artifact is explicitly requested for the repo.
