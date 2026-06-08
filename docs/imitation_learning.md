# Headtris Imitation Learning

This is the first training path for imitating Cold Clear decisions from Headtris dataset JSONL files. It is not reinforcement learning, PPO, or a live gameplay bot yet.

The trainer reads `dataset/*.jsonl`, uses `self_state` as input, and learns three action heads:

- `hold`: 0 or 1
- `rotation`: 0, 1, 2, or 3
- `x`: class for x positions from `-3` to `12`

The first version does not predict `y`.

## Install

```powershell
pip install -r requirements-ai.txt
```

## Train

```powershell
python tools/train_imitation.py --data dataset --epochs 10 --batch-size 256 --save models/imitation_v1.pt
```

The checkpoint contains the model weights, config, piece mapping, x range, input feature spec, epoch, and validation metrics.

Each training run also creates an experiment folder:

```text
runs/{run_id}/
  metrics.csv
  metrics.json
  config.json
  summary.json
  checkpoints/best.pt
  checkpoints/last.pt
```

You can name the run and choose the run directory:

```powershell
python tools/train_imitation.py --data dataset --epochs 3 --run-name smoke_test --runs-dir runs --save models/imitation_v1.pt
```

## Watch Dataset

Use watch mode while headless selfplay is generating new data:

```powershell
python tools/train_imitation.py --data dataset --watch --save models/imitation_v1.pt
```

Watch mode rescans the dataset every 30 seconds and continues training from the current model weights.

## Evaluate

```powershell
python tools/evaluate_imitation.py --data dataset --model models/imitation_v1.pt
```

Evaluation prints hold, rotation, x, and joint accuracy, then shows a few true/predicted action examples.

## Plot Experiments

```powershell
python tools/plot_experiments.py --runs-dir runs --out reports/figures
```

This writes loss, accuracy, joint accuracy, inference time, and model size figures. The comparison charts are created when multiple runs are available.

## Compare Model Variants

```powershell
python tools/compare_models.py --model models/imitation_v1.pt --data dataset --out reports/model_comparison.csv
```

The comparison includes FP32 baseline, FP16 when supported, INT8 dynamic quantization when supported, and a pruning placeholder marked `not_implemented`.

## Generate Report

```powershell
python tools/generate_ai_report.py --runs-dir runs --comparison reports/model_comparison.csv --out reports/ai_training_report.md
```

The report combines dataset summary, training curves, best model metrics, compression comparison, experiment conclusions, and next-step suggestions.

## Notes

This model only imitates Cold Clear actions already present in the dataset. It is not connected back into the game yet. A future step can convert this model into an inference adapter, and reinforcement learning can be added later after reward shaping and environment reset logic are ready.

FLOPs are currently recorded as `null` because v1 avoids adding a heavyweight FLOPs estimation dependency.
