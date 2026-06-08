# Headtris Dataset Tools

Headtris training output is split into two file types:

- `.htrm` files in `replays/` are complete match replays. They keep match metadata, players, and the full ordered step list for one game.
- `.jsonl` files in `dataset/` are training data. Each line is one step, so Python training scripts can stream the data without loading a whole match at once.

The current dataset is suitable for a first imitation learning pass. Reinforcement learning reward shaping, rollout control, and environment reset logic can be added later.

## Inspect Dataset

Run:

```powershell
python tools/inspect_dataset.py
```

This reads `dataset/*.jsonl`, prints a console summary, and writes `reports/dataset_summary.json`.

It reports:

- total steps and matches
- piece distribution
- hold, rotation, x, and y action distributions
- line clear, attack, T-spin, all clear, and death counts
- bad rows such as missing states, missing actions, illegal action fields, and invalid board strings

You can inspect a single file or change the report path:

```powershell
python tools/inspect_dataset.py dataset/example.jsonl --report reports/example_summary.json
```

## Convert Replay To Dataset

Run:

```powershell
python tools/htrm_to_dataset.py
```

This reads `replays/*.htrm` and writes one `dataset/{match_id}.jsonl` file per replay.

Each output step preserves:

- `self_state`
- `opponent_state`
- `action`
- `result`
- `next_self_state`
- `next_opponent_state`
- `training`
- match metadata such as `match_id`, `step`, and `player`

You can convert one replay or choose another output directory:

```powershell
python tools/htrm_to_dataset.py replays/example.htrm --output dataset
```

## Filter Interesting Steps

Run:

```powershell
python tools/filter_dataset.py
```

This reads `dataset/*.jsonl` and writes `dataset/interesting.jsonl`.

A step is kept when any of these are true:

- T-spin result
- attack is at least 4
- cleared lines equals 4
- self has pending garbage
- opponent has pending garbage
- `training.interesting` is `true`

You can filter a single file or choose another output path:

```powershell
python tools/filter_dataset.py dataset/example.jsonl --output dataset/interesting.jsonl
```
