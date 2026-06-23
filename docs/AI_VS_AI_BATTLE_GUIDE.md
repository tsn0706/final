# AI vs AI Battle Tool

`tools/battle_ai_vs_ai.py` runs browserless AI-vs-AI battles from the AI worktree.
It is meant for quick smoke checks and comparable offline battle summaries.

## Supported AI Kinds

- `builtin-basic`
- `cold-clear-api`
- `policy-v2-api`
- `policy-v3-api`

## Examples

```bat
C:\Users\simon\Desktop\Headtris\AI\.venv\Scripts\python.exe tools\battle_ai_vs_ai.py --p1 policy-v3-api --p2 cold-clear-api --games 10 --max-pieces 500
```

```bat
C:\Users\simon\Desktop\Headtris\AI\.venv\Scripts\python.exe tools\battle_ai_vs_ai.py --p1 policy-v3-api --p2 policy-v3-api --games 10 --max-pieces 500
```

```bat
C:\Users\simon\Desktop\Headtris\AI\.venv\Scripts\python.exe tools\battle_ai_vs_ai.py --p1 policy-v2-api --p2 policy-v3-api --games 10 --max-pieces 500
```

## Outputs

Default summary:

```text
reports/battles/ai_vs_ai_summary.json
```

Default per-game JSONL:

```text
reports/battles/ai_vs_ai_games.jsonl
```

Each game row includes:

- `game_index`
- `p1_kind`, `p2_kind`
- `winner`
- `reason`
- `p1_pieces`, `p2_pieces`
- `p1_total_attack`, `p2_total_attack`
- `p1_max_height`, `p2_max_height`
- `p1_dead`, `p2_dead`
- `turns`

The summary includes win rates, average pieces, average attack, average max height, and error count.

## Notes

- This tool does not use the frontend UI.
- It does not train or modify models.
- Policy V3 requires `reachable_verified=true`, `reachable_only=true`, and `candidate_source=reachable`.
- Illegal, unreachable, unmapped, or no-candidate actions lose the game for that side.
- The simulator is a lightweight Python battle runner, so it is best used for smoke testing and broad regression checks before more exact live/UI testing.
