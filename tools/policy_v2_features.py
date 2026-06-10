from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset, random_split


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


PIECES = ["I", "O", "T", "S", "Z", "J", "L"]
PIECE_TO_INDEX = {piece: index for index, piece in enumerate(PIECES)}
BOARD_CELLS = set(".IOTSZJLG")
BOARD_CHANNELS = 10
BOARD_HEIGHT = 40
BOARD_WIDTH = 10
X_MIN = -3
X_MAX = 12
X_CLASSES = X_MAX - X_MIN + 1
QUEUE_PREVIEW = 5
DANGER_ROWS = range(20, 24)
SUPPORTED_FEATURE_VERSIONS = {"policy_v2", "policy_v2_1"}
FEATURE_ZONES = {
    "policy_v2": {
        "spawn_rows": range(20, 24),
        "danger_rows": range(20, 24),
        "channel_9": "danger/spawn zone rows 20-23",
    },
    "policy_v2_1": {
        "spawn_rows": range(20, 24),
        "danger_rows": range(16, 24),
        "channel_9": "danger zone rows 16-23; spawn zone rows 20-23 tracked as constant for future versions",
    },
}

# current 7 + hold 8 + queue 5*7 + pending/combo/b2b/can_hold + aggregate/max height/holes/bumpiness
META_DIM = 7 + 8 + QUEUE_PREVIEW * 7 + 8


@dataclass(frozen=True)
class SampleRef:
    path: Path
    offset: int


def dataset_paths(dataset_input: Path) -> list[Path]:
    if dataset_input.is_file():
        return [dataset_input]
    return sorted(path for path in dataset_input.glob("*.jsonl") if path.name != "interesting.jsonl")


def iter_steps(paths: Iterable[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                text = line.strip()
                if not text:
                    continue
                try:
                    yield path, line_no, json.loads(text)
                except json.JSONDecodeError:
                    yield path, line_no, None


def one_hot(index: int | None, size: int) -> list[float]:
    values = [0.0] * size
    if index is not None and 0 <= index < size:
        values[index] = 1.0
    return values


def piece_index(piece: Any) -> int | None:
    return PIECE_TO_INDEX.get(piece) if isinstance(piece, str) else None


def board_rows(board: Any) -> list[str] | None:
    if not isinstance(board, str):
        return None
    rows = board.split("/")
    if len(rows) != BOARD_HEIGHT:
        return None
    for row in rows:
        if len(row) != BOARD_WIDTH or set(row) - BOARD_CELLS:
            return None
    return rows


def feature_zones(feature_version: str = "policy_v2") -> dict[str, Any]:
    if feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise ValueError(f"Unsupported feature_version: {feature_version}")
    return FEATURE_ZONES[feature_version]


def board_channels(board: Any, feature_version: str = "policy_v2") -> np.ndarray | None:
    rows = board_rows(board)
    if rows is None:
        return None

    zones = feature_zones(feature_version)
    danger_rows = zones["danger_rows"]
    out = np.zeros((BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH), dtype=np.float32)
    for y, row in enumerate(rows):
        if y in danger_rows:
            out[9, y, :] = 1.0
        for x, cell in enumerate(row):
            if cell == ".":
                continue
            out[0, y, x] = 1.0
            if cell == "G":
                out[1, y, x] = 1.0
                continue
            idx = piece_index(cell)
            if idx is not None:
                out[2 + idx, y, x] = 1.0
    return out


def board_aggregate_features(board: Any) -> tuple[float, float, float, float] | None:
    rows = board_rows(board)
    if rows is None:
        return None

    heights: list[int] = []
    holes = 0
    for x in range(BOARD_WIDTH):
        occupied_y = [y for y, row in enumerate(rows) if row[x] != "."]
        if not occupied_y:
            heights.append(0)
            continue
        top = max(occupied_y)
        heights.append(top + 1)
        holes += sum(1 for y in range(top) if rows[y][x] == ".")

    aggregate_height = sum(heights) / (BOARD_WIDTH * BOARD_HEIGHT)
    max_height = max(heights) / BOARD_HEIGHT
    holes_norm = min(holes, BOARD_WIDTH * BOARD_HEIGHT) / (BOARD_WIDTH * BOARD_HEIGHT)
    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(BOARD_WIDTH - 1))
    bumpiness_norm = min(bumpiness, BOARD_WIDTH * BOARD_HEIGHT) / (BOARD_WIDTH * BOARD_HEIGHT)
    return aggregate_height, max_height, holes_norm, bumpiness_norm


def build_meta(state: dict[str, Any]) -> np.ndarray | None:
    current = state.get("current")
    current_state = state.get("current_state") or {}
    if current is None and isinstance(current_state, dict):
        current = current_state.get("piece")
    current_idx = piece_index(current)
    if current_idx is None:
        return None

    hold_idx = piece_index(state.get("hold"))
    hold_features = one_hot(hold_idx if hold_idx is not None else 7, 8)

    queue_features: list[float] = []
    queue = state.get("queue") or []
    if not isinstance(queue, list):
        queue = []
    for piece in queue[:QUEUE_PREVIEW]:
        queue_features.extend(one_hot(piece_index(piece), 7))
    while len(queue_features) < QUEUE_PREVIEW * 7:
        queue_features.extend([0.0] * 7)

    aggregates = board_aggregate_features(state.get("board"))
    if aggregates is None:
        return None

    pending = max(0.0, min(40.0, float(state.get("pending_garbage") or 0))) / 40.0
    combo = max(-1.0, min(20.0, float(state.get("combo") or 0)))
    combo_norm = (combo + 1.0) / 21.0
    b2b = 1.0 if state.get("b2b") else 0.0

    # Headtris dataset rows are one decision per piece, so hold is normally legal unless the player is dead.
    can_hold = 0.0 if state.get("dead") else 1.0

    numeric = [pending, combo_norm, b2b, can_hold, *aggregates]
    return np.array(one_hot(current_idx, 7) + hold_features + queue_features + numeric, dtype=np.float32)


def valid_labels(action: Any) -> tuple[int, int, int] | None:
    if not isinstance(action, dict):
        return None
    rotation = action.get("rotation")
    x = action.get("x")
    if not isinstance(rotation, int) or not 0 <= rotation <= 3:
        return None
    if not isinstance(x, (int, float)):
        return None
    x_int = int(x)
    if x_int != x or not X_MIN <= x_int <= X_MAX:
        return None
    return int(bool(action.get("hold"))), int(rotation), x_int - X_MIN


def value_target(step: dict[str, Any]) -> float:
    training = step.get("training") or {}
    if isinstance(training, dict) and isinstance(training.get("reward_hint"), (int, float)):
        return float(training["reward_hint"])
    result = step.get("result") or {}
    if not isinstance(result, dict):
        return 0.0
    reward = float(result.get("attack") or 0)
    reward += float(result.get("cleared") or 0) * 0.35
    if result.get("tspin"):
        reward += 1.25
    if result.get("self_dead_after"):
        reward -= 10.0
    if result.get("opponent_dead_after"):
        reward += 10.0
    return reward


def step_to_sample(step: dict[str, Any] | None, feature_version: str = "policy_v2"):
    if not isinstance(step, dict):
        return None
    state = step.get("self_state")
    if not isinstance(state, dict):
        return None

    labels = valid_labels(step.get("action"))
    if labels is None:
        return None

    board = board_channels(state.get("board"), feature_version=feature_version)
    meta = build_meta(state)
    if board is None or meta is None:
        return None

    hold, rotation, x = labels
    return board, meta, hold, rotation, x, value_target(step)


class PolicyV2JsonlDataset(Dataset):
    def __init__(self, dataset_input: str | Path, max_samples: int | None = None):
        self.dataset_input = Path(dataset_input)
        self.max_samples = max_samples if max_samples and max_samples > 0 else None
        self.paths = dataset_paths(self.dataset_input)
        if not self.paths:
            raise SystemExit(f"No dataset .jsonl files found in {self.dataset_input}")
        self.refs: list[SampleRef] = []
        self.total_rows = 0
        self.skipped_rows = 0
        self._build_index()
        if not self.refs:
            raise SystemExit("No usable policy v2 samples found.")

    def _build_index(self) -> None:
        for path in self.paths:
            with path.open("rb") as fh:
                while True:
                    offset = fh.tell()
                    raw = fh.readline()
                    if not raw:
                        break
                    text = raw.strip()
                    if not text:
                        continue
                    self.total_rows += 1
                    try:
                        step = json.loads(text)
                    except json.JSONDecodeError:
                        self.skipped_rows += 1
                        continue
                    if step_to_sample(step) is None:
                        self.skipped_rows += 1
                        continue
                    self.refs.append(SampleRef(path=path, offset=offset))
                    if self.max_samples is not None and len(self.refs) >= self.max_samples:
                        return

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, index: int):
        ref = self.refs[index]
        with ref.path.open("rb") as fh:
            fh.seek(ref.offset)
            step = json.loads(fh.readline())
        sample = step_to_sample(step)
        if sample is None:
            raise RuntimeError(f"Indexed sample became invalid: {ref.path}:{ref.offset}")
        board, meta, hold, rotation, x, value = sample
        return (
            torch.tensor(board, dtype=torch.float32),
            torch.tensor(meta, dtype=torch.float32),
            torch.tensor(hold, dtype=torch.long),
            torch.tensor(rotation, dtype=torch.long),
            torch.tensor(x, dtype=torch.long),
            torch.tensor(value, dtype=torch.float32),
        )


def split_dataset(dataset: Dataset, val_ratio: float = 0.1, seed: int = 1337):
    val_size = max(1, int(len(dataset) * val_ratio)) if len(dataset) > 1 else 0
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    if val_size == 0:
        return dataset, dataset
    return random_split(dataset, [train_size, val_size], generator=generator)


def validate_policy_cache(cache_dir: str | Path, feature_version: str | None = None) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"Policy cache meta.json not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("cache_format_version") != 1:
        raise SystemExit(f"Unsupported cache_format_version: {meta.get('cache_format_version')}")
    cache_feature_version = meta.get("feature_version")
    if cache_feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise SystemExit(f"Unsupported feature_version: {cache_feature_version}")
    if feature_version is not None and cache_feature_version != feature_version:
        raise SystemExit(f"Unsupported feature_version: {cache_feature_version} (expected {feature_version})")
    if meta.get("board_shape") != [BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH]:
        raise SystemExit(f"Cache board_shape mismatch: {meta.get('board_shape')}")
    if meta.get("board_dtype") != "uint8":
        raise SystemExit(f"Cache board_dtype mismatch: {meta.get('board_dtype')}")
    if meta.get("meta_shape") != [META_DIM]:
        raise SystemExit(f"Cache meta_shape mismatch: {meta.get('meta_shape')}")
    if meta.get("meta_dtype") != "float32":
        raise SystemExit(f"Cache meta_dtype mismatch: {meta.get('meta_dtype')}")
    label_heads = meta.get("label_heads") or {}
    required = {
        "hold": ("int64", 2),
        "rotation": ("int64", 4),
        "x": ("int64", X_CLASSES),
        "value": ("float32", None),
    }
    for name, (dtype, classes) in required.items():
        spec = label_heads.get(name)
        if not isinstance(spec, dict):
            raise SystemExit(f"Cache label head missing: {name}")
        if spec.get("dtype") != dtype:
            raise SystemExit(f"Cache label head dtype mismatch for {name}: {spec.get('dtype')}")
        if classes is not None and spec.get("num_classes") != classes:
            raise SystemExit(f"Cache label head classes mismatch for {name}: {spec.get('num_classes')}")
    leakage = meta.get("leakage_guard") or {}
    if leakage.get("expectedCells_used_as_input") is not False:
        raise SystemExit("Cache leakage guard failed: expectedCells_used_as_input must be false")
    return meta


class MemmapPolicyDataset(Dataset):
    def __init__(self, cache_dir: str | Path, max_samples: int | None = None):
        self.cache_dir = Path(cache_dir)
        self.cache_meta = validate_policy_cache(self.cache_dir)
        self.shard_size = int(self.cache_meta["shard_size"])
        self.total_rows = int(self.cache_meta["num_samples"])
        self.skipped_rows = 0
        self.paths: list[Path] = [self.cache_dir / f"shard_{i:05d}" for i in range(int(self.cache_meta["num_shards"]))]
        self.length = self.total_rows
        if max_samples and max_samples > 0:
            self.length = min(self.length, int(max_samples))
        self._shards: dict[int, dict[str, np.memmap]] = {}

    def __len__(self) -> int:
        return self.length

    def shard_count(self, shard_index: int) -> int:
        remaining = self.total_rows - shard_index * self.shard_size
        return max(0, min(self.shard_size, remaining))

    def _open_shard(self, shard_index: int) -> dict[str, np.memmap]:
        cached = self._shards.get(shard_index)
        if cached is not None:
            return cached
        count = self.shard_count(shard_index)
        shard_dir = self.cache_dir / f"shard_{shard_index:05d}"
        if count <= 0 or not shard_dir.exists():
            raise IndexError(f"Invalid cache shard: {shard_index}")
        shard = {
            "boards": np.memmap(shard_dir / "boards.uint8.memmap", dtype=np.uint8, mode="r", shape=(count, BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH)),
            "metas": np.memmap(shard_dir / "metas.float32.memmap", dtype=np.float32, mode="r", shape=(count, META_DIM)),
            "hold": np.memmap(shard_dir / "hold.int64.memmap", dtype=np.int64, mode="r", shape=(count,)),
            "rotation": np.memmap(shard_dir / "rotation.int64.memmap", dtype=np.int64, mode="r", shape=(count,)),
            "x": np.memmap(shard_dir / "x.int64.memmap", dtype=np.int64, mode="r", shape=(count,)),
            "value": np.memmap(shard_dir / "value.float32.memmap", dtype=np.float32, mode="r", shape=(count,)),
        }
        self._shards[shard_index] = shard
        return shard

    def __getitem__(self, index: int):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard_index = index // self.shard_size
        local_index = index % self.shard_size
        shard = self._open_shard(shard_index)
        return (
            torch.tensor(shard["boards"][local_index], dtype=torch.float32),
            torch.tensor(shard["metas"][local_index], dtype=torch.float32),
            torch.tensor(int(shard["hold"][local_index]), dtype=torch.long),
            torch.tensor(int(shard["rotation"][local_index]), dtype=torch.long),
            torch.tensor(int(shard["x"][local_index]), dtype=torch.long),
            torch.tensor(float(shard["value"][local_index]), dtype=torch.float32),
        )


def feature_spec(feature_version: str = "policy_v2") -> dict[str, Any]:
    zones = feature_zones(feature_version)
    return {
        "feature_version": feature_version,
        "board_shape": [BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH],
        "board_channels": [
            "occupied",
            "garbage",
            "I cells",
            "O cells",
            "T cells",
            "S cells",
            "Z cells",
            "J cells",
            "L cells",
            zones["channel_9"],
        ],
        "spawn_rows": [min(zones["spawn_rows"]), max(zones["spawn_rows"])],
        "danger_rows": [min(zones["danger_rows"]), max(zones["danger_rows"])],
        "meta_dim": META_DIM,
        "meta": [
            "current piece one-hot 7",
            "hold piece one-hot 8 including null",
            "next queue first 5 pieces one-hot 7 each",
            "pending garbage normalized",
            "combo normalized",
            "b2b",
            "can_hold",
            "aggregate height normalized",
            "max height normalized",
            "holes normalized",
            "bumpiness normalized",
        ],
        "labels": {
            "hold": 2,
            "rotation": 4,
            "x": {"classes": X_CLASSES, "min": X_MIN, "max": X_MAX},
            "value": "training.reward_hint proxy",
        },
        "leakage_guard": "action.expectedCells and label landing cells are not used as inputs",
    }
