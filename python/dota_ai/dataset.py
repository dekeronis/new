from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

FEATURE_ORDER = [
    "radiant_gold_advantage",
    "radiant_xp_advantage",
    "radiant_tower_diff",
    "radiant_kill_diff",
    "game_time_min",
]


def load_jsonl_dataset(path: str | Path) -> tuple[list[list[float]], list[int]]:
    path = Path(path)
    x: list[list[float]] = []
    y: list[int] = []

    for line in _iter_non_empty_lines(path):
        row = json.loads(line)
        x.append([float(row[name]) for name in FEATURE_ORDER])
        y.append(int(row["radiant_win"]))

    if not x:
        raise ValueError(f"Dataset is empty: {path}")

    return x, y


def _iter_non_empty_lines(path: Path) -> Iterable[str]:
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            stripped = raw.strip()
            if stripped:
                yield stripped
