import json
import sys
import tempfile
from pathlib import Path

sys.path.append("python")

from dota_ai.dataset import load_jsonl_dataset
from dota_ai.train import train_logistic_model


def test_load_and_train_pipeline():
    sample = (
        '{"radiant_gold_advantage": 5000, "radiant_xp_advantage": 4200, "radiant_tower_diff": 2, "radiant_kill_diff": 10, "game_time_min": 25, "radiant_win": 1}\n'
        '{"radiant_gold_advantage": -4000, "radiant_xp_advantage": -3500, "radiant_tower_diff": -2, "radiant_kill_diff": -8, "game_time_min": 22, "radiant_win": 0}\n'
    )

    with tempfile.TemporaryDirectory() as td:
        dataset_path = Path(td) / "matches.jsonl"
        dataset_path.write_text(sample, encoding="utf-8")

        x, y = load_jsonl_dataset(dataset_path)
        model = train_logistic_model(x, y, epochs=200, learning_rate=0.000001)

    assert len(x) == 2
    assert len(y) == 2
    assert "weights" in model and "bias" in model
    assert len(model["weights"]) == 5
    json.dumps(model)
