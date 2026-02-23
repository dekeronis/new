from __future__ import annotations

import json
import math
from pathlib import Path


def train_logistic_model(
    x: list[list[float]],
    y: list[int],
    *,
    epochs: int = 500,
    learning_rate: float = 0.001,
) -> dict:
    if len(x) != len(y):
        raise ValueError("X and y must have the same length")

    feature_count = len(x[0])
    weights = [0.0] * feature_count
    bias = 0.0

    n = float(len(x))

    for _ in range(epochs):
        grad_w = [0.0] * feature_count
        grad_b = 0.0

        for row, target in zip(x, y):
            pred = _sigmoid(_dot(weights, row) + bias)
            error = pred - target
            for i in range(feature_count):
                grad_w[i] += error * row[i]
            grad_b += error

        for i in range(feature_count):
            weights[i] -= learning_rate * (grad_w[i] / n)
        bias -= learning_rate * (grad_b / n)

    return {"bias": bias, "weights": weights}


def save_model(model: dict, output: str | Path) -> None:
    output = Path(output)
    output.write_text(json.dumps(model, indent=2), encoding="utf-8")


def _dot(a: list[float], b: list[float]) -> float:
    return sum(i * j for i, j in zip(a, b))


def _sigmoid(v: float) -> float:
    if v >= 0:
        z = math.exp(-v)
        return 1.0 / (1.0 + z)
    z = math.exp(v)
    return z / (1.0 + z)
