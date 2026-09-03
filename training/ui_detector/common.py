from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def extract_grid_features(
    image_path: Path,
    image_size: int = 128,
    grid_size: int = 8,
    pool_size: int = 4,
) -> np.ndarray:
    """Return [grid cells, pooled RGB features] using browser-matched preprocessing."""
    if image_size % grid_size != 0:
        raise ValueError("image_size must be divisible by grid_size")
    cell_size = image_size // grid_size
    if cell_size % pool_size != 0:
        raise ValueError("grid cell size must be divisible by pool_size")
    with Image.open(image_path) as image:
        rgb = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        pixels = np.asarray(rgb, dtype=np.float32) / 255.0

    block_size = cell_size // pool_size
    features = np.empty((grid_size * grid_size, pool_size * pool_size * 3), dtype=np.float32)
    feature_index = 0
    for row in range(grid_size):
        for column in range(grid_size):
            cell = pixels[
                row * cell_size : (row + 1) * cell_size,
                column * cell_size : (column + 1) * cell_size,
            ]
            pooled: list[np.ndarray] = []
            for pooled_row in range(pool_size):
                for pooled_column in range(pool_size):
                    block = cell[
                        pooled_row * block_size : (pooled_row + 1) * block_size,
                        pooled_column * block_size : (pooled_column + 1) * block_size,
                    ]
                    pooled.append(block.mean(axis=(0, 1)))
            features[feature_index] = np.concatenate(pooled)
            feature_index += 1
    return features


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def intersection_over_union(first: list[float], second: list[float]) -> float:
    first_x, first_y, first_width, first_height = first
    second_x, second_y, second_width, second_height = second
    left = max(first_x, second_x)
    top = max(first_y, second_y)
    right = min(first_x + first_width, second_x + second_width)
    bottom = min(first_y + first_height, second_y + second_height)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first_width) * max(0.0, first_height)
    second_area = max(0.0, second_width) * max(0.0, second_height)
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0
