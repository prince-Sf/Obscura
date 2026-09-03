"""Dependency-light shared-grid multi-box detector sanity path.

This is a real multi-box head for validating the Phase 5B training/export
contract. It is intentionally small and CPU-friendly, but it is not the
architecture decision for the final detector. Unlike the historical grid
probe, each spatial cell has several prediction slots and therefore can
represent multiple objects sharing a cell.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .common import extract_grid_features, intersection_over_union, read_json, sigmoid, softmax, write_json


OUTPUT_FIELDS = 1
BOX_FIELDS = 4


def _scaled_box(record: dict[str, Any], object_record: dict[str, Any], image_size: int) -> tuple[float, float, float, float]:
    source_width = max(1.0, float(record.get("width", image_size)))
    source_height = max(1.0, float(record.get("height", image_size)))
    x, y, width, height = [float(value) for value in object_record["bbox"]]
    return (
        x * image_size / source_width,
        y * image_size / source_height,
        width * image_size / source_width,
        height * image_size / source_height,
    )


def multibox_target(
    record: dict[str, Any],
    classes: list[str],
    image_size: int,
    grid_size: int,
    slots_per_cell: int,
) -> np.ndarray:
    output_size = OUTPUT_FIELDS + len(classes) + BOX_FIELDS
    target = np.zeros((grid_size * grid_size, slots_per_cell, output_size), dtype=np.float32)
    cell_size = image_size / grid_size
    per_cell: dict[int, list[tuple[float, str, tuple[float, float, float, float]]]] = {}
    for object_record in record.get("objects", []):
        label = str(object_record.get("label", ""))
        if label not in classes:
            continue
        x, y, width, height = _scaled_box(record, object_record, image_size)
        center_x, center_y = x + width / 2, y + height / 2
        column = min(grid_size - 1, max(0, int(center_x / cell_size)))
        row = min(grid_size - 1, max(0, int(center_y / cell_size)))
        cell_index = row * grid_size + column
        per_cell.setdefault(cell_index, []).append((width * height, label, (center_x, center_y, width, height)))

    for cell_index, objects in per_cell.items():
        # Stable area ordering keeps target assignment deterministic. A future
        # detector can replace this with learned anchors or Hungarian matching.
        for slot, (_area, label, (center_x, center_y, width, height)) in enumerate(
            sorted(objects, key=lambda item: item[0], reverse=True)[:slots_per_cell]
        ):
            row, column = divmod(cell_index, grid_size)
            class_index = classes.index(label)
            values = target[cell_index, slot]
            values[0] = 1.0
            values[1 + class_index] = 1.0
            values[1 + len(classes) :] = [
                (center_x / cell_size) - column,
                (center_y / cell_size) - row,
                min(1.0, width / image_size),
                min(1.0, height / image_size),
            ]
    return target


def build_multibox_training_arrays(
    manifest_path: Path,
    config: dict[str, Any],
    split: str = "train",
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    manifest = read_json(manifest_path)
    image_root = manifest_path.parent
    image_size = int(config["image_size"])
    grid_size = int(config["grid_size"])
    pool_size = int(config["pool_size"])
    slots_per_cell = int(config["slots_per_cell"])
    classes = [str(value) for value in config["classes"]]
    records = [record for record in manifest["records"] if record["split"] == split]
    if not records:
        raise ValueError(f"No records for split {split}")
    features = np.stack(
        [extract_grid_features(image_root / record["image"], image_size, grid_size, pool_size) for record in records]
    )
    targets = np.stack(
        [multibox_target(record, classes, image_size, grid_size, slots_per_cell) for record in records]
    )
    return features, targets, records


def _forward(
    features: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    hidden_weights: np.ndarray,
    hidden_bias: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    hidden_pre_activation = np.matmul(features, hidden_weights) + hidden_bias
    hidden = np.maximum(hidden_pre_activation, 0.0)
    return np.matmul(hidden, weights) + bias, hidden


def train_multibox_model(manifest_path: Path, config: dict[str, Any], output_dir: Path) -> Path:
    np.random.seed(int(config.get("seed", 1)))
    features, targets, records = build_multibox_training_arrays(manifest_path, config, "train")
    feature_count = features.shape[-1]
    class_count = len(config["classes"])
    slots_per_cell = int(config["slots_per_cell"])
    per_slot_output_size = OUTPUT_FIELDS + class_count + BOX_FIELDS
    output_size = slots_per_cell * per_slot_output_size
    hidden_size = int(config.get("hidden_size", 64))
    hidden_weights = np.random.standard_normal((feature_count, hidden_size)).astype(np.float32) * 0.05
    hidden_bias = np.zeros(hidden_size, dtype=np.float32)
    weights = np.random.standard_normal((hidden_size, output_size)).astype(np.float32) * 0.05
    bias = np.zeros(output_size, dtype=np.float32)
    learning_rate = float(config.get("learning_rate", 0.05))
    objectness_weight = float(config.get("objectness_weight", 1.0))
    class_weight = float(config.get("class_weight", 1.0))
    box_weight = float(config.get("box_weight", 2.0))
    losses: list[float] = []
    loss_components: list[dict[str, float]] = []

    flat_features = features.reshape(-1, feature_count)
    flat_targets = targets.reshape(-1, output_size)
    positive = flat_targets.reshape(-1, per_slot_output_size)[:, 0] > 0.5
    positive_count = max(1, int(np.sum(positive)))
    for _epoch in range(int(config.get("epochs", 20))):
        logits, hidden = _forward(flat_features, weights, bias, hidden_weights, hidden_bias)
        values = logits.reshape(-1, per_slot_output_size)
        target_values = flat_targets.reshape(-1, per_slot_output_size)
        objectness = sigmoid(values[:, 0])
        object_target = target_values[:, 0]
        object_loss = -np.mean(
            object_target * np.log(np.clip(objectness, 1e-6, 1.0))
            + (1.0 - object_target) * np.log(np.clip(1.0 - objectness, 1e-6, 1.0))
        )
        class_probabilities = softmax(values[:, 1 : 1 + class_count])
        class_target = target_values[:, 1 : 1 + class_count]
        class_loss = (
            -np.sum(class_target[positive] * np.log(np.clip(class_probabilities[positive], 1e-6, 1.0))) / positive_count
        )
        box_values = sigmoid(values[:, 1 + class_count :])
        box_target = target_values[:, 1 + class_count :]
        box_loss = np.mean((box_values[positive] - box_target[positive]) ** 2) if np.any(positive) else 0.0
        total_loss = objectness_weight * float(object_loss) + class_weight * float(class_loss) + box_weight * float(box_loss)
        losses.append(total_loss)
        loss_components.append({"objectness": float(object_loss), "class": float(class_loss), "box": float(box_loss)})

        gradient = np.zeros_like(values)
        gradient[:, 0] = objectness_weight * (objectness - object_target) / len(values)
        class_gradient = np.zeros_like(class_probabilities)
        class_gradient[positive] = class_weight * (class_probabilities[positive] - class_target[positive]) / positive_count
        gradient[:, 1 : 1 + class_count] = class_gradient
        box_gradient = np.zeros_like(box_values)
        if np.any(positive):
            box_gradient[positive] = (
                box_weight
                * 2.0
                * (box_values[positive] - box_target[positive])
                * box_values[positive]
                * (1.0 - box_values[positive])
                / positive_count
            )
        gradient[:, 1 + class_count :] = box_gradient
        flat_gradient = gradient.reshape(-1, output_size)
        hidden_gradient = np.matmul(flat_gradient, weights.T) * (hidden > 0.0)
        weights -= learning_rate * np.matmul(hidden.T, flat_gradient)
        bias -= learning_rate * np.sum(flat_gradient, axis=0)
        hidden_weights -= learning_rate * np.matmul(flat_features.T, hidden_gradient)
        hidden_bias -= learning_rate * np.sum(hidden_gradient, axis=0)

    output_dir.mkdir(parents=True, exist_ok=True)
    model = {
        "schemaVersion": "1.0",
        "model": str(config.get("model_name", "obscura-multibox-sanity")),
        "modelVersion": str(config.get("model_version", "sanity-1")),
        "architecture": "shared-grid-multibox-mlp",
        "inputShape": [1, int(config["grid_size"]) ** 2, feature_count],
        "outputShape": [1, int(config["grid_size"]) ** 2, output_size],
        "classes": [str(value) for value in config["classes"]],
        "imageSize": int(config["image_size"]),
        "gridSize": int(config["grid_size"]),
        "poolSize": int(config["pool_size"]),
        "slotsPerCell": slots_per_cell,
        "confidenceThreshold": float(config.get("confidence_threshold", 0.2)),
        "iouThreshold": float(config.get("iou_threshold", 0.5)),
        "hiddenWeights": hidden_weights.tolist(),
        "hiddenBias": hidden_bias.tolist(),
        "weights": weights.tolist(),
        "bias": bias.tolist(),
        "training": {
            "split": "train",
            "recordCount": len(records),
            "epochs": int(config.get("epochs", 20)),
            "initialLoss": losses[0] if losses else None,
            "finalLoss": losses[-1] if losses else None,
            "parameterCount": int(hidden_weights.size + hidden_bias.size + weights.size + bias.size),
            "source": str(config.get("source", "obscura-sanity")),
        },
    }
    model_path = output_dir / "model.json"
    write_json(model_path, model)
    write_json(output_dir / "training-history.json", {"loss": losses, "components": loss_components})
    return model_path


def load_multibox_model(model_path: Path) -> dict[str, Any]:
    model = read_json(model_path)
    for key in ("weights", "bias", "hiddenWeights", "hiddenBias"):
        model[key] = np.asarray(model[key], dtype=np.float32)
    return model


def _nms(detections: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for candidate in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        if all(
            candidate["label"] != item["label"] or intersection_over_union(candidate["bbox"], item["bbox"]) < threshold
            for item in selected
        ):
            selected.append(candidate)
    return selected


def decode_multibox_predictions(logits: np.ndarray, config_or_model: dict[str, Any]) -> list[dict[str, Any]]:
    classes = [str(value) for value in config_or_model["classes"]]
    image_size = int(config_or_model.get("imageSize", config_or_model.get("image_size")))
    grid_size = int(config_or_model.get("gridSize", config_or_model.get("grid_size")))
    slots_per_cell = int(config_or_model["slotsPerCell"] if "slotsPerCell" in config_or_model else config_or_model["slots_per_cell"])
    confidence_threshold = float(config_or_model.get("confidenceThreshold", config_or_model.get("confidence_threshold", 0.2)))
    iou_threshold = float(config_or_model.get("iouThreshold", config_or_model.get("iou_threshold", 0.5)))
    per_slot_output_size = OUTPUT_FIELDS + len(classes) + BOX_FIELDS
    values = logits.reshape(grid_size * grid_size, slots_per_cell, per_slot_output_size)
    cell_size = image_size / grid_size
    detections: list[dict[str, Any]] = []
    for cell_index in range(grid_size * grid_size):
        row, column = divmod(cell_index, grid_size)
        for slot in range(slots_per_cell):
            item = values[cell_index, slot]
            objectness = float(sigmoid(item[0]))
            probabilities = softmax(item[1 : 1 + len(classes)][None, :])[0]
            class_index = int(np.argmax(probabilities))
            confidence = objectness * float(probabilities[class_index])
            if confidence < confidence_threshold:
                continue
            box = sigmoid(item[1 + len(classes) :])
            center_x = (column + float(box[0])) * cell_size
            center_y = (row + float(box[1])) * cell_size
            width = float(box[2]) * image_size
            height = float(box[3]) * image_size
            x = max(0.0, min(float(image_size), center_x - width / 2))
            y = max(0.0, min(float(image_size), center_y - height / 2))
            width = max(0.0, min(float(image_size) - x, width))
            height = max(0.0, min(float(image_size) - y, height))
            detections.append({"label": classes[class_index], "confidence": confidence, "bbox": [x, y, width, height]})
    return _nms(detections, iou_threshold)


def predict_multibox_model(model: dict[str, Any], features: np.ndarray) -> list[list[dict[str, Any]]]:
    logits, _hidden = _forward(features, model["weights"], model["bias"], model["hiddenWeights"], model["hiddenBias"])
    return [decode_multibox_predictions(sample, model) for sample in logits]


def _average_precision(scored: list[tuple[float, bool]], ground_truth_count: int) -> float:
    if ground_truth_count <= 0:
        return 0.0
    true_positives = false_positives = 0
    points: list[tuple[float, float]] = [(0.0, 1.0)]
    for _confidence, is_true_positive in sorted(scored, key=lambda item: item[0], reverse=True):
        if is_true_positive:
            true_positives += 1
        else:
            false_positives += 1
        points.append((true_positives / ground_truth_count, true_positives / max(1, true_positives + false_positives)))
    area = 0.0
    best_precision = 0.0
    for recall, precision in reversed(points):
        best_precision = max(best_precision, precision)
        if recall > 0:
            previous_recall = max(0.0, recall - 1.0 / ground_truth_count)
            area += (recall - previous_recall) * best_precision
    return area


def evaluate_multibox_model(model_path: Path, manifest_path: Path, config: dict[str, Any], split: str) -> dict[str, Any]:
    model = load_multibox_model(model_path)
    features, _targets, records = build_multibox_training_arrays(manifest_path, config, split)
    predictions = predict_multibox_model(model, features)
    threshold = float(config.get("iou_threshold", 0.5))
    per_class = {
        label: {"truePositives": 0, "falsePositives": 0, "falseNegatives": 0} for label in config["classes"]
    }
    ground_truth_by_class = {label: 0 for label in config["classes"]}
    scored_by_class: dict[str, list[tuple[float, bool]]] = {label: [] for label in config["classes"]}
    overlaps: list[float] = []
    confidences: list[float] = []
    for record, record_predictions in zip(records, predictions):
        remaining = list(record["objects"])
        for object_record in remaining:
            if object_record["label"] in ground_truth_by_class:
                ground_truth_by_class[object_record["label"]] += 1
        for prediction in sorted(record_predictions, key=lambda item: item["confidence"], reverse=True):
            label = prediction["label"]
            confidence = float(prediction["confidence"])
            confidences.append(confidence)
            candidates = [
                (index, item, intersection_over_union(prediction["bbox"], item["bbox"]))
                for index, item in enumerate(remaining)
                if item["label"] == label
            ]
            best = max(candidates, key=lambda item: item[2], default=None)
            if best and best[2] >= threshold:
                _index, object_record, overlap = best
                per_class[label]["truePositives"] += 1
                scored_by_class[label].append((confidence, True))
                remaining.remove(object_record)
                overlaps.append(float(overlap))
            else:
                per_class[label]["falsePositives"] += 1
                scored_by_class[label].append((confidence, False))
        for object_record in remaining:
            if object_record["label"] in per_class:
                per_class[object_record["label"]]["falseNegatives"] += 1

    true_positive = sum(item["truePositives"] for item in per_class.values())
    false_positive = sum(item["falsePositives"] for item in per_class.values())
    false_negative = sum(item["falseNegatives"] for item in per_class.values())
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    per_class_result = {}
    for label, counts in per_class.items():
        class_precision = counts["truePositives"] / max(1, counts["truePositives"] + counts["falsePositives"])
        class_recall = counts["truePositives"] / max(1, counts["truePositives"] + counts["falseNegatives"])
        per_class_result[label] = {
            **counts,
            "precision": class_precision,
            "recall": class_recall,
            "f1": 2 * class_precision * class_recall / max(1e-12, class_precision + class_recall),
            "ap50": _average_precision(scored_by_class[label], ground_truth_by_class[label]),
        }
    return {
        "model": model["model"],
        "modelVersion": model["modelVersion"],
        "split": split,
        "records": len(records),
        "groundTruthObjects": sum(len(record["objects"]) for record in records),
        "detectionCount": sum(len(items) for items in predictions),
        "truePositives": true_positive,
        "falsePositives": false_positive,
        "falseNegatives": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "meanIoU": float(np.mean(overlaps)) if overlaps else 0.0,
        "map50": float(np.mean([item["ap50"] for item in per_class_result.values()])),
        "averageConfidence": float(np.mean(confidences)) if confidences else 0.0,
        "perClass": per_class_result,
    }
