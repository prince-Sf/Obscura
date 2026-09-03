from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .common import extract_grid_features, intersection_over_union, read_json, sigmoid, softmax, write_json


OUTPUT_FIELDS = 1
BOX_FIELDS = 4


def _grid_target(record: dict[str, Any], classes: list[str], image_size: int, grid_size: int) -> np.ndarray:
    target = np.zeros((grid_size * grid_size, OUTPUT_FIELDS + len(classes) + BOX_FIELDS), dtype=np.float32)
    cell_size = image_size / grid_size
    occupied: dict[int, float] = {}
    for object_record in record["objects"]:
        label = str(object_record["label"])
        if label not in classes:
            continue
        x, y, width, height = [float(value) for value in object_record["bbox"]]
        # Source manifests keep boxes in original image pixels.  The browser
        # feature extractor resizes the image to image_size, so targets must be
        # transformed into that same coordinate system before cell assignment.
        source_width = max(1.0, float(record.get("width", image_size)))
        source_height = max(1.0, float(record.get("height", image_size)))
        x *= image_size / source_width
        y *= image_size / source_height
        width *= image_size / source_width
        height *= image_size / source_height
        center_x = x + width / 2
        center_y = y + height / 2
        column = min(grid_size - 1, max(0, int(center_x / cell_size)))
        row = min(grid_size - 1, max(0, int(center_y / cell_size)))
        cell_index = row * grid_size + column
        area = width * height
        if area <= occupied.get(cell_index, -1.0):
            continue
        occupied[cell_index] = area
        class_index = classes.index(label)
        target[cell_index, 0] = 1.0
        target[cell_index, 1 + class_index] = 1.0
        target[cell_index, 1 + len(classes) : 1 + len(classes) + BOX_FIELDS] = [
            (center_x / cell_size) - column,
            (center_y / cell_size) - row,
            width / image_size,
            height / image_size,
        ]
    return target


def build_training_arrays(manifest_path: Path, config: dict[str, Any], split: str = "train") -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    manifest = read_json(manifest_path)
    image_root = manifest_path.parent
    image_size = int(config["image_size"])
    grid_size = int(config["grid_size"])
    pool_size = int(config["pool_size"])
    classes = [str(value) for value in config["classes"]]
    records = [record for record in manifest["records"] if record["split"] == split]
    if not records:
        raise ValueError(f"No records for split {split}")
    features = np.stack(
        [extract_grid_features(image_root / record["image"], image_size, grid_size, pool_size) for record in records]
    )
    targets = np.stack([_grid_target(record, classes, image_size, grid_size) for record in records])
    return features, targets, records


def _forward(
    features: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    hidden_weights: np.ndarray | None = None,
    hidden_bias: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if hidden_weights is None or hidden_bias is None:
        return np.matmul(features, weights) + bias, None
    hidden_pre_activation = np.matmul(features, hidden_weights) + hidden_bias
    hidden = np.maximum(hidden_pre_activation, 0.0)
    return np.matmul(hidden, weights) + bias, hidden


def train_model(manifest_path: Path, config: dict[str, Any], output_dir: Path) -> Path:
    np.random.seed(int(config.get("seed", 1)))
    features, targets, records = build_training_arrays(manifest_path, config, "train")
    feature_count = features.shape[-1]
    class_count = len(config["classes"])
    output_size = OUTPUT_FIELDS + class_count + BOX_FIELDS
    hidden_size = int(config.get("hidden_size", 32))
    hidden_weights = (np.random.standard_normal((feature_count, hidden_size)).astype(np.float32) * 0.05)
    hidden_bias = np.zeros(hidden_size, dtype=np.float32)
    weights = (np.random.standard_normal((hidden_size, output_size)).astype(np.float32) * 0.05)
    bias = np.zeros(output_size, dtype=np.float32)
    learning_rate = float(config.get("learning_rate", 0.05))
    objectness_weight = float(config.get("objectness_weight", 1.0))
    class_weight = float(config.get("class_weight", 1.0))
    box_weight = float(config.get("box_weight", 1.0))
    losses: list[float] = []

    flat_features = features.reshape(-1, feature_count)
    flat_targets = targets.reshape(-1, output_size)
    positive_count = max(1, int(np.sum(flat_targets[:, 0])))
    for _epoch in range(int(config.get("epochs", 50))):
        logits, hidden = _forward(flat_features, weights, bias, hidden_weights, hidden_bias)
        objectness = sigmoid(logits[:, 0])
        object_target = flat_targets[:, 0]
        object_loss = -np.mean(
            object_target * np.log(np.clip(objectness, 1e-6, 1.0))
            + (1.0 - object_target) * np.log(np.clip(1.0 - objectness, 1e-6, 1.0))
        )
        positive = object_target > 0.5
        class_probabilities = softmax(logits[:, 1 : 1 + class_count])
        class_target = flat_targets[:, 1 : 1 + class_count]
        class_loss = -np.sum(class_target[positive] * np.log(np.clip(class_probabilities[positive], 1e-6, 1.0))) / positive_count
        box_values = sigmoid(logits[:, 1 + class_count :])
        box_target = flat_targets[:, 1 + class_count :]
        box_loss = np.mean((box_values[positive] - box_target[positive]) ** 2) if np.any(positive) else 0.0
        loss = objectness_weight * float(object_loss) + class_weight * float(class_loss) + box_weight * float(box_loss)
        losses.append(loss)

        gradient = np.zeros_like(logits)
        gradient[:, 0] = objectness_weight * (objectness - object_target) / len(flat_features)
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
        assert hidden is not None
        hidden_gradient = np.matmul(gradient, weights.T) * (hidden > 0.0)
        weights -= learning_rate * np.matmul(hidden.T, gradient)
        bias -= learning_rate * np.sum(gradient, axis=0)
        hidden_weights -= learning_rate * np.matmul(flat_features.T, hidden_gradient)
        hidden_bias -= learning_rate * np.sum(hidden_gradient, axis=0)

    output_dir.mkdir(parents=True, exist_ok=True)
    model = {
        "schemaVersion": "1.0",
        "model": str(config.get("model_name", "obscura-ui-grid-probe")),
        "modelVersion": str(config.get("model_version", "sanity-1")),
        "architecture": "grid-mlp-detector",
        "inputShape": [1, int(config["grid_size"]) ** 2, feature_count],
        "outputShape": [1, int(config["grid_size"]) ** 2, output_size],
        "classes": [str(value) for value in config["classes"]],
        "imageSize": int(config["image_size"]),
        "gridSize": int(config["grid_size"]),
        "poolSize": int(config["pool_size"]),
        "confidenceThreshold": float(config.get("confidence_threshold", 0.35)),
        "iouThreshold": float(config.get("iou_threshold", 0.5)),
        "hiddenWeights": hidden_weights.tolist(),
        "hiddenBias": hidden_bias.tolist(),
        "weights": weights.tolist(),
        "bias": bias.tolist(),
        "training": {
            "split": "train",
            "recordCount": len(records),
            "epochs": int(config.get("epochs", 50)),
            "finalLoss": losses[-1] if losses else None,
            "parameterCount": int(hidden_weights.size + hidden_bias.size + weights.size + bias.size),
            "source": str(config.get("source", "obscura-procedural-synthetic-sanity")),
        },
    }
    model_path = output_dir / "model.json"
    write_json(model_path, model)
    write_json(output_dir / "training-history.json", {"loss": losses})
    return model_path


def load_model(model_path: Path) -> dict[str, Any]:
    model = read_json(model_path)
    model["weights"] = np.asarray(model["weights"], dtype=np.float32)
    model["bias"] = np.asarray(model["bias"], dtype=np.float32)
    model["hiddenWeights"] = np.asarray(model["hiddenWeights"], dtype=np.float32)
    model["hiddenBias"] = np.asarray(model["hiddenBias"], dtype=np.float32)
    return model


def _nms(detections: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for candidate in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        if all(
            candidate["label"] != selected["label"]
            or intersection_over_union(candidate["bbox"], selected["bbox"]) < threshold
            for selected in kept
        ):
            kept.append(candidate)
    return kept


def decode_predictions(logits: np.ndarray, config_or_model: dict[str, Any]) -> list[dict[str, Any]]:
    classes = [str(value) for value in config_or_model["classes"]]
    image_size = int(config_or_model["imageSize"] if "imageSize" in config_or_model else config_or_model["image_size"])
    grid_size = int(config_or_model["gridSize"] if "gridSize" in config_or_model else config_or_model["grid_size"])
    confidence_threshold = float(config_or_model.get("confidenceThreshold", config_or_model.get("confidence_threshold", 0.35)))
    iou_threshold = float(config_or_model.get("iouThreshold", config_or_model.get("iou_threshold", 0.5)))
    cell_size = image_size / grid_size
    values = logits.reshape(grid_size * grid_size, -1)
    objectness = sigmoid(values[:, 0])
    probabilities = softmax(values[:, 1 : 1 + len(classes)])
    boxes = sigmoid(values[:, 1 + len(classes) :])
    detections: list[dict[str, Any]] = []
    for index, (object_score, class_probabilities, box_values) in enumerate(zip(objectness, probabilities, boxes)):
        class_index = int(np.argmax(class_probabilities))
        score = float(object_score * class_probabilities[class_index])
        if score < confidence_threshold:
            continue
        row, column = divmod(index, grid_size)
        center_x = (column + float(box_values[0])) * cell_size
        center_y = (row + float(box_values[1])) * cell_size
        width = float(box_values[2]) * image_size
        height = float(box_values[3]) * image_size
        x = max(0.0, min(float(image_size), center_x - width / 2))
        y = max(0.0, min(float(image_size), center_y - height / 2))
        width = max(0.0, min(float(image_size) - x, width))
        height = max(0.0, min(float(image_size) - y, height))
        detections.append({"label": classes[class_index], "confidence": score, "bbox": [x, y, width, height]})
    return _nms(detections, iou_threshold)


def predict_model(model: dict[str, Any], features: np.ndarray) -> list[list[dict[str, Any]]]:
    logits, _hidden = _forward(features, model["weights"], model["bias"], model["hiddenWeights"], model["hiddenBias"])
    return [decode_predictions(sample, model) for sample in logits]


def evaluate_model(model_path: Path, manifest_path: Path, config: dict[str, Any], split: str) -> dict[str, Any]:
    model = load_model(model_path)
    features, _targets, records = build_training_arrays(manifest_path, config, split)
    predictions = predict_model(model, features)
    iou_threshold = float(config.get("iou_threshold", 0.5))
    per_class: dict[str, dict[str, int]] = {
        label: {"truePositives": 0, "falsePositives": 0, "falseNegatives": 0} for label in config["classes"]
    }
    ious: list[float] = []
    confidences: list[float] = []
    scored_by_class: dict[str, list[tuple[float, bool]]] = {label: [] for label in config["classes"]}
    ground_truth_by_class: dict[str, int] = {label: 0 for label in config["classes"]}
    for record, record_predictions in zip(records, predictions):
        unmatched = list(record["objects"])
        for object_record in unmatched:
            if object_record["label"] in ground_truth_by_class:
                ground_truth_by_class[object_record["label"]] += 1
        for prediction in sorted(record_predictions, key=lambda item: item["confidence"], reverse=True):
            confidences.append(float(prediction["confidence"]))
            candidates = [
                (index, object_record, intersection_over_union(prediction["bbox"], object_record["bbox"]))
                for index, object_record in enumerate(unmatched)
                if object_record["label"] == prediction["label"]
            ]
            best = max(candidates, key=lambda item: item[2], default=None)
            if best and best[2] >= iou_threshold:
                _index, object_record, overlap = best
                per_class[prediction["label"]]["truePositives"] += 1
                unmatched.remove(object_record)
                ious.append(float(overlap))
                scored_by_class[prediction["label"]].append((float(prediction["confidence"]), True))
            else:
                per_class[prediction["label"]]["falsePositives"] += 1
                scored_by_class[prediction["label"]].append((float(prediction["confidence"]), False))
        for object_record in unmatched:
            if object_record["label"] in per_class:
                per_class[object_record["label"]]["falseNegatives"] += 1

    true_positives = sum(item["truePositives"] for item in per_class.values())
    false_positives = sum(item["falsePositives"] for item in per_class.values())
    false_negatives = sum(item["falseNegatives"] for item in per_class.values())
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    def average_precision(label: str) -> float:
        total_ground_truth = ground_truth_by_class[label]
        if total_ground_truth == 0:
            return 0.0
        true_positive_count = false_positive_count = 0
        points: list[tuple[float, float]] = [(0.0, 1.0)]
        for _confidence, is_true_positive in sorted(scored_by_class[label], key=lambda item: item[0], reverse=True):
            if is_true_positive:
                true_positive_count += 1
            else:
                false_positive_count += 1
            recall = true_positive_count / total_ground_truth
            precision = true_positive_count / max(1, true_positive_count + false_positive_count)
            points.append((recall, precision))
        area = 0.0
        best_precision = 0.0
        for recall, precision in reversed(points):
            best_precision = max(best_precision, precision)
            if recall > 0:
                previous_recall = max(0.0, recall - 1.0 / total_ground_truth)
                area += (recall - previous_recall) * best_precision
        return area

    per_class_ap = {label: average_precision(label) for label in config["classes"]}
    metrics = {
        "model": model["model"],
        "modelVersion": model["modelVersion"],
        "split": split,
        "records": len(records),
        "groundTruthObjects": sum(len(record["objects"]) for record in records),
        "detectionCount": sum(len(items) for items in predictions),
        "truePositives": true_positives,
        "falsePositives": false_positives,
        "falseNegatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "meanIoU": float(np.mean(ious)) if ious else 0.0,
        "map50": float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0,
        "averageConfidence": float(np.mean(confidences)) if confidences else 0.0,
        "perClass": {},
    }
    for label, counts in per_class.items():
        tp, fp, fn = counts["truePositives"], counts["falsePositives"], counts["falseNegatives"]
        class_precision = tp / (tp + fp) if tp + fp else 0.0
        class_recall = tp / (tp + fn) if tp + fn else 0.0
        metrics["perClass"][label] = {
            **counts,
            "precision": class_precision,
            "recall": class_recall,
            "f1": 2 * class_precision * class_recall / (class_precision + class_recall) if class_precision + class_recall else 0.0,
            "ap50": per_class_ap[label],
        }
    return metrics
