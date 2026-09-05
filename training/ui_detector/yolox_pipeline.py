"""Small, reproducible YOLOX-Nano training and evaluation helpers.

The module deliberately uses the official YOLOX model and loss implementation
at runtime.  It only owns the ScreenParse manifest adapter, bounded subset
selection, metrics, and qualitative rendering needed for the first real-data
sanity run.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw


def select_records(records: list[dict[str, Any]], count: int, classes: list[str]) -> list[dict[str, Any]]:
    """Select a deterministic, domain-diverse subset with rare-class coverage.

    The audited pilot already assigns each domain to one split.  This selector
    preserves that invariant and prefers records containing classes that are
    currently underrepresented, while retaining object-dense pages for the
    multi-box sanity objective.
    """

    if count >= len(records):
        return sorted(records, key=lambda item: (str(item.get("domain", "")), str(item.get("image", ""))))
    frequencies = Counter(
        str(object_record.get("label", ""))
        for record in records
        for object_record in record.get("objects", [])
        if str(object_record.get("label", "")) in classes
    )
    remaining = list(records)
    selected: list[dict[str, Any]] = []
    selected_counts: Counter[str] = Counter()
    while remaining and len(selected) < count:
        def score(record: dict[str, Any]) -> tuple[float, int, str]:
            labels = {str(item.get("label", "")) for item in record.get("objects", [])}
            coverage = sum(
                1.0 / ((1.0 + frequencies.get(label, 0)) * (1.0 + selected_counts.get(label, 0)))
                for label in labels
                if label in classes
            )
            density = min(len(record.get("objects", [])), 60) / 600.0
            return coverage + density, len(record.get("objects", [])), str(record.get("domain", ""))

        candidate = max(remaining, key=score)
        remaining.remove(candidate)
        selected.append(candidate)
        for object_record in candidate.get("objects", []):
            label = str(object_record.get("label", ""))
            if label in classes:
                selected_counts[label] += 1
    return sorted(selected, key=lambda item: (str(item.get("domain", "")), str(item.get("image", ""))))


def write_sanity_manifest(
    source_manifest_path: Path,
    output_path: Path,
    classes: list[str],
    counts: dict[str, int],
) -> Path:
    import json

    source = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    selection: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        candidates = [record for record in source["records"] if record.get("split") == split]
        selected = select_records(candidates, int(counts[split]), classes)
        records.extend(selected)
        selection[split] = {
            "requested": int(counts[split]),
            "selected": len(selected),
            "domains": [str(record.get("domain", "")) for record in selected],
        }
    manifest = {
        "schemaVersion": "phase5b-yolox-sanity-1",
        "sourceManifest": str(source_manifest_path),
        "classes": classes,
        "selection": {
            "strategy": "deterministic rare-class-aware density selection within pre-split domains",
            "splits": selection,
        },
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output_path


def _letterbox(record: dict[str, Any], image_root: Path, image_size: int, classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    image_path = image_root / str(record["image"])
    with Image.open(image_path) as source_image:
        rgb_image = source_image.convert("RGB")
        source_width, source_height = rgb_image.size
        scale = min(image_size / max(1, source_width), image_size / max(1, source_height))
        # Match the pinned YOLOX preproc implementation, which uses int()
        # truncation for resized dimensions. Keeping this identical to the
        # browser worker avoids a one-pixel train/eval geometry drift.
        resized_width = max(1, int(source_width * scale))
        resized_height = max(1, int(source_height * scale))
        resized = rgb_image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
        # Official YOLOX uses OpenCV BGR tensors padded with 114.
        canvas = np.full((image_size, image_size, 3), 114, dtype=np.uint8)
        canvas[:resized_height, :resized_width] = np.asarray(resized, dtype=np.uint8)[:, :, ::-1]

    targets: list[list[float]] = []
    class_to_index = {label: index for index, label in enumerate(classes)}
    for object_record in record.get("objects", []):
        label = str(object_record.get("label", ""))
        if label not in class_to_index:
            continue
        x, y, width, height = [float(value) for value in object_record["bbox"]]
        if width <= 0 or height <= 0:
            continue
        targets.append([
            float(class_to_index[label]),
            (x + width / 2) * scale,
            (y + height / 2) * scale,
            width * scale,
            height * scale,
        ])
    return np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32), np.asarray(targets, dtype=np.float32).reshape(-1, 5)


class ScreenParseYoloXDataset:
    def __init__(self, manifest_path: Path, split: str, classes: list[str], image_size: int) -> None:
        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_manifest = manifest.get("sourceManifest")
        self.image_root = Path(source_manifest).parent if source_manifest else manifest_path.parent
        self.classes = classes
        self.image_size = image_size
        self.records = [record for record in manifest["records"] if record.get("split") == split]
        if not self.records:
            raise ValueError(f"No records for split {split}")
        self.max_labels = max(1, max(len(record.get("objects", [])) for record in self.records))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        image, labels = _letterbox(self.records[index], self.image_root, self.image_size, self.classes)
        padded = np.zeros((self.max_labels, 5), dtype=np.float32)
        if labels.size:
            padded[: min(self.max_labels, len(labels))] = labels[: self.max_labels]
        return image, padded, self.records[index]


def build_class_aware_sampler(
    dataset: ScreenParseYoloXDataset,
    seed: int,
    cap_multiplier: float = 3.0,
) -> tuple[Any, dict[str, Any]]:
    """Build a bounded, record-level sampler for the training split.

    A record is sampled according to the inverse square root of the number of
    records containing each of its classes. This gives rare controls more
    opportunities without applying extreme inverse-frequency weights to every
    image. The cap is relative to the median record weight, and sampling is
    with replacement for exactly one dataset-length epoch. The sampler is
    intentionally independent of validation and test datasets.
    """

    import torch
    from torch.utils.data import WeightedRandomSampler

    if not dataset.records:
        raise ValueError("Cannot build a sampler for an empty dataset")
    if cap_multiplier <= 0:
        raise ValueError("cap_multiplier must be positive")

    class_image_frequency: Counter[str] = Counter()
    record_labels: list[set[str]] = []
    natural_object_counts: Counter[str] = Counter()
    for record in dataset.records:
        labels = {
            str(object_record.get("label", ""))
            for object_record in record.get("objects", [])
            if str(object_record.get("label", "")) in dataset.classes
        }
        record_labels.append(labels)
        for label in labels:
            class_image_frequency[label] += 1
        for object_record in record.get("objects", []):
            label = str(object_record.get("label", ""))
            if label in dataset.classes:
                natural_object_counts[label] += 1

    inverse_sqrt_frequency = {
        label: 1.0 / float(np.sqrt(max(1, class_image_frequency[label])))
        for label in dataset.classes
        if class_image_frequency[label] > 0
    }
    raw_weights = np.asarray(
        [
            float(np.mean([inverse_sqrt_frequency[label] for label in labels]))
            if labels
            else 1.0
            for labels in record_labels
        ],
        dtype=np.float64,
    )
    median_weight = float(np.median(raw_weights))
    cap_weight = median_weight * float(cap_multiplier)
    clipped_weights = np.minimum(raw_weights, cap_weight)
    probabilities = clipped_weights / max(float(clipped_weights.sum()), 1e-12)
    expected_object_counts = {
        label: float(
            len(dataset)
            * sum(
                probability * sum(
                    1
                    for object_record in record.get("objects", [])
                    if str(object_record.get("label", "")) == label
                )
                for probability, record in zip(probabilities, dataset.records)
            )
        )
        for label in dataset.classes
    }
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(clipped_weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(int(seed)),
    )
    stats = {
        "strategy": "record-level inverse-square-root class-frequency weighting",
        "seed": int(seed),
        "replacement": True,
        "samplesPerEpoch": len(dataset),
        "capMultiplier": float(cap_multiplier),
        "classImageFrequency": {label: int(class_image_frequency.get(label, 0)) for label in dataset.classes},
        "naturalObjectCounts": {label: int(natural_object_counts.get(label, 0)) for label in dataset.classes},
        "expectedSampledObjectCounts": expected_object_counts,
        "recordWeightStats": {
            "minimum": float(clipped_weights.min()),
            "maximum": float(clipped_weights.max()),
            "medianBeforeCap": median_weight,
            "cap": cap_weight,
        },
    }
    return sampler, stats


def collate_yolox(batch: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]]):
    import torch

    images, labels, records = zip(*batch)
    return torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(labels)), list(records)


def box_iou(first: Iterable[float], second: Iterable[float]) -> float:
    first_values = list(first)
    second_values = list(second)
    left = max(first_values[0], second_values[0])
    top = max(first_values[1], second_values[1])
    right = min(first_values[2], second_values[2])
    bottom = min(first_values[3], second_values[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first_values[2] - first_values[0]) * max(0.0, first_values[3] - first_values[1])
    second_area = max(0.0, second_values[2] - second_values[0]) * max(0.0, second_values[3] - second_values[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _nms(predictions: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for candidate in sorted(predictions, key=lambda item: float(item["confidence"]), reverse=True):
        if all(
            candidate["classId"] != item["classId"] or box_iou(candidate["box"], item["box"]) < threshold
            for item in selected
        ):
            selected.append(candidate)
    return selected


def decode_yolox_output(output: np.ndarray, classes: list[str], confidence_threshold: float, nms_threshold: float, image_size: int) -> list[list[dict[str, Any]]]:
    if output.ndim != 3 or output.shape[2] != 5 + len(classes):
        raise ValueError(f"Unexpected YOLOX output shape: {output.shape}")
    batches: list[list[dict[str, Any]]] = []
    for sample in output:
        predictions: list[dict[str, Any]] = []
        for row in sample:
            objectness = float(row[4])
            class_id = int(np.argmax(row[5:]))
            confidence = objectness * float(row[5 + class_id])
            if confidence < confidence_threshold:
                continue
            center_x, center_y, width, height = [float(value) for value in row[:4]]
            left = max(0.0, min(float(image_size), center_x - width / 2))
            top = max(0.0, min(float(image_size), center_y - height / 2))
            right = max(left, min(float(image_size), center_x + width / 2))
            bottom = max(top, min(float(image_size), center_y + height / 2))
            predictions.append({
                "classId": class_id,
                "label": classes[class_id],
                "confidence": confidence,
                "box": [left, top, right, bottom],
            })
        batches.append(_nms(predictions, nms_threshold))
    return batches


def _targets_to_boxes(targets: np.ndarray) -> list[dict[str, Any]]:
    ground_truth: list[dict[str, Any]] = []
    for row in targets:
        width = float(row[3])
        height = float(row[4])
        if width <= 0 or height <= 0:
            continue
        ground_truth.append({
            "classId": int(row[0]),
            "box": [float(row[1] - width / 2), float(row[2] - height / 2), float(row[1] + width / 2), float(row[2] + height / 2)],
        })
    return ground_truth


def _average_precision(scored: list[tuple[float, bool]], ground_truth_count: int) -> float:
    if ground_truth_count <= 0:
        return 0.0
    true_positive = 0
    false_positive = 0
    recalls = [0.0]
    precisions = [1.0]
    for confidence, is_true_positive in sorted(scored, key=lambda item: item[0], reverse=True):
        _ = confidence
        if is_true_positive:
            true_positive += 1
        else:
            false_positive += 1
        recalls.append(true_positive / ground_truth_count)
        precisions.append(true_positive / max(1, true_positive + false_positive))
    recalls.append(1.0)
    precisions.append(0.0)
    for index in range(len(precisions) - 2, -1, -1):
        precisions[index] = max(precisions[index], precisions[index + 1])
    return float(sum(
        (recalls[index + 1] - recalls[index]) * precisions[index + 1]
        for index in range(len(recalls) - 1)
    ))


def evaluate_predictions(
    predictions_by_image: list[list[dict[str, Any]]],
    targets_by_image: list[np.ndarray],
    classes: list[str],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    per_class: dict[int, dict[str, int]] = {
        index: {"truePositives": 0, "falsePositives": 0, "falseNegatives": 0, "groundTruth": 0}
        for index in range(len(classes))
    }
    scored_by_class: dict[int, list[tuple[float, bool]]] = {index: [] for index in range(len(classes))}
    matched_ious: list[float] = []
    detection_count = 0
    image_prediction_counts: list[int] = []

    for predictions, target_array in zip(predictions_by_image, targets_by_image):
        ground_truth = _targets_to_boxes(target_array)
        unmatched = list(range(len(ground_truth)))
        for item in ground_truth:
            per_class[item["classId"]]["groundTruth"] += 1
        image_prediction_counts.append(len(predictions))
        detection_count += len(predictions)
        for prediction in sorted(predictions, key=lambda item: float(item["confidence"]), reverse=True):
            class_id = int(prediction["classId"])
            candidates = [
                (index, box_iou(prediction["box"], ground_truth[index]["box"]))
                for index in unmatched
                if ground_truth[index]["classId"] == class_id
            ]
            best = max(candidates, key=lambda item: item[1], default=None)
            if best is not None and best[1] >= iou_threshold:
                per_class[class_id]["truePositives"] += 1
                scored_by_class[class_id].append((float(prediction["confidence"]), True))
                unmatched.remove(best[0])
                matched_ious.append(best[1])
            else:
                per_class[class_id]["falsePositives"] += 1
                scored_by_class[class_id].append((float(prediction["confidence"]), False))
        for index in unmatched:
            per_class[ground_truth[index]["classId"]]["falseNegatives"] += 1

    true_positive = sum(item["truePositives"] for item in per_class.values())
    false_positive = sum(item["falsePositives"] for item in per_class.values())
    false_negative = sum(item["falseNegatives"] for item in per_class.values())
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    per_class_result: dict[str, Any] = {}
    for class_id, counts in per_class.items():
        class_precision = counts["truePositives"] / max(1, counts["truePositives"] + counts["falsePositives"])
        class_recall = counts["truePositives"] / max(1, counts["truePositives"] + counts["falseNegatives"])
        ap50 = _average_precision(scored_by_class[class_id], counts["groundTruth"])
        ap_values = []
        for threshold in np.arange(0.5, 1.0, 0.05):
            # Re-run the class matching at each IoU threshold for mAP50-95.
            threshold_score: list[tuple[float, bool]] = []
            for predictions, target_array in zip(predictions_by_image, targets_by_image):
                ground_truth = _targets_to_boxes(target_array)
                unmatched = [index for index, item in enumerate(ground_truth) if item["classId"] == class_id]
                for prediction in sorted(
                    [item for item in predictions if int(item["classId"]) == class_id],
                    key=lambda item: float(item["confidence"]),
                    reverse=True,
                ):
                    candidates = [(index, box_iou(prediction["box"], ground_truth[index]["box"])) for index in unmatched]
                    best = max(candidates, key=lambda item: item[1], default=None)
                    if best is not None and best[1] >= float(threshold):
                        threshold_score.append((float(prediction["confidence"]), True))
                        unmatched.remove(best[0])
                    else:
                        threshold_score.append((float(prediction["confidence"]), False))
            ap_values.append(_average_precision(threshold_score, counts["groundTruth"]))
        per_class_result[classes[class_id]] = {
            **counts,
            "precision": class_precision,
            "recall": class_recall,
            "f1": 2 * class_precision * class_recall / max(1e-12, class_precision + class_recall),
            "ap50": ap50,
            "ap50_95": float(np.mean(ap_values)) if ap_values else 0.0,
        }
    classes_with_truth = [item for item in per_class_result.values() if item["groundTruth"] > 0]
    return {
        "images": len(predictions_by_image),
        "groundTruthObjects": sum(item["groundTruth"] for item in per_class.values()),
        "detectionCount": detection_count,
        "imagesWithMultiplePredictions": sum(count > 1 for count in image_prediction_counts),
        "maxPredictionsPerImage": max(image_prediction_counts, default=0),
        "truePositives": true_positive,
        "falsePositives": false_positive,
        "falseNegatives": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "meanIoU": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "map50": float(np.mean([item["ap50"] for item in classes_with_truth])) if classes_with_truth else 0.0,
        "map50_95": float(np.mean([item["ap50_95"] for item in classes_with_truth])) if classes_with_truth else 0.0,
        "perClass": per_class_result,
    }


def save_qualitative_image(
    record: dict[str, Any],
    predictions: list[dict[str, Any]],
    image_root: Path,
    output_path: Path,
    image_size: int,
) -> None:
    with Image.open(image_root / str(record["image"])) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    source_width, source_height = image.size
    scale = min(image_size / max(1, source_width), image_size / max(1, source_height))
    for object_record in record.get("objects", []):
        x, y, width, height = [float(value) for value in object_record["bbox"]]
        draw.rectangle((x, y, x + width, y + height), outline=(80, 190, 120), width=2)
        draw.text((x + 2, y + 2), f"GT {object_record['label']}", fill=(80, 190, 120))
    for prediction in predictions:
        left, top, right, bottom = [float(value) / scale for value in prediction["box"]]
        draw.rectangle((left, top, right, bottom), outline=(230, 100, 90), width=2)
        draw.text((left + 2, top + 14), f"P {prediction['label']} {prediction['confidence']:.2f}", fill=(230, 100, 90))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG")
