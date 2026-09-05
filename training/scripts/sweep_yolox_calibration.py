"""Sweep YOLOX post-processing settings without retraining.

The script intentionally runs the saved checkpoint once, retains only the
derived model output in memory, and evaluates several confidence/NMS pairs.
It is a diagnosis tool for the bounded Phase 5B sanity checkpoint, not a
training entry point. Raw pixels are not serialized into the metrics JSON or
sent over the network. When requested, local ignored qualitative overlays are
written for visual review.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.ui_detector.common import load_config, read_json
from training.ui_detector.yolox_pipeline import (
    ScreenParseYoloXDataset,
    collate_yolox,
    decode_yolox_output,
    evaluate_predictions,
    save_qualitative_image,
)
from training.scripts.run_yolox_sanity import _load_checkpoint, _make_model


def _collect_outputs(model: Any, dataset: ScreenParseYoloXDataset, batch_size: int, torch_module: Any) -> tuple[list[np.ndarray], list[np.ndarray], list[dict[str, Any]]]:
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_yolox,
    )
    outputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    model.eval()
    with torch_module.no_grad():
        for images, labels, batch_records in loader:
            batch_output = model(images).detach().cpu().numpy()
            outputs.extend(np.asarray(sample, dtype=np.float32) for sample in batch_output)
            targets.extend(np.asarray(sample, dtype=np.float32) for sample in labels.numpy())
            records.extend(batch_records)
    return outputs, targets, records


def _evaluate_configuration(
    outputs: list[np.ndarray],
    targets: list[np.ndarray],
    classes: list[str],
    confidence_threshold: float,
    nms_threshold: float,
    image_size: int,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    predictions = [
        decode_yolox_output(
            output[np.newaxis, ...],
            classes,
            confidence_threshold,
            nms_threshold,
            image_size,
        )[0]
        for output in outputs
    ]
    metrics = evaluate_predictions(predictions, targets, classes, 0.5)
    metrics["confidenceThreshold"] = confidence_threshold
    metrics["nmsIoUThreshold"] = nms_threshold
    return metrics, predictions


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    config = load_config(args.config.resolve())
    classes = [str(value) for value in read_json(ROOT / "training" / "taxonomy.json")["classes"]]
    manifest_path = args.manifest.resolve()
    checkpoint_path = args.checkpoint.resolve()
    dataset = ScreenParseYoloXDataset(
        manifest_path,
        args.split,
        classes,
        int(config["image_size"]),
    )
    model, _exp = _make_model(classes, int(config["image_size"]))
    load_info = _load_checkpoint(model, checkpoint_path)
    outputs, targets, records = _collect_outputs(model, dataset, int(config["batch_size"]), torch)

    configurations: list[dict[str, Any]] = []
    prediction_sets: dict[str, list[list[dict[str, Any]]]] = {}
    for nms_threshold in args.nms_thresholds:
        for confidence_threshold in args.confidences:
            metrics, predictions = _evaluate_configuration(
                outputs,
                targets,
                classes,
                float(confidence_threshold),
                float(nms_threshold),
                int(config["image_size"]),
            )
            key = f"conf-{float(confidence_threshold):.3f}-nms-{float(nms_threshold):.2f}"
            configurations.append(metrics)
            prediction_sets[key] = predictions

    configurations.sort(key=lambda item: (float(item["nmsIoUThreshold"]), float(item["confidenceThreshold"])))
    best = max(configurations, key=lambda item: (float(item["f1"]), float(item["precision"]), float(item["recall"])))
    best_key = f"conf-{float(best['confidenceThreshold']):.3f}-nms-{float(best['nmsIoUThreshold']):.2f}"
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    qualitative_paths: list[str] = []
    best_predictions = prediction_sets[best_key]
    for index, (record, predictions) in enumerate(zip(records[: args.qualitative_images], best_predictions[: args.qualitative_images])):
        path = output_dir / "qualitative" / f"{index + 1:02d}-{str(record.get('domain', 'screen'))}.png"
        save_qualitative_image(record, predictions, dataset.image_root, path, int(config["image_size"]))
        qualitative_paths.append(str(path))

    result = {
        "schemaVersion": "phase5b-yolox-calibration-1",
        "purpose": "post-processing diagnosis for the saved YOLOX-Nano Phase 5B sanity checkpoint; no retraining",
        "model": "yolox-nano-screenparse",
        "checkpoint": str(checkpoint_path),
        "checkpointLoad": load_info,
        "dataset": {
            "manifest": str(manifest_path),
            "split": args.split,
            "images": len(dataset),
            "classes": classes,
            "imageSize": int(config["image_size"]),
        },
        "sweep": {
            "confidenceThresholds": [float(value) for value in args.confidences],
            "nmsIoUThresholds": [float(value) for value in args.nms_thresholds],
            "iouMatchThreshold": 0.5,
            "coordinateContract": "decoded YOLOX boxes and targets are compared in top-left-origin 416x416 input pixels; predictions are class-wise NMS filtered",
        },
        "configurations": configurations,
        "bestByF1": {
            "confidenceThreshold": float(best["confidenceThreshold"]),
            "nmsIoUThreshold": float(best["nmsIoUThreshold"]),
            "metrics": best,
        },
        "qualitative": {
            "paths": qualitative_paths,
            "groundTruthAndPredictionBoxes": True,
        },
        "privacy": {
            "rawScreenshotsUploaded": False,
            "rawScreenshotsLogged": False,
            "rawScreenshotsSerialized": False,
            "localQualitativeOverlaysWritten": bool(qualitative_paths),
            "networkRequestsAdded": False,
        },
    }
    output_path = output_dir / "calibration-sweep.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep saved YOLOX predictions across confidence/NMS settings.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "training/artifacts/phase5b-yolox-nano-sanity/subset_manifest.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "training/artifacts/phase5b-yolox-nano-sanity/checkpoints/best.pth")
    parser.add_argument("--config", type=Path, default=ROOT / "training/configs/phase5b-yolox-nano-sanity.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "training/artifacts/phase5b-yolox-calibration")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--confidences", type=float, nargs="+", default=(0.01, 0.03, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50))
    parser.add_argument("--nms-thresholds", type=float, nargs="+", default=(0.45, 0.65, 0.80))
    parser.add_argument("--qualitative-images", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
