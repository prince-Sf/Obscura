"""Run the small true multi-box detector contract sanity experiment."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from training.ui_detector.common import load_config, read_json, write_json
from training.ui_detector.export_multibox_onnx import export_multibox_onnx
from training.ui_detector.generate_sanity_dataset import generate_dataset
from training.ui_detector.multibox import evaluate_multibox_model, train_multibox_model
from training.ui_detector.prepare_dataset import prepare_dataset


ROOT = Path(__file__).resolve().parents[2]


def run(output_dir: Path, count: int, copy_to_extension: bool) -> dict:
    config_path = ROOT / "training" / "configs" / "multibox-sanity.yaml"
    config = load_config(config_path)
    taxonomy = read_json(ROOT / "training" / "taxonomy.json")
    raw_manifest = generate_dataset(output_dir, count)
    prepared_manifest = prepare_dataset(
        raw_manifest,
        output_dir / "prepared_manifest.json",
        [str(value) for value in taxonomy["classes"]],
    )
    model_path = train_multibox_model(prepared_manifest, config, output_dir / "model")
    metrics = {
        split: evaluate_multibox_model(model_path, prepared_manifest, config, split)
        for split in ("train", "val", "test")
    }
    onnx_path = export_multibox_onnx(model_path, output_dir / "onnx" / "obscura_multibox_sanity.onnx")
    extension_path = ROOT / "extension" / "models" / "multibox-sanity" / "onnx" / onnx_path.name
    if copy_to_extension:
        extension_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(onnx_path, extension_path)
        shutil.copyfile(onnx_path.with_suffix(".metadata.json"), extension_path.with_suffix(".metadata.json"))
    summary = {
        "model": config["model_name"],
        "modelVersion": config["model_version"],
        "architecture": "shared-grid-multibox-mlp",
        "purpose": "multi-box training/checkpoint/ONNX/browser contract sanity only",
        "manifest": str(prepared_manifest),
        "config": str(config_path),
        "classes": config["classes"],
        "slotsPerCell": config["slots_per_cell"],
        "training": {
            "epochs": config["epochs"],
            "recordCount": count,
            "source": config["source"],
        },
        "metrics": metrics,
        "onnx": {"path": str(onnx_path), "sizeBytes": onnx_path.stat().st_size, "checked": True},
        "extensionArtifact": str(extension_path) if copy_to_extension else None,
    }
    write_json(output_dir / "experiment-summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small true multi-box detector sanity experiment.")
    parser.add_argument("--output", type=Path, default=ROOT / "training" / "artifacts" / "multibox-sanity")
    parser.add_argument("--count", type=int, default=18)
    parser.add_argument("--no-copy-to-extension", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output.resolve(), args.count, not args.no_copy_to_extension), indent=2))


if __name__ == "__main__":
    main()
