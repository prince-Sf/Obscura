"""Run the first real-data compact detector pilot using the existing exporter."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.ui_detector.common import load_config, read_json, write_json
from training.ui_detector.export_onnx import export_onnx
from training.ui_detector.model import evaluate_model, train_model


def run(manifest_path: Path, config_path: Path, output_dir: Path, copy_to_extension: bool) -> dict:
    config = load_config(config_path)
    manifest = read_json(manifest_path)
    if [str(value) for value in manifest.get("classes", [])] != [str(value) for value in config["classes"]]:
        raise ValueError("Manifest classes and training config classes must match")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = train_model(manifest_path, config, output_dir / "model")
    metrics = {split: evaluate_model(model_path, manifest_path, config, split) for split in ("train", "val", "test")}
    onnx_path = export_onnx(model_path, output_dir / "onnx" / "obscura_screenparse_grid_probe.onnx")
    extension_path = ROOT / "extension" / "models" / "screenparse-grid-probe" / "onnx" / onnx_path.name
    if copy_to_extension:
        extension_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(onnx_path, extension_path)
        shutil.copyfile(onnx_path.with_suffix(".metadata.json"), extension_path.with_suffix(".metadata.json"))
    summary = {
        "model": config.get("model_name"),
        "modelVersion": config.get("model_version"),
        "architecture": "grid-mlp-detector",
        "manifest": str(manifest_path),
        "config": str(config_path),
        "classes": config["classes"],
        "training": {"epochs": config["epochs"], "hiddenSize": config["hidden_size"], "source": config["source"]},
        "metrics": metrics,
        "onnx": {"path": str(onnx_path), "sizeBytes": onnx_path.stat().st_size, "checked": True},
        "extensionArtifact": str(extension_path) if copy_to_extension else None,
    }
    write_json(output_dir / "experiment-summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export the first real ScreenParse compact detector pilot.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "training" / "configs" / "screenparse-grid-probe.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "training" / "artifacts" / "screenparse-grid-probe")
    parser.add_argument("--no-copy-to-extension", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.manifest.resolve(), args.config.resolve(), args.output.resolve(), not args.no_copy_to_extension), indent=2))


if __name__ == "__main__":
    main()
