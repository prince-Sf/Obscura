from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .ui_detector.common import load_config, read_json, write_json
from .ui_detector.export_onnx import export_onnx
from .ui_detector.generate_sanity_dataset import generate_dataset
from .ui_detector.model import evaluate_model, train_model
from .ui_detector.prepare_dataset import prepare_dataset


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "training" / "configs" / "ui-grid-probe.yaml"
TAXONOMY_PATH = ROOT / "training" / "taxonomy.json"


def run(output_dir: Path, count: int, copy_to_extension: bool) -> dict:
    config = load_config(CONFIG_PATH)
    taxonomy = read_json(TAXONOMY_PATH)
    raw_manifest = generate_dataset(output_dir, count)
    prepared_manifest = prepare_dataset(raw_manifest, output_dir / "prepared_manifest.json", [str(value) for value in taxonomy["classes"]])
    model_path = train_model(prepared_manifest, config, output_dir / "model")
    validation = evaluate_model(model_path, prepared_manifest, config, "val")
    test = evaluate_model(model_path, prepared_manifest, config, "test")
    onnx_path = export_onnx(model_path, output_dir / "onnx" / "ui_grid_probe.onnx")
    extension_path = ROOT / "extension" / "models" / "ui-grid-probe" / "onnx" / "ui_grid_probe.onnx"
    if copy_to_extension:
        extension_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(onnx_path, extension_path)
        shutil.copyfile(onnx_path.with_suffix(".metadata.json"), extension_path.with_suffix(".metadata.json"))
    summary = {
        "model": "obscura-ui-grid-probe",
        "modelVersion": "sanity-1",
        "source": "obscura-procedural-synthetic-sanity",
        "records": count,
        "validation": validation,
        "test": test,
        "onnx": {"path": str(onnx_path), "sizeBytes": onnx_path.stat().st_size, "checked": True},
        "extensionArtifact": str(extension_path) if copy_to_extension else None,
    }
    write_json(output_dir / "sanity-summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the small local UI detector sanity experiment.")
    parser.add_argument("--output", type=Path, default=ROOT / "training" / "artifacts" / "sanity")
    parser.add_argument("--count", type=int, default=36)
    parser.add_argument("--no-copy-to-extension", action="store_true")
    args = parser.parse_args()
    print(run(args.output.resolve(), args.count, not args.no_copy_to_extension))


if __name__ == "__main__":
    main()
