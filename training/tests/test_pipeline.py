from __future__ import annotations

import json
from pathlib import Path

import onnx

from training.ui_detector.common import load_config
from training.ui_detector.export_onnx import export_onnx
from training.ui_detector.generate_sanity_dataset import generate_dataset
from training.ui_detector.model import evaluate_model, load_model, train_model
from training.ui_detector.prepare_dataset import prepare_dataset


ROOT = Path(__file__).resolve().parents[2]


def test_sanity_pipeline_trains_evaluates_and_exports_onnx(tmp_path: Path) -> None:
    config = load_config(ROOT / "training/configs/ui-grid-probe.yaml")
    config["epochs"] = 3
    raw_manifest = generate_dataset(tmp_path, count=12)
    prepared_manifest = prepare_dataset(
        raw_manifest,
        tmp_path / "prepared_manifest.json",
        [str(value) for value in config["classes"]],
    )
    model_path = train_model(prepared_manifest, config, tmp_path / "model")
    metrics = evaluate_model(model_path, prepared_manifest, config, "test")
    onnx_path = export_onnx(model_path, tmp_path / "onnx" / "ui_grid_probe.onnx")

    model = load_model(model_path)
    assert model["inputShape"] == [1, 64, 48]
    assert model["outputShape"] == [1, 64, 15]
    assert model["training"]["parameterCount"] > 0
    assert metrics["records"] > 0
    assert onnx_path.stat().st_size > 0
    onnx.checker.check_model(onnx_path)


def test_prepared_manifest_contains_only_annotation_metadata(tmp_path: Path) -> None:
    raw_manifest = generate_dataset(tmp_path, count=6)
    prepared_path = prepare_dataset(
        raw_manifest,
        tmp_path / "prepared_manifest.json",
        ["button", "text_input", "checkbox", "radio", "select", "link", "image", "navigation", "text", "container"],
    )
    text = prepared_path.read_text(encoding="utf-8")
    assert "password" not in text.lower()
    assert '"value"' not in text
    json.loads(text)
