from __future__ import annotations

from pathlib import Path

import onnx

from training.ui_detector.common import load_config, read_json
from training.ui_detector.export_multibox_onnx import export_multibox_onnx
from training.ui_detector.generate_sanity_dataset import generate_dataset
from training.ui_detector.multibox import build_multibox_training_arrays, multibox_target, train_multibox_model
from training.ui_detector.prepare_dataset import prepare_dataset


ROOT = Path(__file__).resolve().parents[2]


def test_multibox_target_preserves_multiple_objects_per_image(tmp_path: Path) -> None:
    raw_manifest = generate_dataset(tmp_path, count=3)
    manifest = read_json(raw_manifest)
    config = load_config(ROOT / "training/configs/multibox-sanity.yaml")
    target = multibox_target(manifest["records"][0], config["classes"], 128, 8, 3)
    assert int(target[:, :, 0].sum()) >= 2


def test_multibox_sanity_trains_and_exports_checked_onnx(tmp_path: Path) -> None:
    config = load_config(ROOT / "training/configs/multibox-sanity.yaml")
    config["epochs"] = 3
    raw_manifest = generate_dataset(tmp_path, count=12)
    prepared_manifest = prepare_dataset(
        raw_manifest,
        tmp_path / "prepared_manifest.json",
        [str(value) for value in config["classes"]],
    )
    features, targets, _records = build_multibox_training_arrays(prepared_manifest, config, "train")
    assert features.shape[1:] == (64, 48)
    assert targets.shape[1:] == (64, 3, 15)

    model_path = train_multibox_model(prepared_manifest, config, tmp_path / "model")
    history = read_json(tmp_path / "model" / "training-history.json")
    assert history["loss"][-1] < history["loss"][0]
    onnx_path = export_multibox_onnx(model_path, tmp_path / "onnx" / "multibox.onnx")
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    assert [dimension.dim_value for dimension in model.graph.output[0].type.tensor_type.shape.dim] == [1, 64, 45]
