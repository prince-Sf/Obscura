from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from training.ui_detector.yolox_pipeline import (
    _letterbox,
    build_class_aware_sampler,
    decode_yolox_output,
    evaluate_predictions,
)


CLASSES = ["button", "text_input"]


def test_yolox_letterbox_targets_use_the_input_pixel_contract(tmp_path: Path) -> None:
    Image.new("RGB", (333, 127), (30, 30, 30)).save(tmp_path / "screen.png")
    record = {
        "image": "screen.png",
        "objects": [{"label": "button", "bbox": [33, 12, 111, 40]}],
    }

    image, labels = _letterbox(record, tmp_path, 416, CLASSES)

    assert image.shape == (3, 416, 416)
    scale = min(416 / 333, 416 / 127)
    expected = np.array(
        [[0, (33 + 111 / 2) * scale, (12 + 40 / 2) * scale, 111 * scale, 40 * scale]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(labels, expected, rtol=0, atol=1e-5)


def test_yolox_decode_and_matching_use_same_input_pixel_contract() -> None:
    output = np.zeros((1, 2, 5 + len(CLASSES)), dtype=np.float32)
    output[0, 0, :4] = [100, 80, 40, 20]
    output[0, 0, 4:] = [0.9, 0.8, 0.1]
    output[0, 1, :4] = [260, 240, 30, 30]
    output[0, 1, 4:] = [0.8, 0.1, 0.9]

    predictions = decode_yolox_output(output, CLASSES, 0.5, 0.65, 416)
    metrics = evaluate_predictions(
        predictions,
        [np.array([[0, 100, 80, 40, 20], [1, 260, 240, 30, 30]], dtype=np.float32)],
        CLASSES,
    )

    assert len(predictions[0]) == 2
    assert metrics["truePositives"] == 2
    assert metrics["falsePositives"] == 0
    assert metrics["falseNegatives"] == 0


def test_yolox_nms_is_class_aware() -> None:
    output = np.zeros((1, 2, 5 + len(CLASSES)), dtype=np.float32)
    output[0, :, :4] = [[100, 80, 40, 20], [100, 80, 40, 20]]
    output[0, :, 4:] = [[0.9, 0.9, 0.1], [0.8, 0.1, 0.9]]

    predictions = decode_yolox_output(output, CLASSES, 0.5, 0.65, 416)

    # Overlapping boxes from different classes must both survive NMS.
    assert {item["label"] for item in predictions[0]} == {"button", "text_input"}


def test_class_aware_sampler_is_bounded_and_reports_natural_counts() -> None:
    class DummyDataset:
        classes = ["button", "radio", "text"]
        records = [
            {"objects": [{"label": "button"}, {"label": "text"}]},
            {"objects": [{"label": "radio"}, {"label": "text"}]},
            {"objects": [{"label": "text"}]},
        ]

        def __len__(self) -> int:
            return len(self.records)

    sampler, stats = build_class_aware_sampler(DummyDataset(), seed=7, cap_multiplier=3.0)

    assert sampler.num_samples == 3
    assert sampler.replacement is True
    assert stats["naturalObjectCounts"] == {"button": 1, "radio": 1, "text": 3}
    assert stats["classImageFrequency"] == {"button": 1, "radio": 1, "text": 3}
    assert stats["recordWeightStats"]["maximum"] <= stats["recordWeightStats"]["cap"]
