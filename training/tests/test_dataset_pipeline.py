from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from training.scripts.acquire_screenparse import select_rows
from training.scripts.prepare_yolo import prepare_yolo
from training.ui_detector.dataset import map_source_label, stable_split, validate_bbox


def test_screenparse_mapping_is_explicit_and_taxonomy_bounded() -> None:
    assert map_source_label("Button") == "button"
    assert map_source_label("Search Field") == "text_input"
    assert map_source_label("Navigation Bar") == "navigation"
    assert map_source_label("Rating Indicator") is None


def test_site_split_is_deterministic() -> None:
    assert stable_split("example.test") == stable_split("example.test")
    assert stable_split("example.test", seed=1) in {"train", "val", "test"}


def test_bounded_selection_round_robins_domains() -> None:
    rows = [
        {"row_idx": index, "row": {"url": f"https://{domain}/page-{index}"}}
        for index, domain in enumerate(["a.test", "a.test", "a.test", "b.test", "b.test", "c.test"])
    ]
    selected = select_rows(rows, max_records=4, max_per_domain=2)
    assert [item["row"]["url"] for item in selected] == [
        "https://a.test/page-0",
        "https://b.test/page-3",
        "https://c.test/page-5",
        "https://a.test/page-1",
    ]


def test_bbox_validation_rejects_bad_annotations() -> None:
    assert validate_bbox([10, 20, 30, 40], 100, 100) == ([10.0, 20.0, 30.0, 40.0], None)
    assert validate_bbox([90, 20, 30, 40], 100, 100)[1] == "out_of_bounds"
    assert validate_bbox([10, 20, 0, 40], 100, 100)[1] == "zero_area"


def test_yolo_conversion_writes_normalized_labels_without_source_text(tmp_path: Path) -> None:
    Image.new("RGB", (200, 100), (20, 20, 20)).save(tmp_path / "screen.png")
    manifest = {
        "schemaVersion": "1.0",
        "source": "test",
        "textFieldsOmitted": True,
        "classes": ["button"],
        "records": [{
            "id": "sample",
            "split": "train",
            "image": "screen.png",
            "width": 200,
            "height": 100,
            "objects": [{"id": "sample-1", "label": "button", "bbox": [20, 10, 80, 30]}],
        }],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = prepare_yolo(manifest_path, tmp_path / "yolo")
    assert report["objectCounts"]["button"] == 1
    label_text = (tmp_path / "yolo" / "labels" / "train" / "sample.txt").read_text(encoding="utf-8")
    assert label_text.startswith("0 0.3 0.25 0.4 0.3")
    assert "value" not in (tmp_path / "yolo" / "dataset.yaml").read_text(encoding="utf-8")
