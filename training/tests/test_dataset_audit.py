from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from training.scripts.audit_dataset import audit_manifest


def test_audit_accounts_for_out_of_bounds_and_duplicate_images(tmp_path: Path) -> None:
    image_path = tmp_path / "screen.png"
    Image.new("RGB", (100, 80), (40, 50, 45)).save(image_path)
    manifest = {
        "schemaVersion": "2.0",
        "source": "test",
        "license": "synthetic",
        "classes": ["button"],
        "records": [
            {
                "id": "one",
                "domain": "one.test",
                "split": "train",
                "image": "screen.png",
                "width": 100,
                "height": 80,
                "objects": [{"id": "one-1", "label": "button", "bbox": [10, 10, 20, 20]}],
                "sourceObjects": [
                    {"sourceLabel": "Button", "bbox": [90, 10, 20, 20], "mappedLabel": "button"}
                ],
            },
            {
                "id": "two",
                "domain": "two.test",
                "split": "val",
                "image": "screen.png",
                "width": 100,
                "height": 80,
                "objects": [{"id": "two-1", "label": "button", "bbox": [30, 10, 20, 20]}],
                "sourceObjects": [{"sourceLabel": "Button", "bbox": [30, 10, 20, 20], "mappedLabel": "button"}],
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = audit_manifest(manifest_path)

    assert report["images"]["filesFoundAndDimensionMatched"] == 2
    assert report["images"]["issues"]["duplicate_image"] == 1
    assert report["outOfBounds"]["total"] == 1
    assert report["outOfBounds"]["rejectedFromTraining"] == 1
    assert report["outOfBounds"]["retainedForAudit"] == 1
    assert report["outOfBounds"]["positiveIntersectionCandidates"] == 1
    assert report["annotations"]["classCounts"] == {"button": 2}
    assert report["splitLeakage"]["domainAware"] is True
