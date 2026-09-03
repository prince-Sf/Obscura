"""Convert a validated Obscura manifest into YOLO detection format."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.ui_detector.common import read_json, write_json
from training.ui_detector.dataset import validate_bbox


def prepare_yolo(manifest_path: Path, output_dir: Path) -> dict:
    manifest = read_json(manifest_path)
    classes = [str(value) for value in manifest.get("classes", [])]
    if not classes:
        raise ValueError("Manifest has no classes")
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest has no records")
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0, "test": 0}
    object_counts = {label: 0 for label in classes}
    for record in records:
        split = str(record["split"])
        if split not in counts:
            raise ValueError(f"Unsupported split {split}")
        source_image = manifest_path.parent / str(record["image"])
        if not source_image.is_file():
            raise ValueError(f"Missing image {source_image}")
        image_dir = output_dir / "images" / split
        label_dir = output_dir / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        destination_name = f"{record['id']}{source_image.suffix.lower() or '.jpg'}"
        destination_image = image_dir / destination_name
        shutil.copyfile(source_image, destination_image)
        label_lines: list[str] = []
        width, height = int(record["width"]), int(record["height"])
        for object_record in record.get("objects", []):
            label = str(object_record["label"])
            if label not in classes:
                raise ValueError(f"Unknown class {label}")
            bbox, issue = validate_bbox(object_record["bbox"], width, height)
            if issue or bbox is None:
                raise ValueError(f"Invalid {issue} box in {record['id']}")
            x, y, box_width, box_height = bbox
            class_id = classes.index(label)
            label_lines.append(" ".join(str(value) for value in (
                class_id,
                (x + box_width / 2) / width,
                (y + box_height / 2) / height,
                box_width / width,
                box_height / height,
            )))
            object_counts[label] += 1
        (label_dir / f"{Path(destination_name).stem}.txt").write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        counts[split] += 1
    data_yaml = output_dir / "dataset.yaml"
    yaml_lines = [f"path: {output_dir.as_posix()}", "train: images/train", "val: images/val", "test: images/test", f"nc: {len(classes)}", "names:"]
    yaml_lines.extend(f"  {index}: {label}" for index, label in enumerate(classes))
    data_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    report = {"schemaVersion": "1.0", "manifest": str(manifest_path), "output": str(output_dir), "classes": classes, "splitCounts": counts, "objectCounts": object_counts}
    write_json(output_dir / "yolo_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_yolo(args.manifest.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
