from __future__ import annotations

import argparse
from pathlib import Path

from .common import read_json, write_json


ALIASES = {"input": "text_input", "textbox": "text_input", "text-box": "text_input"}


def prepare_dataset(input_path: Path, output_path: Path, classes: list[str]) -> Path:
    raw = read_json(input_path)
    records = raw.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest must contain a non-empty records list")
    root = input_path.parent
    prepared_records = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each record must be an object")
        image = record.get("image")
        if not isinstance(image, str) or not (root / image).is_file():
            raise ValueError(f"Missing image for record {record.get('id')}")
        objects = record.get("objects")
        if not isinstance(objects, list):
            raise ValueError(f"Record {record.get('id')} has no objects list")
        normalized_objects = []
        width = int(record["width"])
        height = int(record["height"])
        for object_record in objects:
            label = ALIASES.get(str(object_record["label"]).lower(), str(object_record["label"]).lower())
            if label not in classes:
                raise ValueError(f"Unknown class {label}")
            bbox = [float(value) for value in object_record["bbox"]]
            if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
                raise ValueError(f"Invalid box in record {record.get('id')}")
            if bbox[0] < 0 or bbox[1] < 0 or bbox[0] + bbox[2] > width or bbox[1] + bbox[3] > height:
                raise ValueError(f"Out-of-bounds box in record {record.get('id')}")
            normalized_objects.append({"id": str(object_record["id"]), "label": label, "bbox": bbox})
        split = str(record["split"])
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split {split}")
        prepared_records.append({
            "id": str(record["id"]),
            "sourceRowIndex": int(record.get("sourceRowIndex", -1)),
            "source": str(record.get("source", raw.get("source", "unknown"))),
            "domain": str(record.get("domain", "unknown")),
            "split": split,
            "image": image,
            "width": width,
            "height": height,
            "objects": normalized_objects,
            "sourceObjectCount": int(record.get("sourceObjectCount", len(normalized_objects))),
            "sourceObjects": record.get("sourceObjects", []),
        })

    split_counts = {split: sum(record["split"] == split for record in prepared_records) for split in ("train", "val", "test")}
    if any(value == 0 for value in split_counts.values()):
        raise ValueError(f"Every split needs at least one record: {split_counts}")
    prepared = {
        "schemaVersion": "1.0",
        "source": raw.get("source", "unknown"),
        "license": raw.get("license"),
        "datasetRevision": raw.get("datasetRevision"),
        "datasetCardSnapshot": raw.get("datasetCardSnapshot"),
        "selection": raw.get("selection"),
        "textFieldsOmitted": bool(raw.get("textFieldsOmitted", False)),
        "coordinateSystem": raw.get("coordinateSystem", "image-relative pixels"),
        "classes": classes,
        "splitCounts": split_counts,
        "records": prepared_records,
    }
    write_json(output_path, prepared)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    args = parser.parse_args()
    taxonomy = read_json(args.classes)
    classes = taxonomy.get("classes")
    if not isinstance(classes, list):
        raise ValueError("Taxonomy must contain classes")
    print(prepare_dataset(args.input, args.output, [str(value) for value in classes]))


if __name__ == "__main__":
    main()
