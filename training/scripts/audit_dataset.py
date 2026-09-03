"""Audit a normalized UI dataset without changing the source artifacts.

The audit is intentionally separate from preparation.  Invalid source boxes
remain visible in the report, while only validated boxes are eligible for
training.  No source screenshot text or URL is copied into the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.ui_detector.common import read_json, write_json
from training.ui_detector.dataset import map_source_label, validate_bbox


SPLITS = ("train", "val", "test")


def _clipped_intersection(bbox: Any, width: int, height: int) -> tuple[float, float, float, float] | None:
    """Return the visible intersection for a finite positive box, if any."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x, y, box_width, box_height = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return None
    if not all(value == value and abs(value) != float("inf") for value in (x, y, box_width, box_height)):
        return None
    if box_width <= 0 or box_height <= 0:
        return None
    left = max(0.0, x)
    top = max(0.0, y)
    right = min(float(width), x + box_width)
    bottom = min(float(height), y + box_height)
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def _percentages(counts: Counter[str] | dict[str, int]) -> dict[str, float]:
    total = sum(int(value) for value in counts.values())
    return {
        str(label): round((int(value) / total) * 100, 4) if total else 0.0
        for label, value in sorted(counts.items())
    }


def _safe_image_path(root: Path, image: str) -> Path:
    path = (root / image).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Image path escapes manifest directory: {image}")
    return path


def audit_manifest(manifest_path: Path, output_path: Path | None = None) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest must contain a non-empty records list")
    classes = [str(value) for value in manifest.get("classes", [])]
    if not classes:
        raise ValueError("Manifest must contain classes")

    root = manifest_path.parent.resolve()
    image_issues: Counter[str] = Counter()
    annotation_issues: Counter[str] = Counter()
    source_decisions: Counter[str] = Counter()
    source_class_counts: Counter[str] = Counter()
    accepted_class_counts: Counter[str] = Counter()
    mapped_sources: dict[str, set[str]] = defaultdict(set)
    unsupported_sources: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    split_domains: dict[str, set[str]] = {split: set() for split in SPLITS}
    split_class_counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    domain_image_counts: Counter[str] = Counter()
    domain_object_counts: Counter[str] = Counter()
    domain_class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    viewport_counts: Counter[str] = Counter()
    hashes: dict[str, str] = {}
    duplicate_groups: dict[str, list[str]] = defaultdict(list)
    missing_images: list[str] = []
    invalid_records: list[str] = []
    out_of_bounds_by_source: Counter[str] = Counter()
    out_of_bounds_clip_candidates = 0
    valid_image_count = 0
    valid_annotation_count = 0

    for record in records:
        if not isinstance(record, dict):
            annotation_issues["invalid_record"] += 1
            invalid_records.append("<non-object-record>")
            continue
        record_id = str(record.get("id", "<missing-id>"))
        split = str(record.get("split", "<missing-split>"))
        domain = str(record.get("domain", "unknown"))
        if split not in SPLITS:
            annotation_issues["unsupported_split"] += 1
        else:
            split_counts[split] += 1
            split_domains[split].add(domain)
        domain_image_counts[domain] += 1
        width, height = int(record.get("width", 0)), int(record.get("height", 0))
        if width <= 0 or height <= 0:
            image_issues["invalid_manifest_dimensions"] += 1
        viewport_counts[f"{width}x{height}"] += 1

        image_value = record.get("image")
        if not isinstance(image_value, str):
            image_issues["missing_image_path"] += 1
            missing_images.append(record_id)
        else:
            try:
                image_path = _safe_image_path(root, image_value)
                if not image_path.is_file():
                    raise FileNotFoundError(image_value)
                raw_bytes = image_path.read_bytes()
                digest = hashlib.sha256(raw_bytes).hexdigest()
                duplicate_groups[digest].append(record_id)
                if digest in hashes and hashes[digest] != record_id:
                    image_issues["duplicate_image"] += 1
                else:
                    hashes[digest] = record_id
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    actual_size = image.size
                if actual_size != (width, height):
                    image_issues["dimension_mismatch"] += 1
                else:
                    valid_image_count += 1
            except (OSError, ValueError) as error:
                reason = "invalid_image" if not isinstance(error, ValueError) else "unsafe_image_path"
                image_issues[reason] += 1
                missing_images.append(record_id)

        objects = record.get("objects")
        if not isinstance(objects, list):
            annotation_issues["missing_objects_list"] += 1
            objects = []
        for object_record in objects:
            if not isinstance(object_record, dict):
                annotation_issues["invalid_object"] += 1
                continue
            label = str(object_record.get("label", ""))
            if label not in classes:
                annotation_issues["unknown_obscura_class"] += 1
                continue
            bbox, issue = validate_bbox(object_record.get("bbox"), width, height)
            if issue:
                annotation_issues[issue] += 1
                continue
            valid_annotation_count += 1
            accepted_class_counts[label] += 1
            if split in split_class_counts:
                split_class_counts[split][label] += 1
            domain_object_counts[domain] += 1
            domain_class_counts[domain][label] += 1

        source_objects = record.get("sourceObjects")
        if not isinstance(source_objects, list):
            source_objects = []
        for source_object in source_objects:
            if not isinstance(source_object, dict):
                source_decisions["invalid_source_object"] += 1
                continue
            source_label = str(source_object.get("sourceLabel", "<missing-label>"))
            source_class_counts[source_label] += 1
            source_bbox = source_object.get("bbox")
            source_bbox_value, source_issue = validate_bbox(source_bbox, width, height)
            if source_issue == "out_of_bounds":
                source_decisions["out_of_bounds"] += 1
                out_of_bounds_by_source[source_label] += 1
                if _clipped_intersection(source_bbox, width, height) is not None:
                    out_of_bounds_clip_candidates += 1
                # Conservative pilot policy: retain the source annotation in
                # this audit trail but reject it from training.  The source
                # extends beyond the captured viewport, and clipping it would
                # synthesize a target without knowing whether the missing part
                # is meaningful UI or an annotation error.
                source_decisions["rejected_from_training_retained_for_audit"] += 1
                continue
            if source_issue:
                source_decisions[source_issue] += 1
                continue
            mapped_label = source_object.get("mappedLabel")
            mapped_label = str(mapped_label) if mapped_label is not None else map_source_label(source_label)
            if mapped_label in classes:
                mapped_sources[mapped_label].add(source_label)
                source_decisions["accepted_mapped_source_annotation"] += 1
            else:
                unsupported_sources[source_label] += 1
                source_decisions["unsupported_source_class_retained_for_audit"] += 1

    duplicate_groups = {digest: ids for digest, ids in duplicate_groups.items() if len(ids) > 1}
    split_leakage: dict[str, list[str]] = {}
    for first_index, first_split in enumerate(SPLITS):
        for second_split in SPLITS[first_index + 1 :]:
            overlap = sorted(split_domains[first_split] & split_domains[second_split])
            if overlap:
                split_leakage[f"{first_split}:{second_split}"] = overlap

    class_percentages = _percentages(accepted_class_counts)
    split_report = {}
    for split in SPLITS:
        split_report[split] = {
            "images": split_counts[split],
            "domains": len(split_domains[split]),
            "objects": sum(split_class_counts[split].values()),
            "classCounts": dict(sorted(split_class_counts[split].items())),
            "classPercentages": _percentages(split_class_counts[split]),
        }

    report: dict[str, Any] = {
        "schemaVersion": "1.0",
        "manifest": str(manifest_path),
        "source": manifest.get("source"),
        "license": manifest.get("license"),
        "coordinateSystem": manifest.get("coordinateSystem"),
        "classes": classes,
        "records": len(records),
        "images": {
            "filesFoundAndDimensionMatched": valid_image_count,
            "missingOrInvalidRecordIds": sorted(set(missing_images)),
            "issues": dict(sorted(image_issues.items())),
            "duplicateGroups": duplicate_groups,
            "acquisitionHistory": {},
        },
        "annotations": {
            "validatedTrainingObjects": valid_annotation_count,
            "issues": dict(sorted(annotation_issues.items())),
            "classCounts": dict(sorted(accepted_class_counts.items())),
            "classPercentages": class_percentages,
            "sourceClassCounts": dict(sorted(source_class_counts.items())),
            "sourceClassesMappedIntoObscura": {
                label: sorted(values) for label, values in sorted(mapped_sources.items())
            },
            "unsupportedSourceClasses": {
                label: count for label, count in sorted(unsupported_sources.items())
            },
        },
        "outOfBounds": {
            "total": source_decisions["out_of_bounds"],
            "clipped": 0,
            "corrected": 0,
            "rejectedFromTraining": source_decisions["rejected_from_training_retained_for_audit"],
            "retainedForAudit": source_decisions["rejected_from_training_retained_for_audit"],
            "positiveIntersectionCandidates": out_of_bounds_clip_candidates,
            "bySourceClass": dict(sorted(out_of_bounds_by_source.items())),
            "decision": "reject_from_training_retain_for_audit",
            "reason": "Source boxes extend beyond the captured viewport. The pilot does not synthesize clipped targets without trusted source geometry.",
        },
        "sourceDecisions": dict(sorted(source_decisions.items())),
        "splits": split_report,
        "splitLeakage": {
            "domainOverlap": split_leakage,
            "domainAware": not split_leakage,
            "note": "A domain is assigned to one split by stable_split; this report checks the resulting manifest for overlap.",
        },
        "domains": {
            "unique": len(domain_image_counts),
            "screenshotsPerDomain": dict(sorted(domain_image_counts.items())),
            "objectsPerDomain": dict(sorted(domain_object_counts.items())),
            "classCountsByDomain": {
                domain: dict(sorted(counts.items()))
                for domain, counts in sorted(domain_class_counts.items())
            },
            "topByScreenshots": [
                {"domain": domain, "images": count} for domain, count in domain_image_counts.most_common(25)
            ],
            "topByObjects": [
                {"domain": domain, "objects": count} for domain, count in domain_object_counts.most_common(25)
            ],
        },
        "viewports": dict(sorted(viewport_counts.items())),
        "policy": {
            "rawValuesIncluded": False,
            "sourceTextIncluded": False,
            "rawScreenshotsIncluded": False,
            "trainingUsesOnlyValidatedObjects": True,
        },
    }
    acquisition_report_path = manifest_path.with_name("dataset_report.json")
    if acquisition_report_path.is_file() and acquisition_report_path.resolve() != manifest_path.resolve():
        acquisition_report = read_json(acquisition_report_path)
        report["images"]["acquisitionHistory"] = {
            "report": str(acquisition_report_path),
            "duplicateImagesRemovedBeforeManifest": int(
                acquisition_report.get("qualityIssues", {}).get("duplicate_image", 0)
            ),
            "reportedQualityIssues": acquisition_report.get("qualityIssues", {}),
            "note": "The audit checks retained files; acquisition-time duplicates are preserved here from the acquisition report.",
        }
    if output_path is not None:
        write_json(output_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a normalized Obscura UI dataset.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_manifest(args.manifest.resolve(), args.output.resolve() if args.output else None)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
