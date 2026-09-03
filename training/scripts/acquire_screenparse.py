"""Acquire a bounded, site-aware ScreenParse development subset.

This is deliberately a small, resumable pilot downloader.  ScreenParse is a
large parquet corpus; use `--max-records` explicitly before scaling beyond the
default 256-image pilot.  The API returns signed image URLs, boxes, and labels,
so a full dataset download is unnecessary for the initial experiment.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.ui_detector.common import write_json
from training.ui_detector.dataset import map_source_label, source_domain, stable_split, summarize_records, validate_bbox

DATASET_NAME = "docling-project/screenparse"
DATASET_CARD = "https://huggingface.co/datasets/docling-project/screenparse"
DATASET_API = "https://datasets-server.huggingface.co/rows"
LICENSE = "CC-BY-4.0"
DATASET_REVISION = "default/train at retrieval; immutable revision was not supplied by the rows API request"
DATASET_CARD_SNAPSHOT = "2026-09-02"
SOURCE_CLASS_COUNT = 55
OBSCURA_CLASSES = ["button", "text_input", "checkbox", "radio", "select", "link", "image", "navigation", "text", "container"]


def fetch_rows(offset: int) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode({"dataset": DATASET_NAME, "config": "default", "split": "train", "offset": offset, "length": 100})
    request = urllib.request.Request(f"{DATASET_API}?{query}", headers={"User-Agent": "Obscura-Phase5A/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("ScreenParse API response did not contain rows")
    return [row for row in rows if isinstance(row, dict) and isinstance(row.get("row"), dict)]


def download_image(record: dict[str, Any], image_dir: Path) -> tuple[dict[str, Any], str | None]:
    row = record["row"]
    source_id = str(row.get("id", f"row-{record.get('row_idx', 'unknown')}"))
    # Include the row index so two source records with the same page id cannot
    # race on the same path; duplicate content is removed only after download.
    safe_id = f"{record.get('row_idx', 'unknown')}-{re.sub(r'[^A-Za-z0-9._-]+', '-', source_id)[:100]}"
    image_url = row.get("image", {}).get("src") if isinstance(row.get("image"), dict) else None
    if not isinstance(image_url, str) or not image_url.startswith("https://"):
        return {}, "missing_image_url"
    image_path = image_dir / f"{safe_id}.jpg"
    request = urllib.request.Request(image_url, headers={"User-Agent": "Obscura-Phase5A/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            image_bytes = response.read()
        digest = hashlib.sha256(image_bytes).hexdigest()
        image_path.write_bytes(image_bytes)
        with Image.open(image_path) as image:
            image.verify()
            actual_width, actual_height = image.size
        if int(row.get("width", 0)) != actual_width or int(row.get("height", 0)) != actual_height:
            image_path.unlink(missing_ok=True)
            return {}, "dimension_mismatch"
        aspect_ratio = actual_width / max(1, actual_height)
        if aspect_ratio < 0.25 or aspect_ratio > 5.0:
            image_path.unlink(missing_ok=True)
            return {}, "extreme_aspect_ratio"
    except Exception as error:  # noqa: BLE001 - downloader reports a safe reason, not a URL or payload.
        image_path.unlink(missing_ok=True)
        return {}, type(error).__name__
    return {
        "path": image_path,
        "sha256": digest,
        "width": actual_width,
        "height": actual_height,
    }, None


def convert_row(record: dict[str, Any], downloaded: dict[str, Any], seed: int) -> tuple[dict[str, Any] | None, Counter[str], Counter[str]]:
    row = record["row"]
    width = int(row.get("width", downloaded["width"]))
    height = int(row.get("height", downloaded["height"]))
    source_labels = row.get("labels") if isinstance(row.get("labels"), list) else []
    source_boxes = row.get("bboxes") if isinstance(row.get("bboxes"), list) else []
    source_interactable = row.get("interactable") if isinstance(row.get("interactable"), list) else []
    source_objects: list[dict[str, Any]] = []
    objects: list[dict[str, Any]] = []
    ignored = Counter()
    quality = Counter()
    for index, source_label in enumerate(source_labels):
        label = str(source_label)
        source_bbox = source_boxes[index] if index < len(source_boxes) else None
        bbox, issue = validate_bbox(source_bbox, width, height)
        if issue:
            quality[issue] += 1
            source_objects.append({"sourceLabel": label, "bbox": source_bbox, "mappedLabel": None, "ignoredReason": issue})
            continue
        mapped_label = map_source_label(label)
        if mapped_label is None:
            ignored[f"unsupported:{label}"] += 1
        source_objects.append({
            "sourceLabel": label,
            "bbox": bbox,
            "mappedLabel": mapped_label,
            "interactable": bool(source_interactable[index]) if index < len(source_interactable) else None,
            **({"ignoredReason": "unsupported_source_class"} if mapped_label is None else {}),
        })
        if mapped_label is not None:
            objects.append({"id": f"{row.get('id', 'screenparse')}-{index:03d}", "label": mapped_label, "bbox": bbox})
    if not objects:
        ignored["record_without_supported_objects"] += 1
    url = str(row.get("url", ""))
    return {
        "id": str(row.get("id", record.get("row_idx"))),
        "sourceRowIndex": int(record.get("row_idx", -1)),
        "source": "screenparse-v2",
        "domain": source_domain(url),
        "split": stable_split(source_domain(url), seed),
        "image": str(downloaded["path"].name),
        "width": width,
        "height": height,
        "objects": objects,
        # Safe annotation audit trail: labels/boxes only, never the source texts.
        "sourceObjects": source_objects,
        "sourceObjectCount": len(source_labels),
        "sourceUrlPresent": bool(url),
    }, ignored, quality


def select_rows(candidates: list[dict[str, Any]], max_records: int, max_per_domain: int) -> list[dict[str, Any]]:
    """Select rows round-robin by domain to avoid a few sites dominating a subset."""
    if max_per_domain <= 0:
        raise ValueError("--max-per-domain must be positive")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in candidates:
        payload = row.get("row", {})
        url = str(payload.get("url", "")) if isinstance(payload, dict) else ""
        grouped.setdefault(source_domain(url), []).append(row)
    for rows in grouped.values():
        rows.sort(key=lambda item: int(item.get("row_idx", 0)))
    selected: list[dict[str, Any]] = []
    for round_index in range(max_per_domain):
        for domain in sorted(grouped):
            rows = grouped[domain]
            if round_index < len(rows):
                selected.append(rows[round_index])
                if len(selected) >= max_records:
                    return selected
    return selected


def acquire(output_dir: Path, max_records: int, offset: int, workers: int, seed: int, max_per_domain: int) -> dict[str, Any]:
    if max_records <= 0:
        raise ValueError("--max-records must be positive")
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    next_offset = offset
    while len(candidates) < max_records:
        rows = fetch_rows(next_offset)
        if not rows:
            break
        candidates.extend(rows)
        next_offset += len(rows)
        if len(rows) < 100:
            break

    quality = Counter()
    downloaded: list[tuple[dict[str, Any], dict[str, Any]]] = []
    selected_candidates = select_rows(candidates, max_records, max_per_domain)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, 8))) as executor:
        futures = {executor.submit(download_image, row, image_dir): row for row in selected_candidates}
        for future in concurrent.futures.as_completed(futures):
            downloaded_info, issue = future.result()
            if issue:
                quality[f"download:{issue}"] += 1
                continue
            downloaded.append((futures[future], downloaded_info))
    downloaded.sort(key=lambda item: int(item[0].get("row_idx", 0)))

    records: list[dict[str, Any]] = []
    ignored = Counter()
    hashes: dict[str, str] = {}
    for row_record, image_info in downloaded:
        converted, row_ignored, row_quality = convert_row(row_record, image_info, seed)
        ignored.update(row_ignored)
        quality.update(row_quality)
        if converted is None:
            continue
        digest = image_info["sha256"]
        if digest in hashes:
            quality["duplicate_image"] += 1
            Path(image_info["path"]).unlink(missing_ok=True)
            continue
        hashes[digest] = converted["id"]
        converted["image"] = str(Path(image_info["path"]).relative_to(output_dir)).replace("\\", "/")
        records.append(converted)

    summary = summarize_records(records, ignored, quality)
    summary.update({
        "dataset": DATASET_NAME,
        "datasetVersion": f"screenparse-v2-card-snapshot-{DATASET_CARD_SNAPSHOT}",
        "datasetRevision": DATASET_REVISION,
        "sourceClassCount": SOURCE_CLASS_COUNT,
        "requestedRecords": max_records,
        "selectedCandidates": len(selected_candidates),
        "selection": "deterministic domain round-robin",
        "maxPerDomain": max_per_domain,
        "requestedOffset": offset,
        "splitSeed": seed,
        "apiRowsVisited": len(candidates),
        "downloadedRecords": len(records),
        "license": LICENSE,
        "retrievedAt": datetime.now(timezone.utc).isoformat(),
        "datasetCard": DATASET_CARD,
        "annotationPolicy": "validated in image-relative pixels; invalid boxes retained in sourceObjects/audit and excluded from training",
        "mappingVersion": "SOURCE_TO_OBSCURA in training/ui_detector/dataset.py",
    })
    raw_manifest = {
        "schemaVersion": "2.0",
        "source": DATASET_NAME,
        "license": LICENSE,
        "datasetVersion": summary["datasetVersion"],
        "datasetRevision": DATASET_REVISION,
        "datasetCardSnapshot": DATASET_CARD_SNAPSHOT,
        "classes": OBSCURA_CLASSES,
        "coordinateSystem": "image-relative pixels with origin at top-left",
        "selection": {
            "strategy": "deterministic domain round-robin",
            "maxRecords": max_records,
            "offset": offset,
            "maxPerDomain": max_per_domain,
        },
        "textFieldsOmitted": True,
        "records": records,
    }
    write_json(output_dir / "raw_manifest.json", raw_manifest)
    write_json(output_dir / "dataset_report.json", summary)
    write_json(output_dir / "LICENSE-RECORD.json", {
        "dataset": DATASET_NAME,
        "license": LICENSE,
        "datasetRevision": DATASET_REVISION,
        "source": DATASET_CARD,
        "datasetCardSnapshot": DATASET_CARD_SNAPSHOT,
        "accessMethod": "Hugging Face datasets-server first-rows plus signed image assets",
        "selection": {
            "maxRecords": max_records,
            "offset": offset,
            "maxPerDomain": max_per_domain,
            "strategy": "deterministic domain round-robin",
        },
        "retrievedAt": summary["retrievedAt"],
        "scope": f"bounded pilot: {len(records)} downloaded records",
        "reviewNotes": [
            "ScreenParse is a web screenshot corpus, but source screenshots may contain incidental third-party page content.",
            "The project stores no source text fields in its manifests; perform an additional legal/content review before redistribution or public training release.",
        ],
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire a bounded ScreenParse development subset.")
    parser.add_argument("--output", type=Path, default=ROOT / "training" / "datasets" / "screenparse" / "dev")
    parser.add_argument("--max-records", type=int, default=256)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--max-per-domain", type=int, default=5)
    args = parser.parse_args()
    summary = acquire(args.output.resolve(), args.max_records, args.offset, args.workers, args.seed, args.max_per_domain)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
