"""Shared dataset validation and source-to-Obscura label mapping.

The browser detector has a deliberately small taxonomy.  This module keeps
the mapping explicit so that unsupported source labels are reported rather
than silently discarded.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any
from urllib.parse import urlparse


SOURCE_TO_OBSCURA: dict[str, str] = {
    # ScreenParse / WebUI-style controls.
    "button": "button",
    "utility button": "button",
    "primary button": "button",
    "secondary button": "button",
    "submit button": "button",
    "text input": "text_input",
    "input": "text_input",
    "textbox": "text_input",
    "search field": "text_input",
    "search bar": "text_input",
    "password field": "text_input",
    "checkbox": "checkbox",
    "check box": "checkbox",
    "radio": "radio",
    "radiobox": "radio",
    "radio button": "radio",
    "select": "select",
    "select box": "select",
    "dropdown": "select",
    "link": "link",
    "image": "image",
    "photo": "image",
    "logo": "image",
    "avatar": "image",
    "icon": "image",
    "app icon": "image",
    "heading": "text",
    "title": "text",
    "text": "text",
    "paragraph": "text",
    "label": "text",
    "badge": "text",
    "navigation": "navigation",
    "navigation bar": "navigation",
    "nav bar": "navigation",
    "menu": "navigation",
    "menu bar": "navigation",
    "sidebar": "navigation",
    "side bar": "navigation",
    "tab": "navigation",
    "tab bar": "navigation",
    "breadcrumb": "navigation",
    "pagination": "navigation",
    "container": "container",
    "card": "container",
    "form": "container",
    "modal": "container",
    "dialog": "container",
    "popup": "container",
    "list": "container",
    "list item": "container",
    "table": "container",
    "table row": "container",
    "toolbar": "container",
    "window": "container",
}


def normalize_source_label(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip().lower().replace("_", " ").replace("-", " "))


def map_source_label(label: str) -> str | None:
    return SOURCE_TO_OBSCURA.get(normalize_source_label(label))


def source_domain(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "unknown").lower().removeprefix("www.")
    return host or "unknown"


def stable_split(domain: str, seed: int = 20260902) -> str:
    """Assign an entire site to one split, avoiding same-site leakage."""
    digest = hashlib.sha256(f"{seed}:{domain}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def validate_bbox(bbox: Any, width: int, height: int) -> tuple[list[float] | None, str | None]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None, "invalid_shape"
    try:
        x, y, box_width, box_height = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return None, "non_numeric"
    if not all(value == value and abs(value) != float("inf") for value in (x, y, box_width, box_height)):
        return None, "non_finite"
    if box_width <= 0 or box_height <= 0:
        return None, "zero_area"
    if x < 0 or y < 0 or x + box_width > width or y + box_height > height:
        return None, "out_of_bounds"
    return [x, y, box_width, box_height], None


def summarize_records(records: list[dict[str, Any]], ignored: Counter[str], quality: Counter[str]) -> dict[str, Any]:
    class_counts: Counter[str] = Counter()
    source_class_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    width_counts: Counter[int] = Counter()
    height_counts: Counter[int] = Counter()
    viewport_sizes: set[tuple[int, int]] = set()
    domains_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for record in records:
        split_counts[str(record["split"])] += 1
        domains_by_split.setdefault(str(record["split"]), set()).add(str(record.get("domain", "unknown")))
        width_counts[int(record["width"])] += 1
        height_counts[int(record["height"])] += 1
        viewport_sizes.add((int(record["width"]), int(record["height"])))
        for object_record in record.get("objects", []):
            class_counts[str(object_record["label"])] += 1
        for object_record in record.get("sourceObjects", []):
            source_class_counts[str(object_record["sourceLabel"])] += 1
    return {
        "records": len(records),
        "splitCounts": dict(sorted(split_counts.items())),
        "uniqueDomains": len(set().union(*domains_by_split.values())),
        "domainsBySplit": {split: len(domains) for split, domains in sorted(domains_by_split.items())},
        "classCounts": dict(sorted(class_counts.items())),
        "sourceClassCounts": dict(sorted(source_class_counts.items())),
        "ignoredAnnotationsByReason": dict(sorted(ignored.items())),
        "qualityIssues": dict(sorted(quality.items())),
        "uniqueViewportSizes": len(viewport_sizes),
        "topViewportWidths": width_counts.most_common(10),
        "topViewportHeights": height_counts.most_common(10),
    }
