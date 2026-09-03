# Obscura Phase 4A benchmark corpus

This is a controlled, synthetic screenshot corpus for comparing spatial
perception models on browser-like interfaces. It contains no real personal,
financial, authentication, or customer data.

`annotations.json` uses stable `data-benchmark-id` selectors as ground truth.
The browser benchmark resolves each selector to a viewport-relative CSS-pixel
box at the fixed 1280×900 viewport before calculating IoU, precision, recall,
and F1. This avoids hardcoding coordinates that would drift when a fixture's
copy or layout is adjusted. The paired PNGs under `screenshots/` are captured
from the same controlled pages at that viewport.

The current catalog intentionally separates models that are actually
browser-ready from UI-specific checkpoints that still require conversion,
tiling, or a native Ultralytics runtime. No candidate is treated as
browser-compatible without evidence.
