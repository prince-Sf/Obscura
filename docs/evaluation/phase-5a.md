# Phase 5A evaluation record

## Scope

Phase 5A evaluates data acquisition and the first real-data training/export
pilot. It does not add OCR, privacy redaction, LLM calls, backend transport,
or browser actions.

## Dataset

The primary source is [ScreenParse v2](https://huggingface.co/datasets/docling-project/screenparse/blob/main/README.md),
whose current card reports CC-BY-4.0, 1,447,100 web screenshots, 25,575,213
annotations, and 55 source classes. The bounded pilot requested 256 API rows,
visited 300 offset-aware rows, retained 253 unique valid images, and stored
29.7 MB of images plus YOLO labels. The site-aware split is 182 train, 35
validation, and 36 test records. It contains 4,187 mapped objects. The report
records 305 out-of-bounds annotations and three duplicate image hashes.

The pilot is desktop/web oriented: 1440×900 and 1920×1080 are the most common
viewports, with 1366×768, 1280×800, 1024×768, and 768×1024 also present. It is
not a substitute for a 10K–50K reviewed training subset; it is the bounded
acquisition/training checkpoint required before scaling.

## Training and export

The existing dependency-light grid detector was trained for 120 epochs with
4,111 parameters, ten Obscura classes, 128×128 resize, 8×8 grid, and 4×4 RGB
pooling. Loss fell from 3.4535 to 2.4234. The output was checked with the ONNX
checker and copied to `extension/models/screenparse-grid-probe/onnx/`.

| Split | Images | Objects | Precision | Recall | F1 | AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 182 | 2,999 | 0% | 0% | 0% | 0% |
| Validation | 35 | 579 | 0% | 0% | 0% | 0% |
| Held-out test | 36 | 609 | 0% | 0% | 0% | 0% |

The zero result is genuine and is not hidden by threshold tuning. The one-box
per grid-cell head is too capacity-limited for dense web pages and is not
promoted.

## Browser benchmark

The new local ONNX artifact was selected in the same development benchmark
worker and exercised against the existing ten synthetic screenshots:

| Backend | Pages | Warm inference | Average total | Init | UI F1 | DOM/vision overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WebGPU | 10 | ~9 ms | ~170 ms | ~1,408 ms | 0% | 0/92 |
| WASM | 1 | ~31 ms | ~991 ms | ~935 ms | 0% | 0/16 |

The real-data pilot does load and run locally. Its benchmark score is zero
because it was not trained on the synthetic fixture layout and, more
importantly, its architecture is not yet adequate for dense detection.

## Decision

Keep YOLOS-tiny as the generic runtime baseline and keep both grid artifacts as
pipeline tests. Do not promote the ScreenParse grid pilot. Phase 5B should
scale the reviewed web data and train a real compact multi-box detector (for
example a small YOLO-family model) with explicit per-class AP50/mAP and the
same browser benchmark.
