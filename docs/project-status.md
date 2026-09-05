# Obscura project status

## Current checkpoint

**Phase 5B diagnosis/calibration checkpoint — complete, but not
production-ready.**
The repository has a validated bounded ScreenParse pilot, explicit provenance
and data-quality reporting, and an executable YOLOX-Nano real-data multi-box
sanity experiment. The experiment is deliberately small (32/8/8 images) and
does not justify a 10K–50K training run yet.

## Completed foundations

- Phase 1: extension and FastAPI foundation.
- Phase 2: local DOM perception and privacy-safe `ScreenContext`.
- Phase 3: local screenshot capture and worker-based ONNX inference.
- Phase 4A: YOLOS-tiny generic-object baseline benchmark.
- Phase 4B: UI taxonomy, dataset/model research, and pipeline proof.
- Phase 5A pilot: bounded ScreenParse acquisition, mapping, validation,
  domain-aware splitting, YOLO conversion, and pilot export.
- Phase 5B sanity: pinned YOLOX 0.3.0 environment, real ScreenParse
  multi-box training, checked ONNX export, and Chrome WebGPU/WASM worker
  execution.

## Evidence checkpoint

The current ScreenParse pilot contains 253 unique screenshots from 253 domains,
split 182 train / 35 validation / 36 test, with 4,187 accepted mapped objects.
There are 305 invalid out-of-bounds source annotations and 3 duplicate image
hashes. All 305 invalid annotations are retained in the raw manifest and audit
report but excluded from training; none is silently dropped.

The ScreenParse Grid Probe has 4,111 parameters and a checked 16,851-byte ONNX
artifact. Its loss decreased, but train/validation/test AP50, precision,
recall, and F1 are all 0%. It remains a capacity/pipeline artifact because its
one-prediction-per-cell head is not a genuine dense multi-box detector.

The YOLOX-Nano sanity detector has 898,509 parameters and a 3,759,992-byte
ONNX artifact. On the held-out eight-image real subset it reached precision
4.79%, recall 19.25%, F1 7.67%, AP50 2.79%, and mAP50–95 1.21%, with 46 true
positives, 915 false positives, and 193 false negatives. It produced multiple
predictions on every test image, so the multi-box training/export contract is
working, but the quality and calibration are not sufficient for scale-up or
promotion. A no-retraining post-fix sweep reduced the false-positive rate with
stricter postprocessing, but its best F1 was only 14.08% (30 TP, 157 FP, 209
FN at confidence 0.07/NMS 0.30).

The sweep also found and fixed a one-pixel preprocessing contract mismatch:
the adapter and browser worker now use upstream YOLOX integer-truncated
resize dimensions instead of rounded dimensions. The historical sanity
metrics above remain recorded as the pre-fix training-run result; the
calibration report records the corrected evaluation path.

## Exact next phase

The next step is a deliberately small training experiment using the corrected
preprocessing contract, improved target/class coverage, and fresh qualitative
checks. Do not start the 10K–50K run from the current checkpoint. The
YOLOS-tiny baseline and all prior probe artifacts remain selectable for
comparison. The current YOLOX checkpoint is not a final detector.

Do not begin OCR, PII detection, redaction, cloud reasoning, provider
integration, or browser actions as part of Phase 5B.
