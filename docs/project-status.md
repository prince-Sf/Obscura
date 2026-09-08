# Obscura project status

## Current checkpoint

**Phase 5B controlled retraining checkpoint — complete, but not
production-ready.**
The repository has a validated bounded ScreenParse pilot, explicit provenance
and data-quality reporting, and an executable YOLOX-Nano real-data multi-box
training path. One controlled full-pilot retraining with bounded class-aware
sampling has now been completed; it does not justify a 10K–50K training run.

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

The controlled full-pilot retraining used the corrected preprocessing
contract, bounded class-aware sampling, and fresh qualitative checks. It
improved recall and F1, but did not suppress false positives enough for
scale-up. Do not start the 10K–50K run from either YOLOX checkpoint. The
YOLOS-tiny baseline and all prior probe artifacts remain selectable for
comparison.

## Controlled full-pilot retraining checkpoint

The experiment in `training/configs/phase5b-yolox-nano-full-pilot-sampling.yaml`
used all 182 train images and left the natural 35-image validation and
36-image held-out test splits unchanged. It used seed 7, YOLOX 0.3.0
YOLOX-Nano, 416×416 inputs, batch size 2, SGD (learning rate 0.001,
momentum 0.9, weight decay 0.0005), eight epochs, and no random image
augmentation. The training loader used record-level inverse-square-root
class-frequency weighting, capped at 3× the median record weight, with
replacement for 182 samples per epoch. Validation and test were not
resampled.

The best checkpoint was selected by validation `(mAP50, F1)` and was epoch 6.
On the same 36-image held-out split and calibrated confidence 0.07/NMS IoU
0.30, the prior checkpoint scored 18.69% F1 (118 TP, 536 FP, 491 FN), while
this run scored 23.52% F1 (167 TP, 644 FP, 442 FN). Precision rose from
18.04% to 20.59% and recall from 19.38% to 27.42%, but false positives
increased rather than being suppressed. Rare `text_input`, `checkbox`,
`radio`, `select`, and `container` classes remained at zero test true
positives. This is a measurable learning improvement, not a production
quality result, so the scale-up decision is **NO-GO**.

The candidate exported to a 3,759,992-byte ONNX artifact. `onnx.checker`,
ONNX Runtime CPU validation, and the PyTorch-vs-ONNX zero-input comparison
passed (maximum absolute difference 0.00201416). The artifact was kept in
the ignored experiment directory and was not copied over the browser's
current model.

The next smallest experiment should address the remaining label/domain and
calibration bottleneck—especially text/link/image confusion and rare-control
coverage—before any 10K–50K expansion. Do not launch that experiment or a
larger data run automatically.

## Uniform-sampling A/B control

The same full pilot was retrained with uniform record shuffling using
`training/configs/phase5b-yolox-nano-full-pilot-uniform-control.yaml`. Every
other control was held constant: seed 7, YOLOX-Nano 0.3.0, 416×416 inputs,
batch 2, eight epochs, SGD settings, fixed integer-truncated letterbox,
confidence 0.07/NMS IoU 0.30, and validation-based checkpoint selection.

The uniform held-out result was 25.87% F1, 25.65% precision, and 26.11%
recall from 620 predictions (159 TP, 461 FP, 450 FN). Against the class-aware
run, it reduced false positives by 183 and improved precision by 5.06 points
and F1 by 2.35 points, while recall fell by 1.31 points. It also reduced
`text`/`link`/`image` false positives from 561 to 333. No rare control class
produced a held-out true positive. The A/B result does not support
class-aware sampling as the preferred strategy and remains a NO-GO for
dataset scale-up because the detector still has broad localization and
taxonomy/class-separability problems.

The uniform candidate exported to a 3,759,992-byte ONNX artifact; checker and
ONNX Runtime CPU validation passed. It was not copied into the browser, and
no WebGPU/WASM packaging run was warranted under the quality gate.

Outside the controlled internal-round demo, do not begin OCR, generalized PII
detection, redaction, cloud reasoning, provider integration, or browser
actions as part of the detector-quality Phase 5B work.

## Controlled internal-round demo

The current five-day demo path is intentionally separate from detector-quality
claims. It uses the existing YOLOX-Nano worker for honest local visual
perception, then applies demo-scoped local DOM PII region detection and canvas
redaction on the controlled synthetic page. Only the resulting sanitized PNG,
the instruction, and bounded non-sensitive UI metadata are sent to the local
`/api/agent` route. The backend keeps `OPENAI_API_KEY` server-side, calls the
Responses API with a strict action schema, and returns only a bounded
`click`/`type`/`scroll`/`none` action for extension-side validation.

The live backend route has been verified with the configured environment key
using a tiny already-sanitized synthetic PNG; it returned a structured click
action for `update-profile`. Full popup-click verification remains dependent on
reloading the unpacked extension in Chrome because the browser-control surface
does not expose Chrome's internal extension toolbar page.
