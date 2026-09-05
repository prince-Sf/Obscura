# Obscura Phase 5A/5B model results

## Current evidence

| Candidate | Data | Size | WebGPU | WASM | Held-out UI result |
| --- | --- | ---: | ---: | ---: | --- |
| YOLOS-tiny q4 baseline | Generic COCO model | 7.81 MB | ~1,153 ms warm | Previous probe exceeded 65 s | 0% precision/recall/F1 on 81 synthetic UI objects |
| Obscura UI Grid Probe | 36 procedural images; 24/6/6 split | 8,658 bytes | ~7 ms warm; ~1,226 ms init | ~24 ms; ~917 ms init | 1.20% validation F1; 0% test F1 |
| Obscura ScreenParse Grid Probe | 253 real web images; 182/35/36 site-aware split | 16,851 bytes | 9 ms warm inference; 170 ms average total; 1,408 ms init | 31 ms inference; 991 ms total; 935 ms init (one-page probe) | 0% train/val/test precision, recall, F1 and AP50 at IoU 0.50 |
| YOLOX-Nano ScreenParse sanity | 32/8/8 real ScreenParse images; 32/8/8 domain-disjoint subset | 3.76 MB | ~38 ms warm; ~2,075 ms init; 293 ms average total | 187 ms inference; 1,048 ms init; 1,267 ms total (one-page probe) | Held-out real test F1 7.67%; AP50 2.79%; mAP50–95 1.21% |

The ScreenParse pilot has 4,111 parameters and a checked 16,851-byte ONNX
export. Training loss decreased from 3.4535 to 2.4234. Its 253 images contain
4,187 mapped objects; link, text, image, and button dominate the distribution,
while rare controls remain underrepresented.

The real-data result is a failed first capacity experiment, not a claim that
ScreenParse or the taxonomy cannot work. The grid head emits at most one
prediction per grid cell and is not appropriate for dense pages. It remains a
useful export/browser contract test.

In-browser, the candidate loaded from the packaged ONNX artifact in the
existing worker. On the ten-page synthetic benchmark it produced 320
detections against 81 annotated objects, 0% precision/recall/F1, and 0/81
ground-truth matches. DOM/vision overlap was 0/92 at IoU 0.50. These are
synthetic runtime/regression results, not held-out real-web quality metrics.

The existing ten-page corpus is held out from real-data training and remains
the synthetic regression set. Its score must not be reported as real-web
generalization. Full browser benchmark and DOM/vision comparison details are
in [`phase-4b.md`](phase-4b.md); the selection decision is in
[`../model-selection/phase-4b.md`](../model-selection/phase-4b.md).

## Phase 5A hardening checkpoint

The pilot audit found 253/253 retained images with matching dimensions, no
duplicate files among retained records, 4,187 valid mapped objects, and no
domain overlap across the 182/35/36 train/validation/test split. Acquisition
history records three duplicate images removed before the retained manifest.
The 305 out-of-bounds source annotations are all retained for audit and
rejected from training; none is clipped or silently discarded.

The first multi-box preparation run used a three-slot-per-cell head. It
decreased training loss from 3.2347 to 2.7907 over 24 epochs and exported a
checked 24,699-byte ONNX model with output shape `[1,64,45]`. Its low detection
metrics are recorded as a sanity limitation, not a UI quality result. The
next real experiment must replace this pooled-RGB sanity head with a genuine
compact detector while retaining the YOLOS and grid artifacts as baselines.

## Phase 5B YOLOX-Nano sanity result

The exact candidate is the official [YOLOX v0.3.0 release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.3.0),
using its `yolox-nano` experiment definition and Apache-2.0 upstream code.
The ten-class Obscura variant has 898,509 parameters. The run is reproducible
with seed 7, batch size 2, 416×416 inputs, and eight epochs; exact Python
package versions are recorded in `training/requirements-yolox-p5b.txt`.

### Real ScreenParse evaluation

| Split | Images | Domains | GT | Predictions | TP | FP | FN | Precision | Recall | F1 | AP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 32 | 32 | 1,214 | 4,434 | 467 | 3,967 | 747 | 10.53% | 38.47% | 16.54% | 12.50% | 5.35% |
| Validation | 8 | 8 | 230 | 1,047 | 60 | 987 | 170 | 5.73% | 26.09% | 9.40% | 4.22% | 1.11% |
| Held-out test | 8 | 8 | 239 | 961 | 46 | 915 | 193 | 4.79% | 19.25% | 7.67% | 2.79% | 1.21% |

The model produced more than one prediction on every test image, and the
training loss fell from 9.3452 to 5.6494. The real held-out result is still
poor: only `button`, `link`, `image`, and `text` generated any true positives;
the rare form-control classes generated none, and the detector overproduced
boxes heavily. This is evidence that the conventional multi-box path works,
not evidence that the detector is ready for a large run.

Per-class held-out F1 was: button 1.90%, link 7.69%, image 10.61%, navigation
7.14%, text 7.03%; text_input, checkbox, radio, select, and container were
0%. The full per-class record is in the ignored experiment summary generated
by the sanity command.

### Synthetic runtime evaluation

The ten-page synthetic benchmark is kept separate from real evaluation. The
packaged model produced 320 predictions against 81 synthetic ground-truth
objects, with 0% precision/recall/F1 and 0/81 matches. DOM/vision overlap was
0/92 at IoU 0.50. This is expected to be a domain-gap/regression signal, not a
real-web generalization score.

### ONNX/browser evidence

The exported ONNX graph passed `onnx.checker` and an ONNX Runtime CPU session.
Its input is `[1,3,416,416]`, output is `[1,3549,15]`, and the artifact is
3,759,992 bytes (SHA-256
`9817fc15b72f0f4093af505ece05751e7da67db674d74c7a4df97a41fe0cb2b6`). The
browser worker loaded the same packaged artifact and ran it with WebGPU and
WASM. Chrome measured about 2,075 ms initialization, 225 ms first inference,
and about 38 ms warm inference after initialization with WebGPU. The WASM
one-page probe measured 1,048 ms initialization and 187 ms inference. No
screenshot or visual context request was sent to the backend.

Qualitative overlays with ground truth and predictions were generated for four
held-out pages under `training/artifacts/phase5b-yolox-nano-sanity/qualitative/`.
They show dense false positives consistent with the numerical result; the
downloaded page images remain local and are not committed.

### Decision

Keep YOLOX-Nano as the verified compact multi-box experiment path and keep
YOLOS-tiny as the generic baseline. Do not promote the current checkpoint or
launch the 10K–50K run. The next experiment should first address confidence
calibration, class coverage, target/augmentation strategy, and the dominance
of `text`/`link`/`image`, then rerun on a larger reviewed subset with fresh
qualitative inspection.

## Phase 5B diagnosis and calibration

The saved YOLOX-Nano checkpoint was evaluated without retraining. The
calibration harness is `training/scripts/sweep_yolox_calibration.py`; it runs
the model once, retains only derived output tensors in memory, and evaluates
confidence/NMS combinations. The broad sweep covered confidence thresholds
0.01–0.50 and NMS IoU 0.45/0.65/0.80. A finer sweep covered confidence
0.03/0.05/0.07/0.09 and NMS IoU 0.20–0.40.

### Contract review

The evaluation contract is internally consistent:

1. Source annotations use top-left-origin image pixels.
2. The dataset adapter applies top-left letterboxing to 416×416 and stores
   targets as `[class, center_x, center_y, width, height]` in input pixels.
3. The model emits `[1, 3549, 15]` decoded YOLOX rows
   `[center_x, center_y, width, height, objectness, class...]`.
4. Scores are `objectness × highest class probability`; NMS is class-aware.
5. Predictions and targets are matched at IoU 0.50 in the same 416×416
   coordinate system, using confidence-ordered one-to-one matching.

The review found one small preprocessing mismatch: the training adapter and
browser worker used rounded resized dimensions while upstream YOLOX uses
integer truncation. Both paths now use truncation, with regression tests for
the target/output coordinate contract. The checkpoint was not retrained; the
post-fix calibration numbers below therefore measure the existing checkpoint
through the corrected evaluation path.

### Confidence/NMS sweep on the eight-image held-out test subset

| Confidence | NMS IoU | Predictions | TP | FP | FN | Precision | Recall | F1 | AP50 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 0.45 | 646 | 41 | 605 | 198 | 6.3% | 17.2% | 9.3% | 2.76% |
| 0.01 | 0.65 (previous default) | 968 | 44 | 924 | 195 | 4.5% | 18.4% | 7.3% | 2.58% |
| 0.03 | 0.30 | 323 | 38 | 285 | 201 | 11.8% | 15.9% | 13.5% | 2.70% |
| 0.05 | 0.30 | 238 | 33 | 205 | 206 | 13.9% | 13.8% | 13.8% | 2.55% |
| 0.07 | 0.30 | 187 | 30 | 157 | 209 | 16.0% | 12.6% | 14.1% | 2.44% |
| 0.10 | 0.30 | 139 | 23 | 116 | 216 | 16.5% | 9.6% | 12.2% | 2.18% |
| 0.20 | 0.45 | 65 | 15 | 50 | 224 | 23.1% | 6.3% | 9.9% | 1.89% |
| 0.50 | 0.45 | 13 | 6 | 7 | 233 | 46.2% | 2.5% | 4.8% | 1.24% |

The full 24-configuration broad result and the finer 20-configuration result
are generated under the ignored `training/artifacts/phase5b-yolox-calibration*/`
directories. Lowering NMS from 0.65 to 0.30 and raising confidence from 0.01
to 0.03–0.07 reduces false positives substantially, but it also removes true
positives and leaves recall below 16%. The best F1 is not evidence of detector
readiness, so the worker constants remain at their existing values until a
better-trained checkpoint is available. For diagnostic overlay inspection,
0.03/0.30 is the more recall-preserving choice; 0.07/0.30 is the numerical
F1 maximum in this small sweep.

### Per-class results at the sweep F1 maximum (0.07 confidence, 0.30 NMS)

| Class | GT | Predictions | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| button | 24 | 22 | 1 | 21 | 23 | 4.5% | 4.2% | 4.3% |
| text_input | 5 | 0 | 0 | 0 | 5 | 0.0% | 0.0% | 0.0% |
| checkbox | 4 | 0 | 0 | 0 | 4 | 0.0% | 0.0% | 0.0% |
| radio | 2 | 0 | 0 | 0 | 2 | 0.0% | 0.0% | 0.0% |
| select | 4 | 0 | 0 | 0 | 4 | 0.0% | 0.0% | 0.0% |
| link | 47 | 43 | 6 | 37 | 41 | 14.0% | 12.8% | 13.3% |
| image | 44 | 70 | 12 | 58 | 32 | 17.1% | 27.3% | 21.1% |
| navigation | 19 | 0 | 0 | 0 | 19 | 0.0% | 0.0% | 0.0% |
| text | 83 | 52 | 11 | 41 | 72 | 21.2% | 13.3% | 16.3% |
| container | 7 | 0 | 0 | 0 | 7 | 0.0% | 0.0% | 0.0% |
| **Total** | **239** | **187** | **30** | **157** | **209** | **16.0%** | **12.6%** | **14.1%** |

`image`, `text`, and `link` account for 136/157 (86.6%) of false positives.
The rare controls and `container` produce no true positives in this subset,
which is consistent with insufficient examples rather than an evaluation
claim that those classes are visually impossible.

### Qualitative review

The harness generated unedited overlays for four held-out real pages under
`training/artifacts/phase5b-yolox-calibration-finer/qualitative/`. Green boxes
are ground truth and red boxes are predictions. The pages contain multiple
objects. They show broad/oversized and duplicate predictions, background and
image-region false positives, and class confusion around text/link/image
regions. There is no consistent global translation or letterbox offset. This
matches the low precision and indicates a learning/calibration problem rather
than a simple coordinate reversal bug.

### Browser comparison after the focused fix

The same ten-page synthetic benchmark was run in Chrome after rebuilding the
extension. The candidate still produced 320 detections and 0/81 matches;
the benchmark is a synthetic regression signal, not held-out real-web
quality. WebGPU measured about 2,002 ms initialization, 1,056 ms first-page
inference, and 43–67 ms on later pages (149 ms average inference, 376 ms
average total for this run). WASM measured 1,506 ms initialization and 267 ms
inference for the one-page probe (1,811 ms total). Browser diagnostics had no
warnings or errors.

YOLOS-tiny remains unchanged and was run on the same ten-page corpus: 13
detections, 0/81 matches, about 1,716 ms initialization, 1,041–1,051 ms per
page inference, 1,624 ms average total, and a 7,809,003-byte model artifact.
These browser results compare runtime behavior only; YOLOS's COCO label space
is not a valid real-UI class-quality comparison.

## Resource measurement boundary

The browser reports model initialization, preprocessing, inference,
postprocessing, total latency, backend, image size, model size, and whether a
model was reused. Browser APIs do not expose a reliable per-inference CPU
percentage or model-specific memory measurement across Chrome and Firefox;
those values remain unavailable rather than fabricated. Future benchmarks
should record browser/task-manager observations separately and label them as
environment-dependent.

## Phase 5B controlled full-pilot retraining

The calibrated prior checkpoint and the retrained candidate were evaluated
with the same corrected preprocessing/evaluation contract, on the same full
36-image held-out ScreenParse test split, using confidence 0.07 and class-wise
NMS IoU 0.30.

| Checkpoint | Images | GT | Predictions | TP | FP | FN | Precision | Recall | F1 | AP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibrated prior | 36 | 609 | 654 | 118 | 536 | 491 | 18.04% | 19.38% | 18.69% | 3.41% | 1.11% |
| Full pilot + bounded sampler | 36 | 609 | 811 | 167 | 644 | 442 | 20.59% | 27.42% | 23.52% | 5.75% | 2.02% |

The candidate improves TP (+49), recall (+8.05 percentage points), F1 (+4.84
points), AP50 (+2.33 points), and mean IoU (0.6602 → 0.6686). It does not
meet the quality gate: FP rises by 108, and the 20.59% precision remains low.
The three dominant classes still account for most candidate false positives:
`text` 312, `link` 163, and `image` 86, or 561/644 (87.1%). The candidate
per-class result is:

| Class | GT | Pred | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| button | 80 | 85 | 12 | 73 | 68 | 14.12% | 15.00% | 14.55% |
| text_input | 6 | 0 | 0 | 0 | 6 | 0.00% | 0.00% | 0.00% |
| checkbox | 4 | 0 | 0 | 0 | 4 | 0.00% | 0.00% | 0.00% |
| radio | 2 | 0 | 0 | 0 | 2 | 0.00% | 0.00% | 0.00% |
| select | 4 | 0 | 0 | 0 | 4 | 0.00% | 0.00% | 0.00% |
| link | 186 | 248 | 85 | 163 | 101 | 34.27% | 45.70% | 39.17% |
| image | 86 | 115 | 29 | 86 | 57 | 25.22% | 33.72% | 28.86% |
| navigation | 45 | 11 | 1 | 10 | 44 | 9.09% | 2.22% | 3.57% |
| text | 187 | 352 | 40 | 312 | 147 | 11.36% | 21.39% | 14.84% |
| container | 9 | 0 | 0 | 0 | 9 | 0.00% | 0.00% | 0.00% |

Qualitative overlays for six held-out pages are in the ignored local
experiment directory. They show the same broad/oversized and duplicate
prediction behavior seen in calibration, with better coverage of some link,
image, and text regions but no reliable rare-control localization. The
candidate therefore remains a research checkpoint and was not copied over
the browser artifact.

### Decision

**NO-GO for 10K–50K scale-up.** Retain YOLOX-Nano and the calibrated prior
checkpoint as baselines. The result demonstrates that the corrected
preprocessing and bounded sampling can improve learning, but not that the
current labels/model/calibration are ready for more data. The next controlled
experiment should target the dominant false-positive classes and annotation
ambiguity, for example by evaluating a reduced/role-focused taxonomy or a
precision-oriented loss/calibration change on the same pilot before expanding
data.

## Uniform-sampling A/B control

The uniform control used the same full 36-image held-out test split and the
same calibrated confidence 0.07/class-wise NMS IoU 0.30 setting as the
class-aware run. Only the training-record sampler changed.

| Run | Predictions | TP | FP | FN | Precision | Recall | F1 | AP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Class-aware | 811 | 167 | 644 | 442 | 20.59% | 27.42% | 23.52% | 5.75% | 2.02% |
| Uniform control | 620 | 159 | 461 | 450 | 25.65% | 26.11% | 25.87% | 6.52% | 1.91% |

Uniform sampling reduced false positives by 183 and improved precision by
5.06 percentage points and F1 by 2.35 points, while recall decreased by 1.31
points. The `text`/`link`/`image` false-positive total fell from 561/644
(87.1%) to 333/461 (72.2%). This means class-aware sampling is unproven as a
general improvement and appears to have made the detector more aggressive on
the current pilot; it did not produce any rare-control test true positives.

Uniform held-out per-class metrics:

| Class | GT | Pred | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| button | 80 | 134 | 20 | 114 | 60 | 14.93% | 25.00% | 18.69% |
| text_input | 6 | 0 | 0 | 0 | 6 | 0.00% | 0.00% | 0.00% |
| checkbox | 4 | 0 | 0 | 0 | 4 | 0.00% | 0.00% | 0.00% |
| radio | 2 | 0 | 0 | 0 | 2 | 0.00% | 0.00% | 0.00% |
| select | 4 | 0 | 0 | 0 | 4 | 0.00% | 0.00% | 0.00% |
| link | 186 | 190 | 73 | 117 | 113 | 38.42% | 39.25% | 38.83% |
| image | 86 | 97 | 27 | 70 | 59 | 27.84% | 31.40% | 29.51% |
| navigation | 45 | 14 | 0 | 14 | 45 | 0.00% | 0.00% | 0.00% |
| text | 187 | 185 | 39 | 146 | 148 | 21.08% | 20.86% | 20.97% |
| container | 9 | 0 | 0 | 0 | 9 | 0.00% | 0.00% | 0.00% |

The unedited uniform overlays are under
`training/artifacts/phase5b-yolox-nano-full-pilot-uniform-control/qualitative/`.
They contain fewer predictions and fewer obvious duplicate boxes than the
class-aware overlays, but still show oversized/background boxes, text/link/
image confusion, and missed small controls. This is a precision improvement,
not evidence that the detector is ready for browser promotion or data
scale-up.

### A/B decision

**NO-GO for 10K–50K scale-up.** Treat class-aware sampling as unproven and
retain both runs as research checkpoints. The next smallest experiment should
hold the same split and compare a precision-oriented label/taxonomy treatment
for `text`, `link`, and `image` (with explicit overlap/confusion analysis),
before adding data.
