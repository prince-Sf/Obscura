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

## Resource measurement boundary

The browser reports model initialization, preprocessing, inference,
postprocessing, total latency, backend, image size, model size, and whether a
model was reused. Browser APIs do not expose a reliable per-inference CPU
percentage or model-specific memory measurement across Chrome and Firefox;
those values remain unavailable rather than fabricated. Future benchmarks
should record browser/task-manager observations separately and label them as
environment-dependent.
