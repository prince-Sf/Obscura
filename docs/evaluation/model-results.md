# Obscura Phase 5A model results

## Current evidence

| Candidate | Data | Size | WebGPU | WASM | Held-out UI result |
| --- | --- | ---: | ---: | ---: | --- |
| YOLOS-tiny q4 baseline | Generic COCO model | 7.81 MB | ~1,153 ms warm | Previous probe exceeded 65 s | 0% precision/recall/F1 on 81 synthetic UI objects |
| Obscura UI Grid Probe | 36 procedural images; 24/6/6 split | 8,658 bytes | ~7 ms warm; ~1,226 ms init | ~24 ms; ~917 ms init | 1.20% validation F1; 0% test F1 |
| Obscura ScreenParse Grid Probe | 253 real web images; 182/35/36 site-aware split | 16,851 bytes | 9 ms warm inference; 170 ms average total; 1,408 ms init | 31 ms inference; 991 ms total; 935 ms init (one-page probe) | 0% train/val/test precision, recall, F1 and AP50 at IoU 0.50 |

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

## Resource measurement boundary

The browser reports model initialization, preprocessing, inference,
postprocessing, total latency, backend, image size, model size, and whether a
model was reused. Browser APIs do not expose a reliable per-inference CPU
percentage or model-specific memory measurement across Chrome and Firefox;
those values remain unavailable rather than fabricated. Future benchmarks
should record browser/task-manager observations separately and label them as
environment-dependent.
