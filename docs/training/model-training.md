# Obscura Phase 5A model-training plan and Phase 5B sanity milestone

The existing training path proves the contract with a compact grid MLP. The
procedural artifact consumes `[1,64,48]` pooled RGB features, emits
`[1,64,15]` object/class/box logits, exports to an 8,658-byte ONNX graph, and
runs in the existing browser worker with WebGPU and WASM. It remains available
as a sanity baseline.

The first real-data experiment used the dependency-light grid detector on a
bounded ScreenParse pilot. It remains an instrumented capacity pilot, not a
final architecture. The Phase 5B sanity comparison now uses the official
YOLOX-Nano architecture with a real backbone/neck and a multi-box head. Use
source-domain-aware splits, fixed preprocessing, ONNX graph validation, and
the existing browser benchmark. Record parameter count, model bytes, cold
start, warm WebGPU/WASM latency, memory observations, mAP@0.50, precision,
recall, F1, and per-class IoU.

Run the completed pilot with:

```powershell
python -m training.scripts.run_real_experiment `
  --manifest training/datasets/screenparse/dev/prepared_manifest.json
```

The pilot configuration is `training/configs/screenparse-grid-probe.yaml`.
It trains for 120 epochs with 4,111 parameters. Loss decreased from 3.4535 to
2.4234, but the train/validation/test AP50, precision, recall, and F1 were all
0 at the current IoU threshold. That failure is evidence that the grid-MLP
capacity/target formulation is not sufficient for dense real UI screens; it
must not be presented as a successful UI detector.

Do not promote a candidate unless it improves held-out desktop-web UI accuracy
over the YOLOS baseline without an unacceptable browser resource cost. A
larger run should follow only after the pilot is reviewed and the model family
is upgraded to a true compact detector with multiple predictions per region.

## Hardening decision

The ScreenParse Grid Probe remains a failed capacity pilot: it has one output
per grid cell and scored 0% train/validation/test F1. It is not promoted and
is not removed, because its checked ONNX artifact is useful for regression.

The new `shared-grid-multibox-mlp` path is a small, explicit preparation
architecture. It emits three prediction slots per spatial cell, supports
objectness/class/box losses, checkpoint JSON, validation metrics, and a
checked ONNX output of `[1, 64, 45]`. It is only a contract sanity model: its
pooled-RGB features are not sufficient evidence for final UI quality.

The recorded 18-image sanity run completed 24 epochs. Loss decreased from
`3.2347` to `2.7907`; it exported a checked 24,699-byte ONNX artifact and
installed it under `extension/models/multibox-sanity/`. Its detection quality
was intentionally poor (validation F1 below 1%), so it must not be presented
as a successful UI detector. The result proves multi-box target shape,
checkpointing, export, and worker model registration—not generalization.

## Next real experiment preparation

The first genuine Phase 5B run should use a compact detector with a real
backbone/neck and multi-box head, trained on the bounded real web subset. The
current repository now supplies the data audit, mapping, split, YOLO export,
metrics, and ONNX/browser contract needed to compare that detector. It does
not select a final architecture yet, and it does not launch the 10K–50K run.

YOLOX-Nano is now the verified first comparison path, recorded in
`training/configs/phase5b-yolox-nano-sanity.yaml`. Its compact multi-box
design, Apache-2.0 upstream direction, standard ONNX export, and browser
worker execution have been verified for the bounded sanity checkpoint. This
does not make it the final model: the current result is too small and too
poorly calibrated to justify a large training run.

## Phase 5B bounded YOLOX-Nano sanity experiment

The first executable candidate is pinned to the upstream [YOLOX v0.3.0
release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.3.0),
which is Apache-2.0. The official `yolox-nano` experiment definition uses
depth 0.33, width 0.25, and a 416×416 input. With ten Obscura classes the
model has 898,509 parameters. The Python package is installed as
`yolox==0.3.0 --no-deps` because its historical exact dependency pins are not
compatible with the verified Python 3.12 environment; the actual runtime
pins are recorded in `training/requirements-yolox-p5b.txt`.

Verified experiment environment:

| Component | Version |
| --- | --- |
| Python | 3.12.13 |
| PyTorch | 2.6.0+cpu |
| torchvision | 0.21.0+cpu |
| YOLOX | 0.3.0 |
| ONNX | 1.17.0 |
| ONNX Runtime | 1.20.1 |
| NumPy | 2.5.2 |
| Pillow | 12.3.0 |

The bounded run uses 32 train, 8 validation, and 8 held-out test images
selected deterministically from the already audited 253-image ScreenParse
manifest. The split remains domain-disjoint. It contains 1,214/230/239
objects respectively; all three partitions include multiple objects per
image. The seed is 7, batch size 2, 416 input, SGD learning rate 0.001,
momentum 0.9, weight decay 0.0005, and eight epochs. The official YOLOX-Nano
checkpoint initializes the compatible backbone parameters; the ten-class head
is trained locally.

Run exactly this bounded experiment:

```powershell
training\.venv\Scripts\python.exe training\scripts\run_yolox_sanity.py `
  --train-images 32 --val-images 8 --test-images 8
```

The run writes checkpoints, aggregate/per-class metrics, and four local-only
qualitative images under `training/artifacts/phase5b-yolox-nano-sanity/`.
Those images are derived from downloaded web screenshots and remain ignored;
they are not project artifacts to commit.

### Results and decision

| Split | Images | GT objects | Predictions | Precision | Recall | F1 | AP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 32 | 1,214 | 4,434 | 10.53% | 38.47% | 16.54% | 12.50% | 5.35% |
| Validation | 8 | 230 | 1,047 | 5.73% | 26.09% | 9.40% | 4.22% | 1.11% |
| Held-out test | 8 | 239 | 961 | 4.79% | 19.25% | 7.67% | 2.79% | 1.21% |

The held-out test contained 46 true positives, 915 false positives, and 193
false negatives. `button`, `link`, `image`, and `text` produced some true
positives; `text_input`, `checkbox`, `radio`, `select`, and `container` did
not. The loss decreased from 9.3452 to 5.6494, and all eight test images
produced multiple predictions, but the prediction count and false-positive
rate show severe calibration/learning problems. The checkpoint is therefore
a successful multi-box pipeline sanity result and a failed quality result.
Do not start the large 10K–50K training run from this checkpoint.

### ONNX and browser contract

The best checkpoint exports to `obscura_yolox_nano_screenparse.onnx` with
input `[1,3,416,416]` float32 and decoded output `[1,3549,15]` float32. The
ONNX checker and ONNX Runtime CPU session both pass; the maximum absolute
difference against the PyTorch output on the zero-input validation probe is
`0.0050048828125`. The committed browser artifact is 3,759,992 bytes with
SHA-256
`9817fc15b72f0f4093af505ece05751e7da67db674d74c7a4df97a41fe0cb2b6`.

Browser preprocessing is RGB screenshot → top-left letterbox to 416×416 with
114 padding → BGR float32 in the 0–255 range. Postprocessing decodes
`[cx, cy, width, height, objectness, class...]` in model pixels, scores as
objectness × class probability, applies class-wise greedy NMS at IoU 0.65,
then removes the letterbox scale and maps to viewport CSS pixels. Raw image
pixels are not placed in `ScreenContext`.

Chrome benchmark measurements on the local ten-page synthetic corpus were:

| Backend | Pages | Init | First inference | Warm inference | Average total | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| WebGPU | 10 | ~2,075 ms | 225 ms | ~38 ms (pages 2–10) | 293 ms | 320 predictions, 0/81 matches |
| WASM | 1 | 1,048 ms | 187 ms | n/a (one-page probe) | 1,267 ms | 32 predictions, 0/10 matches |

The browser measurement is a runtime/packaging check, not generalization:
the synthetic pages were not used to train this checkpoint. The existing
YOLOS-tiny baseline remains available and previously measured about 7.81 MB
and ~1,153 ms warm WebGPU inference on the same benchmark family.

The extension continues to use the worker abstraction and explicit model
selection. `yolos-tiny` remains the generic baseline;
`yolox-nano-screenparse` is an installed sanity checkpoint, not a promoted
default. The content entry is also bundled as a classic script during browser
builds so the manifest does not load TypeScript's module marker as a classic
content script.

## Phase 5B diagnosis/calibration checkpoint

Run the saved checkpoint through the no-retraining confidence/NMS sweep with:

```powershell
training\.venv\Scripts\python.exe training\scripts\sweep_yolox_calibration.py
```

The default sweep evaluates the eight-image held-out test subset at eight
confidence thresholds and NMS IoU values 0.45, 0.65, and 0.80. The generated
JSON and qualitative overlays are local-only ignored artifacts. A finer sweep
can be run explicitly, for example:

```powershell
training\.venv\Scripts\python.exe training\scripts\sweep_yolox_calibration.py `
  --output training/artifacts/phase5b-yolox-calibration-finer `
  --confidences 0.03 0.05 0.07 0.09 `
  --nms-thresholds 0.20 0.25 0.30 0.35 0.40
```

The saved checkpoint's post-fix best F1 was 14.08% at confidence 0.07 and
NMS IoU 0.30, with 30 TP, 157 FP, and 209 FN. A recall-preserving diagnostic
choice is 0.03/0.30 (15.90% recall, 13.52% F1). Neither setting is promoted
to the browser worker because the detector remains unusable for scale-up.

The review found no target encoding, output decode, IoU, matching, class-ID,
or letterbox reversal bug. It did correct a small `round()` versus upstream
YOLOX `int()` resize mismatch in both the dataset adapter and browser worker.
The controlled retraining below used the corrected contract and bounded
class-aware sampling. It improved recall and F1, but did not suppress false
positives enough for scale-up.

## Controlled full-pilot retraining

The first post-calibration retraining is recorded in
`training/configs/phase5b-yolox-nano-full-pilot-sampling.yaml`. It is one
bounded experiment, not the 10K–50K run. It uses the complete audited pilot:
182 train images, 35 validation images, and 36 held-out test images. The
domain-aware split and natural validation/test distributions are unchanged.

| Setting | Value |
| --- | --- |
| Seed | 7 |
| Model | official YOLOX-Nano, YOLOX 0.3.0 |
| Input | 416×416; upstream integer-truncated top-left letterbox |
| Epochs / batch | 8 / 2 |
| Optimizer | SGD, lr 0.001, momentum 0.9, weight decay 0.0005 |
| Augmentation | None beyond the fixed preprocessing contract |
| Sampling | record-level inverse-square-root class-frequency weights |
| Weight cap | 3× median record weight; replacement; 182 samples/epoch |
| Best checkpoint | highest validation `(mAP50, F1)` |

The sampler uses class presence per image rather than object-count weights,
so a dense page cannot dominate only because it contains many repeated text
or link annotations. It reports natural object counts and expected sampled
counts in the ignored experiment summary. It is applied only to the training
loader; validation and test use deterministic sequential loading.

The run's loss decreased from 8.4902 to 6.1864. Validation F1 peaked at
21.98% at epoch 6. Held-out test metrics at confidence 0.07 and class-wise
NMS IoU 0.30 were precision 20.59%, recall 27.42%, F1 23.52%, AP50 5.75%,
and mAP50–95 2.02%, from 811 predictions (167 TP, 644 FP, 442 FN). These
figures are compared with the previous checkpoint on exactly the same full
test split in `docs/evaluation/model-results.md`.

The run exported and revalidated ONNX without copying the candidate into the
extension. This preserves the existing browser model until a candidate meets
the held-out quality gate. The result is a NO-GO for dataset scale-up because
false positives increased and rare controls still did not learn. The next
experiment should first isolate label ambiguity/annotation noise and improve
precision on `text`, `link`, and `image`, while preserving a held-out domain
split.

## Uniform-sampling control

The strict A/B control is recorded in
`training/configs/phase5b-yolox-nano-full-pilot-uniform-control.yaml`. It uses
the same 182/35/36 domain-aware split, seed, model, preprocessing, optimizer,
learning rate, batch size, eight-epoch budget, augmentation, thresholds, and
validation `(mAP50, F1)` checkpoint rule as the class-aware run. The only
training change is `class_sampling: none`, which selects records through the
standard seeded uniform shuffle. Validation and test remain deterministic and
natural.

Uniform test results were precision 25.65%, recall 26.11%, F1 25.87%, AP50
6.52%, and mAP50–95 1.91%, from 620 predictions (159 TP, 461 FP, 450 FN).
The class-aware run produced 811 predictions (167 TP, 644 FP, 442 FN), so
uniform sampling reduced false positives by 183 and improved precision/F1,
but gave up eight true positives and 1.31 percentage points of recall. The
uniform run's loss decreased from 9.4730 to 6.4211; its best validation F1
was 21.94% at epoch 8.

The control shows the class-aware run's recall increase was accompanied by
more aggressive overprediction rather than a robust rare-class benefit.
Neither strategy detects the rare control classes reliably. The correct
next step is a data/taxonomy and precision diagnosis on the same pilot, not
dataset expansion.

## Dependency and security finding

`npm audit --omit=dev` currently reports four high-severity advisories with no
automated fix: `adm-zip` is pulled through `onnxruntime-node`, and `sharp` is
also pulled through `@huggingface/transformers`. `npm ls` confirms these are
transitive dependencies of the Transformers.js package; `onnxruntime-web` is
the explicit browser runtime used by the worker. The native Node packages are
not selected as the browser execution provider and no native binary is
packaged in `extension/dist`.

This finding affects the local npm dependency graph and any Node tooling that
chooses the Transformers.js Node export. It is not a reason to destabilize the
verified browser ONNX path by blindly upgrading or removing dependencies. The
audit result remains a release-review item; future work can test a browser-only
dependency split or upstream fix in isolation.
