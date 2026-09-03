# Phase 5A data and export pipeline

The training path is separate from the extension and is reproducible from a
normalized manifest:

```text
licensed screenshots + synthetic edge cases
        ↓
source/domain split (no page/domain leakage)
        ↓
taxonomy mapping → pixel boxes
        ↓
train / validation / held-out test
        ↓
compact detector training
        ↓
metrics: precision, recall, F1, IoU, latency
        ↓
ONNX export and checker validation
        ↓
extension worker: WebGPU → WASM
```

The repository contains a small procedural experiment and a bounded real-data
pilot at
`training/ui_detector/`. It uses a normalized manifest with image paths and
pixel-relative `[x, y, width, height]` boxes. `generate_sanity_dataset.py`
creates 36 synthetic images split 24/6/6; `prepare_dataset.py` validates and
normalizes labels; `model.py` trains a tiny NumPy MLP; `export_onnx.py` writes
normalizes labels; `model.py` trains a tiny NumPy MLP; `export_onnx.py` writes
and checks the ONNX graph; `run_sanity.py` runs the synthetic path and
`training/scripts/run_real_experiment.py` runs the ScreenParse pilot. The
acquisition script uses offset-aware dataset-server rows and signed image
assets, then writes a license record, quality report, and audit-safe manifest.

The procedural experiment is intentionally not a replacement for ScreenParse/
WebUI training. The real pilot proves that a public web-image subset can pass
through mapping, quality validation, training, export, and browser execution,
but its 0% AP50/F1 result means it is not a final detector.

## Browser contract

The sanity artifact accepts `[1, 64, 48]` float32 features and returns
`[1, 64, 15]` logits. The 64 positions are an 8×8 grid over a 128×128 RGB
image. Each grid cell is divided into 4×4 blocks; each block contributes its
mean RGB triplet in row-major order. RGB values are divided by 255.

The browser applies sigmoid to objectness and box fields, softmax to the ten
class logits, uses `objectness × class probability` as confidence, clips boxes
to the 128×128 image, and applies class-wise NMS at IoU 0.5. Boxes are then
scaled to viewport-relative CSS pixels using the existing coordinate adapter.
The exported ONNX graph contains only the local tensor projection; raw image
pixels never enter `ScreenContext` or a diagnostic result.

## Real-data experiment

1. Obtain a legally reviewed ScreenParse subset and record its source/domain
   IDs. The current pilot retains 253 unique images and is stored under
   `training/datasets/screenparse/dev/`.
2. Map its richer labels to `obscura-ui-v1`, retaining an “ignored” audit
   record for labels not used by the compact detector.
3. Split by website/domain before rendering or augmentation; keep all views of
   one source in one split.
4. Use resize/scale, modest crop, color/contrast and small blur augmentations
   while preserving boxes. Do not augment away small text or input borders.
5. The current pilot trains the existing grid head as a capacity checkpoint.
   It is not a final detector; the next run should train a compact YOLO-nano or
   similarly exportable multi-box detector, then compare it with the current
   YOLOS baseline.
6. Export with fixed, documented preprocessing and validate the ONNX graph
   with ONNX Runtime before browser benchmarking.
7. Report cold start, warm inference, end-to-end latency, model bytes, backend,
   memory observations and per-class held-out metrics separately.

The pilot deliberately avoids a large dataset download or large training run.
ScreenParse metadata shows parquet shards in the hundreds of megabytes, so the
full corpus would be a multi-gigabyte/tens-of-gigabytes operation. Scale only
after the pilot's legal, content, and class-balance review.
