# Obscura UI detector training

This directory contains the reproducible Phase 5A data and Phase 5B
preparation paths.
It is deliberately separate from the browser extension. The dependency-light
`ui-grid-probe` remains a procedural sanity artifact. The new ScreenParse
acquisition path downloads only a bounded pilot, converts it to the same
manifest/ONNX contract, and keeps source text out of project artifacts.

It is not the final detector. Its images are procedural synthetic samples and
its shared linear head operates on pooled grid-cell appearance features. It is
useful for validating the pipeline and browser contract, not for claiming
generalization to arbitrary websites.

## Pipelines

```text
generate_sanity_dataset.py
  → prepare_dataset.py
  → model.py
  → evaluate_model()
  → export_onnx.py
  → extension/models/ui-grid-probe/onnx/ui_grid_probe.onnx
  → browser ui-probe-worker.ts
```

Run the small experiment with the bundled Python runtime or an environment
that satisfies `requirements.txt`:

```powershell
python -m training.run_sanity --output training/artifacts/sanity
```

The command writes a small train/validation/test corpus, metrics, a model
JSON, and an ONNX file. No external dataset is downloaded.

The bounded real-data path is:

```text
acquire_screenparse.py
  → raw_manifest.json + dataset_report.json + LICENSE-RECORD.json
  → prepare_dataset.py
  → prepare_yolo.py
  → run_real_experiment.py
  → ONNX + extension/models/screenparse-grid-probe
```

Run it with:

```powershell
python -m training.scripts.acquire_screenparse --max-records 256
python -m training.ui_detector.prepare_dataset --input training/datasets/screenparse/dev/raw_manifest.json --output training/datasets/screenparse/dev/prepared_manifest.json --classes training/taxonomy.json
python -m training.scripts.prepare_yolo --manifest training/datasets/screenparse/dev/prepared_manifest.json --output training/datasets/screenparse/dev/yolo
python -m training.scripts.run_real_experiment --manifest training/datasets/screenparse/dev/prepared_manifest.json
```

The pilot intentionally uses 253 retained images after duplicate/image-quality
filtering. Scale toward 10K–50K only after the pilot's license, content, and
class-balance review.

Audit the retained pilot without changing it:

```powershell
python -m training.scripts.audit_dataset `
  --manifest training/datasets/screenparse/dev/raw_manifest.json `
  --output training/datasets/screenparse/dev/dataset_audit.json
```

The audit retains all source annotations in its accounting. The 305 source
boxes extending beyond the captured viewport are rejected from training for
this pilot, while all 305 are retained in `sourceObjects` and the audit
report. The acquisition-time duplicate count (3) is carried forward from
`dataset_report.json`; the retained manifest itself has no duplicate files.

The Phase 5B preparation sanity path uses a separate three-slot-per-cell
multi-box head. It is not the final detector and does not replace YOLOS:

```powershell
python -m training.scripts.run_multibox_sanity `
  --output training/artifacts/multibox-sanity `
  --count 18
```

This proves multi-box target assignment, training/checkpoint serialization,
ONNX export, and the existing browser-worker loading contract. It intentionally
does not launch a larger real-data training run.

The detector input is a `[1, 64, 48]` float32 feature tensor: an 8×8 grid of
16×16-pixel cells, with each cell represented by 4×4 pooled RGB means. The
ONNX output is `[1, 64, 15]`: objectness, ten class logits, and four box
regression values. Browser postprocessing decodes these into viewport-relative
boxes and confidence scores.

The sanity command was run successfully on 2026-09-02. The resulting
validation/test metrics are intentionally modest (1.20%/0% F1): this is a
pipeline proof trained only on procedural images, not a production UI model.

## Dataset policy

The pipeline supports a normalized manifest with image paths and pixel boxes.
The Phase 4A selector annotations remain the browser benchmark ground truth;
they are not silently reused as training labels. Real datasets must be
downloaded only after license and storage review. Recommended sources and
their domain gaps are documented in `docs/training/datasets.md`.
