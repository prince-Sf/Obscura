# Phase 4B evaluation record (retained baseline)

## Sanity experiment

The local command was run on 2026-09-02:

```powershell
python -m training.run_sanity --output training/artifacts/sanity --count 36
```

It generated 36 procedural images (24 train, 6 validation, 6 test), trained
the `obscura-ui-grid-probe` compact grid MLP, evaluated both held-out splits,
ran `onnx.checker.check_model`, and copied the 8,658-byte ONNX artifact to
`extension/models/ui-grid-probe/onnx/ui_grid_probe.onnx`.

The model has 2,063 parameters, ten classes, input shape `[1,64,48]`, and
output shape `[1,64,15]`. The test path passed, but the sanity detector is not
accurate enough to promote:

| Split | Objects | Detections | Precision | Recall | F1 | mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 72 | 261 | 0.77% | 2.78% | 1.20% | 0.534 |
| Test | 72 | 256 | 0% | 0% | 0% | 0 |

The low result is expected from a deliberately small, procedurally trained
probe with pooled appearance features. It demonstrates the pipeline and also
prevents us from making an unsupported “UI model solved” claim.

## Browser benchmark status

The existing ten-page Phase 4A corpus is held out from the probe’s procedural
training data. The benchmark page now has a model selector for the YOLOS
baseline and the UI probe, and both use dedicated local workers with the same
fixture screenshots, selector-resolved ground truth, coordinate conversion and
metric functions. WebGPU is the default full-corpus mode; WASM remains an explicit
one-page probe because the prior YOLOS WASM run did not complete within 65 s.

The UI probe’s browser worker loaded and completed in Chrome. The full-corpus
WebGPU run produced 320 low-confidence detections in 10 pages, 0% precision,
0% recall, 0% F1 and 0/81 DOM/vision overlaps; warm inference averaged about
7 ms after a 1,226 ms initialization. The one-page WASM run completed at
about 24 ms inference and 968 ms total, after about 917 ms initialization.
These are runtime measurements, not a real-web accuracy result.

The YOLOS baseline was re-run through the same harness: 13 detections over 81
objects, 0% precision/recall/F1 and 0/92 DOM/vision overlaps; warm inference
averaged about 1,153 ms and total latency about 1,658 ms. This is consistent
with the prior 1.085 s / 1.566 s record within normal browser variance.

## What is and is not measured

The Phase 4B record measured deterministic synthetic data preparation,
training, validation/test metrics, ONNX graph validity, local worker
packaging, output schema, browser WebGPU/WASM latency, and privacy source
checks. It did not measure a real ScreenParse/WebUI training run, per-class
performance on a held-out real-web corpus, or production memory/CPU telemetry.

Phase 5A adds that first bounded ScreenParse training/export pilot; its
results are recorded separately in [`phase-5a.md`](phase-5a.md).
