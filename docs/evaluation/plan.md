# Evaluation plan

The evaluation harness is not enabled for production use yet. Its data and reporting contracts map directly to SIH26171’s weighted criteria. Phase 4A established the generic browser baseline; Phase 4B adds a reproducible UI-detector training/export path and local model comparison surface without introducing telemetry or replacing the baseline.

## Planned measurements

- Visual context: element detection/classification and geometry accuracy.
- Phase 3 perception: screenshot validity, visual box/label confidence, DOM/vision spatial agreement, backend selected, and model reuse rate.
- PII: precision, recall, and F1 by sensitive type.
- Redaction: precision, false-positive/false-negative rates, and residual-content findings.
- Resources: model size, inference time, memory, CPU, and GPU where available.
- Latency: screenshot capture, image decode, preprocessing, model initialization, inference, postprocessing, total visual latency, and later DOM/OCR/detection/redaction/verification/network/reasoning/execution stages.

## Phase 3 resource record

Each explicit observation returns derived metrics in
`ScreenContext.visualPerception.metrics`:

- screenshot capture time
- image decode time
- preprocessing time
- model initialization time
- inference time
- postprocessing time
- total visual-perception time
- image dimensions, model size, and whether the model was reused

The selected backend (`webgpu` or `wasm`) is recorded with the visual
detections. These are local diagnostics, not uploaded telemetry. CPU usage,
GPU identity, and memory should be collected manually in later benchmark
runs where browser tooling makes them available without adding monitoring
infrastructure.

The current checked-in model is `Xenova/yolos-tiny` q4 ONNX (7,809,003 bytes).

## Phase 4B candidate record

Phase 4B adds the `obscura-ui-grid-probe` candidate. It is a 2,079-parameter,
8,658-byte ONNX grid MLP trained on 36 procedural synthetic images (24/6/6).
It passed data preparation, held-out evaluation, ONNX graph checking, local
artifact packaging, and the extension worker contract. Its validation/test F1
was 1.20%/0%, so it remains a sanity artifact and is not promoted over the
YOLOS baseline. A model trained from a reviewed ScreenParse subset is the next
real candidate experiment; see `docs/model-selection/phase-4b.md`.

## Phase 3 reference smoke result

On 2026-09-01, Chrome ran the packaged worker against the controlled 640×360
synthetic canvas with WebGPU selected. The run measured image decode 58 ms,
preprocessing 260.5 ms, model initialization 1,945.9 ms, inference 4,119.7
ms, postprocessing 1.7 ms, and total visual latency 6,386.3 ms. The model
returned zero boxes for this UI-only canvas; this is recorded as a limitation,
not converted into synthetic detections. The run is a local worker/model smoke
test, not the privileged extension tab-capture flow. Memory and CPU usage were
not instrumented in this pass.
It is spatially useful but COCO-trained rather than UI-specific; benchmark
results must therefore separate generic object detection from UI-control
coverage supplied by DOM perception.

## Phase 4A benchmark record

The corpus is ten synthetic pages rendered at a fixed 1280×900 viewport:
login, registration, banking, inbox, profile, checkout, admin, document,
mixed-content, and media. `data/benchmarks/annotations.json` stores stable
selectors rather than frozen coordinates; the browser harness resolves those
selectors to viewport-relative CSS-pixel boxes before scoring. The matching
threshold is IoU 0.50. This keeps the labels tied to the actual rendered
fixture and avoids page-specific hardcoded detector logic.

The final WebGPU pass on 2026-09-02 produced 13 detections for 81 annotated
objects. At IoU 0.50, true positives were 0, false positives 13, false
negatives 81, and aggregate precision/recall/F1 were all 0.0%. No visual box
overlapped any of the 92 benchmark-marked DOM boxes at the same threshold.
The average warm inference was approximately 1.085 s, average total visual
latency approximately 1.566 s, model initialization approximately 1.946 s,
preprocessing approximately 0.258 s, local corpus image loading/capture
approximately 0.011 s, and postprocessing approximately 0.001 s.
The q4 model is 7,809,003 bytes; the packaged JSEP/WASM runtime asset is
26,101,073 bytes. The baseline detections were retained as-is, including
non-UI COCO labels; no detections were fabricated to improve the score.

A one-page WASM probe using the same login screenshot did not return after
more than 65 seconds in the current Chrome environment and was stopped. The
WASM asset, backend selection logic, and local-only runtime packaging are
tested, but this is not an empirical WASM latency result. The benchmark UI
therefore exposes WASM as an explicit sample instead of mixing an unresolved
fallback into the WebGPU corpus aggregate.

Metric definitions:

- Precision = true positives / (true positives + false positives).
- Recall = true positives / (true positives + false negatives).
- F1 = harmonic mean of precision and recall.
- IoU = intersection area / union area for same-label boxes.
- DOM/vision overlap is a spatial cross-check and does not collapse the two
  perception sources into one detection stream.

## Planned test corpus

Controlled synthetic pages will cover login, profile, forms, banking-like dashboards, email-like pages, document viewers, dynamic content, canvas text, image PII, faces, QR codes, mixed sensitive/non-sensitive content, dark/light mode, low contrast, small text, unusual fonts, and prompt-injection attempts.

No real personal data belongs in the corpus.
