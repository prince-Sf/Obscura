# Phase 4A model selection

## Recommendation

Keep the checked-in `Xenova/yolos-tiny` q4 ONNX model as a reproducible
runtime baseline, but do not treat it as Obscura’s final UI detector. The
10-page corpus produced 13 detections for 81 annotated UI objects and zero
IoU-0.50 matches. Its browser execution is real and useful for validating the
capture/worker/privacy plumbing; its COCO orientation is not suitable for
reliable button, input, link, or sensitive visual-region localization.

The recommended Phase 4B starting strategy is a small UI-specific detector
trained or distilled on diverse web screenshots, exported to ONNX, and
verified in this same worker before adoption. A small YOLO/RT-DETR/DETR-style
model is a reasonable export target, but the project should select the exact
architecture only after its exported artifact, license, and WebGPU/WASM
latency are measured. Until then, retain the baseline and use DOM + vision as
independent signals.

## Candidate survey

| Candidate | Size observed | Browser/format finding | UI suitability | License | Decision |
| --- | ---: | --- | --- | --- | --- |
| [Xenova/yolos-tiny](https://huggingface.co/Xenova/yolos-tiny) q4 | 7.81 MB checked-in ONNX | Transformers.js object-detection path; WebGPU verified; local WASM probe timed out | General COCO detector; baseline only | Model-card license not recorded in this repo | Retain as baseline |
| [onnx-community/yolov10n](https://huggingface.co/onnx-community/yolov10n/tree/main) | 40.9 MB repository listing | Transformers.js and ONNX usage documented; browser run not added | General detector, not UI-trained | AGPL-3.0 | Do not add without license review and measurement |
| [Salesforce/GPA-GUI-Detector](https://huggingface.co/Salesforce/GPA-GUI-Detector) | 43.5 MB repository listing; roughly 40.6 MB checkpoint | UI detector, but published artifact is Ultralytics/PyTorch `.pt`; no browser ONNX path documented | Strong UI match | MIT | Convert/export and verify before use |
| [docling-project/ScreenParser](https://huggingface.co/docling-project/ScreenParser) | 153 MB repository listing | YOLO11-L `best.pt`; native Ultralytics usage; no browser path documented | Strongest semantic match; 55 screen/UI classes | Apache-2.0 | Too large/native-only as published |
| [foduucom/web-form-ui-field-detection](https://huggingface.co/foduucom/web-form-ui-field-detection/tree/main) | 23.2 MB repository listing | `best.pt`; no ONNX/Transformers.js browser path verified | Forms only | Not stated on model page | Reject until provenance/export is clear |
| [UITag YOLO11s UI Detect v1](https://huggingface.co/laywens/uitag-yolo11s-ui-detect-v1) | 18 MB checkpoint listing | Gated Ultralytics `.pt`; desktop/tiling assumptions; no browser path verified | UI-specific nine-class detector | MIT | Reject for current browser target |

The [Transformers.js object-detection documentation](https://huggingface.co/docs/transformers/tasks/object_detection)
confirms that the task exposes labels and spatial boxes, but compatibility
with the Transformers.js pipeline alone does not make a checkpoint UI-trained
or browser-suitable. The installed worker continues to use the local model
and disables remote model loading.

## Compatibility findings

- `Xenova/yolos-tiny` is the only candidate actually installed and exercised
  by the repository’s worker. It uses a local q4 ONNX artifact, the
  Transformers.js object-detection API, packaged ONNX Runtime JSEP/WASM
  assets, and the existing WebGPU→WASM selection path. WebGPU completed the
  corpus; the current Chrome WASM probe timed out, so WASM compatibility is
  recorded as unresolved rather than verified.
- `onnx-community/yolov10n` is the most directly compatible uninstalled
  candidate because its model page documents ONNX and Transformers.js object
  detection. It is still COCO/general-object oriented, substantially larger,
  and AGPL-3.0; it was not downloaded or benchmarked here.
- The UI-specialized candidates are promising training references, but their
  published artifacts are native `.pt` checkpoints. No claim is made that
  they run in this extension until an ONNX export, operator compatibility,
  WebGPU execution, WASM fallback, license, and measured latency are verified.

## Benchmark protocol

The browser harness at `/vision-benchmark.html` uses the same fixed PNG input
for every selected backend. It resolves `data-benchmark-id` selectors in an
off-screen same-origin iframe at 1280×900 to obtain ground-truth boxes, then
computes same-label IoU, precision, recall, F1, average confidence, and
per-class counts. It also reports spatial DOM/vision overlaps and the worker’s
capture/decode/preprocess/initialization/inference/postprocess/total timings.
Only derived metadata is rendered. The image data URL is local, short-lived,
and never sent to the backend or written to a result file.

WebGPU is benchmarked across all ten pages. WASM is an explicit one-page
sample because the current q4 fallback did not return within 65 seconds on
the development Chrome machine; it is therefore reported as unresolved
rather than given a fabricated latency or score. The worker remains the
single execution path for both backends.

## Selection criteria for the next model

1. UI class coverage must include controls and regions Obscura needs, not
   only COCO objects.
2. The exported artifact must run in the existing worker with WebGPU and a
   measured WASM fallback, or the fallback limitation must be explicit.
3. The artifact and training data must have a license compatible with the
   project.
4. Accuracy must be measured on held-out web layouts, not only these
   development fixtures.
5. Warm latency, initialization cost, model bytes, memory, and failure modes
   must be acceptable for a lightweight browser agent.
