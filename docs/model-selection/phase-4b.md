# Phase 4B model-selection decision

## Requirement

The final detector needs spatial UI information in a browser worker. A generic
COCO detector is a runtime baseline, not a suitable label space. The selection
objective is accuracy per browser resource cost, with WebGPU preferred and
WASM/CPU as a local fallback.

## Candidate approaches

| Approach | Expected browser path | Evidence in this repository | Decision |
| --- | --- | --- | --- |
| Xenova/yolos-tiny q4 | Transformers.js, local ONNX, WebGPU/WASM worker | 7.81 MB; warm WebGPU about 1.085 s; 0% precision/recall/F1 on 81 synthetic UI objects; zero IoU≥0.50 DOM overlap | Keep as the reproducible generic baseline. Do not call it the UI detector. |
| YOLOv10n/other nano generic detector | ONNX/Transformers.js is documented for some published artifacts | Candidate catalog records about 40.9 MB for YOLOv10n and AGPL-3.0; no local UI benchmark in this checkout | Evaluate only after checking license, preprocessing and real browser artifact. A larger COCO model does not solve the label/domain problem by itself. |
| ScreenParser / GPA-GUI-Detector / UITag | Native Ultralytics/PyTorch artifacts; potential ONNX export | UI-specific classes are promising, but published artifacts are native-only or gated/large and were not browser-verified here | Use as training/reference leads. Do not copy a native `.pt` into the extension or claim browser compatibility. |
| Compact UI-trained YOLO/DETR | ONNX Runtime Web worker after export | Best eventual production path once licensed web annotations are prepared | Recommended Phase 4B engineering direction, but it requires the real-data experiment first. |
| Obscura UI Grid Probe | Local ONNX worker, WebGPU with WASM fallback | 8,658-byte ONNX sanity artifact; trained/exported/checked locally on procedural data; benchmark worker integrated | Keep as a pipeline proof and browser contract test, not as a final detector. |

## Current recommendation

Do **not** replace YOLOS-tiny with the grid probe or an unverified public
artifact. The evidence supports retaining YOLOS as a baseline while training a
small UI-specific detector from a reviewed ScreenParse subset, with WebUI as a
secondary source. The first real model experiment should compare a compact
YOLO-nano export against a distilled/custom detector using the ten-class
Obscura taxonomy.

The grid probe is valuable because it proves a local ONNX model can be trained,
loaded by a dedicated worker, benchmarked through the same harness, and
reported with the same `VisualDetection` contract. Its procedural-only held-out
score is not evidence of real-world UI quality; the model should not be
shipped as a production detector.

## Browser decision rule

Promote a UI-trained candidate only when it has:

- an explicit license and reproducible dataset mapping;
- held-out desktop-web evaluation, not only the synthetic fixtures;
- verified ONNX graph and output decoding;
- WebGPU and, where feasible, WASM measurements in the existing worker;
- accuracy gains over the 0%-F1 YOLOS UI baseline without an unacceptable
  cold-start, warm-latency or memory regression.
