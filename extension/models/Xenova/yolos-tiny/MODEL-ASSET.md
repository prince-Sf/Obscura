# Obscura local visual model asset

- Model: `Xenova/yolos-tiny`
- Runtime artifact: `onnx/model_q4.onnx`
- Artifact size: 7,809,003 bytes
- SHA-256: `a3e0b7d8931274aee8af01dc31b35d9c379247bdb7c86eaf222090728c4a894b`
- Source: <https://huggingface.co/Xenova/yolos-tiny>
- Runtime: Transformers.js with ONNX Runtime Web
- Execution assets: the exact ONNX Runtime JSEP `.mjs`/`.wasm` pair is
  packaged under `extension/public/runtime/` for the WebGPU-capable build and
  its WASM/CPU fallback.

The extension loads this quantized object-detection artifact and the
accompanying JSON files from its own packaged `models/` directory. Runtime
model loading is local-only; remote model loading is disabled in the worker.

YOLOS-tiny is trained on COCO object categories. It provides real spatial
object detections, but it is not a screen/UI-specific detector. Phase 3 keeps
DOM detections as the authoritative semantic source and uses these visual
detections as an additional spatial signal.
