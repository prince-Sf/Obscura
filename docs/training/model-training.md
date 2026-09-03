# Obscura Phase 5A model-training plan and Phase 5B preparation

The existing training path proves the contract with a compact grid MLP. The
procedural artifact consumes `[1,64,48]` pooled RGB features, emits
`[1,64,15]` object/class/box logits, exports to an 8,658-byte ONNX graph, and
runs in the existing browser worker with WebGPU and WASM. It remains available
as a sanity baseline.

The first real experiment uses the same dependency-light grid detector on a
bounded ScreenParse pilot. It is intentionally an instrumented capacity
pilot, not a final architecture: a real detector such as YOLO-nano should be
the next training comparison after scaling the data. Use source-domain-aware
splits, fixed preprocessing, ONNX graph validation, and the existing browser
benchmark. Record parameter count, model bytes, cold start, warm WebGPU/WASM
latency, memory observations, mAP@0.50, precision, recall, F1 and per-class
IoU.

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

The working first architecture candidate is YOLOX-Nano, recorded in
`training/configs/phase5b-yolox-nano.yaml` as planning-only. Its compact
multi-box design, Apache-2.0 upstream direction, and standard ONNX export make
it a reasonable first comparison. The exact upstream revision, operator set,
model size, browser WebGPU behavior, and WASM behavior must be verified before
adding a training dependency or selecting it as the final model. This is a
candidate decision, not a claim that YOLOX-Nano has already been trained or
loaded by the extension.
