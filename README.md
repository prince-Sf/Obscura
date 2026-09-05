
# Obscura

Obscura is a local-first browser agent for **privacy-preserving visual intelligence**. It is being built for SIH26171, “On-device Visual Perception for Light-weight Browser Agents,” from ISRO’s Department of Space.

The product boundary is simple:

```text
Browser: observe → perceive locally → detect sensitive data → redact → verify
Backend: receive sanitized context only → reason → return a structured action
Browser: validate the action locally → execute it → observe again
```

The goal is: **let AI see what it needs, without letting AI see what it shouldn’t.**

## Current status

Phase 3 is complete for the local-perception MVP. Phase 4A established the
YOLOS-tiny browser baseline and showed that its COCO label space has 0% UI F1
on the controlled corpus. Phase 4B adds dataset/model research, a focused
Obscura taxonomy, a reproducible training/export sanity path, and a second
local ONNX worker for benchmarking. Phase 5A adds a bounded ScreenParse
acquisition/preparation pipeline and a first real-data training/export pilot.
That pilot scores 0% at IoU 0.50 and is explicitly not promoted to a final
detector. Phase 5A hardening adds a non-destructive pilot audit, explicit
provenance/split/class accounting, and a separate true multi-box sanity/export
path. Phase 5B now has a bounded real-data YOLOX-Nano sanity checkpoint with
checked ONNX export and Chrome WebGPU/WASM execution. Its held-out F1 is 7.67%
and it is not promoted or used to justify the large training run. No
cloud/LLM path is added.

The generated `ScreenContext` remains inside the extension. It does not include input values, hidden form values, screenshot pixels, OCR output, or arbitrary network payloads. Model and ONNX Runtime WASM assets are packaged locally; remote model/resource loading is disabled. OCR, redaction verification, sanitized-context transport, provider integration, and action execution are intentionally deferred.

## Architecture

```text
extension/
  content/main.ts                 local context request handler
  perception/dom-perception.ts    visible DOM extraction + DOM sensitivity
  capture/screenshot-adapter.ts   privileged visible-tab capture adapter
  vision/inference-worker.ts      local YOLOS-tiny + YOLOX-Nano inference
  vision/backend-selection.ts     WebGPU probe with WASM fallback
  vision/coordinates.ts           screenshot-pixel → viewport conversion
  vision/fusion.ts                DOM + vision integration boundary
  vision/benchmark.ts             IoU, precision/recall/F1, and DOM comparison
  vision/model-catalog.ts         evidence-backed candidate compatibility matrix
  vision/ui-probe-worker.ts       local ONNX UI-taxonomy sanity worker
  background/service-worker.ts    message routing + capture + health check
  popup/                          small operator status surface
  shared/types.ts                 cross-component contracts
  models/                          checked-in q4 YOLOS plus UI-probe artifact
  public/runtime/                  checked-in ONNX Runtime JSEP/WASM assets
  public/manifest.*.json           Chrome/Firefox manifests

backend/
  app/main.py                     FastAPI application and CORS policy
  app/api/health.py               GET /api/health
  app/config.py                   environment-backed settings
  app/schemas/health.py           strict response model

data/webpages/                    controlled synthetic pages
data/benchmarks/                  fixed screenshot corpus + selector annotations
docs/                             architecture, privacy, threat, evaluation notes
training/                         bounded data acquisition, audit, validation, training, ONNX export
```

The planned privacy boundary will be enforced on the client:

```text
SCREEN / DOM
    ↓
LOCAL DOM + LIGHTWEIGHT VISION
    ↓
DETECTION FUSION → [future OCR / redaction / verification]
    ↓
SANITIZED CONTEXT ONLY
    ↓
BACKEND → PROVIDER ABSTRACTION → STRUCTURED ACTION
```

The backend will never receive an original screenshot or raw serialized DOM. The future agent endpoint will accept a versioned sanitized-context schema and reject anything outside that contract. Phase 3 still permits only the pre-existing local backend health check; observation never uploads `ScreenContext`, images, or model output.

## Run the backend

Use Python 3.12+ and create an environment inside `backend/`:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Check it at [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health). The response includes `privacy_boundary: sanitized-context-only` so clients cannot mistake this for an agent endpoint.

If `python` is not on PATH, use the executable from a Python 3.12 installation. The pre-existing root `.venv` in this development checkout points to a Python installation that is no longer present and should be recreated before use.

## Build and load the extension

Node.js 22+ and npm 10+ are recommended.

```powershell
cd extension
npm install
npm run build:chrome
```

In Chrome, open `chrome://extensions`, enable Developer mode, choose **Load unpacked**, and select `extension/dist`. For Firefox, run `npm run build:firefox`, then open `about:debugging#/runtime/this-firefox`, choose **Load Temporary Add-on**, and select `extension/dist/manifest.json`.

The popup’s **Observe active page** button requests DOM metadata and a privileged visible-tab screenshot. The screenshot is passed only to the extension-owned worker, then discarded; only derived visual metadata is returned. **Show element map** is an opt-in development overlay that draws DOM boxes and dashed vision boxes on the active page. Pages that do not allow content scripts or screenshot capture (browser-internal pages and some store pages) are expected to report unavailable.

## Run the controlled test page

From the repository root, start the dependency-free static server:

```powershell
node scripts/serve-test-pages.mjs
```

Open [http://127.0.0.1:4173/login.html](http://127.0.0.1:4173/login.html). The fixture uses synthetic values, visually distinct controls, a local image, and a decorative visual. Its password eye button changes only the local input presentation; it does not submit data anywhere. Observe it once with the password hidden and once with it visible to verify that DOM semantics remain privacy-safe.

## Tests

Backend smoke tests:

```powershell
cd backend
python -m pytest
```

Extension type check and builds:

```powershell
cd extension
npm run typecheck
npm test
npm run build:chrome
npm run build:firefox
```

The worker keeps the packaged `Xenova/yolos-tiny` q4 ONNX artifact (about 7.8
MB) as the generic baseline and also exposes the real-data ScreenParse grid
pilot for development benchmarking. The pilot is a 4,111-parameter,
16,851-byte ONNX artifact; its first 253-image run scored 0% at IoU 0.50, so
it is a pipeline/capacity checkpoint rather than a final detector. WebGPU is
selected when an adapter is available, with the existing WASM/CPU fallback.
The verified `yolox-nano-screenparse` sanity artifact is also selectable in
the benchmark and local worker path; the popup continues to default to the
YOLOS baseline until a candidate demonstrates better UI quality. It is a small
real-data experiment, not a final UI detector. Model resources and runtime
assets are cached locally for reuse while the
popup is open; the popup-owned worker is recreated when the popup closes.

The saved YOLOX checkpoint also has a no-retraining calibration harness:
`training/scripts/sweep_yolox_calibration.py`. It evaluates confidence and
class-aware NMS settings, writes only derived metrics/qualitative overlays to
ignored local artifacts, and does not alter the browser worker defaults. The
post-fix sweep confirms that stricter postprocessing reduces false positives
but does not make this checkpoint a usable detector.

## Run the local visual-model benchmark

The benchmark corpus contains ten controlled pages, including login,
registration, banking, inbox, profile, checkout, admin, document,
mixed-content, and media fixtures. Start the static server, build the
extension, then open
[http://127.0.0.1:4173/vision-benchmark.html](http://127.0.0.1:4173/vision-benchmark.html).
Select WebGPU for the full corpus or WASM for the one-page fallback probe.
Ground truth is resolved from `data-benchmark-id` selectors at a fixed
1280×900 viewport; the harness reports only derived metrics. Select the YOLOS
baseline, a probe artifact, or the locally packaged YOLOX-Nano ScreenParse
sanity checkpoint. The baseline is intentionally
retained because it is COCO-oriented and is not a sufficient final UI
detector. The UI Grid Probe is a procedural-data sanity artifact and the
ScreenParse Grid Probe is a failed first real-data capacity pilot; neither is
a claim of real-web generalization.

## Run the Phase 4B training sanity path

The separate training path uses NumPy/Pillow/PyYAML and ONNX serialization;
it does not download a real dataset or install a large training framework:

```powershell
python -m pip install -r training/requirements.txt
python -m training.run_sanity --output training/artifacts/sanity --count 36
```

This creates train/validation/test manifests, trains a tiny UI-taxonomy probe,
checks its ONNX export, and copies the model to the extension. Dataset review,
taxonomy rationale, and the decision not to replace YOLOS yet are in
[`docs/training/datasets.md`](docs/training/datasets.md),
[`docs/training/taxonomy.md`](docs/training/taxonomy.md), and
[`docs/model-selection/phase-4b.md`](docs/model-selection/phase-4b.md).

## Run the Phase 5A real-data pilot

The bounded ScreenParse path uses public dataset-server metadata and signed
assets. It does not download ScreenParse's full parquet corpus:

```powershell
python -m training.scripts.acquire_screenparse --max-records 256
python -m training.ui_detector.prepare_dataset --input training/datasets/screenparse/dev/raw_manifest.json --output training/datasets/screenparse/dev/prepared_manifest.json --classes training/taxonomy.json
python -m training.scripts.prepare_yolo --manifest training/datasets/screenparse/dev/prepared_manifest.json --output training/datasets/screenparse/dev/yolo
python -m training.scripts.run_real_experiment --manifest training/datasets/screenparse/dev/prepared_manifest.json
```

The generated manifests omit source text and retain only annotation metadata.
The pilot is intentionally 253 retained images after quality/deduplication;
scale toward 10K–50K only after legal/content review and a detector-family
decision. See [`docs/training/dataset.md`](docs/training/dataset.md) and
[`docs/training/model-training.md`](docs/training/model-training.md).

Audit the pilot without downloading more data:

```powershell
python -m training.scripts.audit_dataset --manifest training/datasets/screenparse/dev/raw_manifest.json --output training/datasets/screenparse/dev/dataset_audit.json
```

The current conservative policy rejects all 305 out-of-bounds source boxes
from training while retaining them in the audit trail. The next preparation
sanity path is a 24-epoch, three-slot multi-box contract check:

```powershell
python -m training.scripts.run_multibox_sanity --output training/artifacts/multibox-sanity --count 18
```

This is not a final detector and does not launch the larger Phase 5B run.

## Run the bounded Phase 5B YOLOX-Nano sanity experiment

Create the separate pinned environment described in
`training/requirements-yolox-p5b.txt`, then run the deliberately small real
ScreenParse experiment:

```powershell
training\.venv\Scripts\python.exe training\scripts\run_yolox_sanity.py `
  --train-images 32 --val-images 8 --test-images 8
```

This uses the audited real-data manifest, writes a deterministic subset,
trains eight epochs with seed 7, validates a true multi-box detector, exports
and checks ONNX, and copies only the small ONNX artifact/metadata into the
extension. It does not launch a large training job. See
[`docs/training/model-training.md`](docs/training/model-training.md) and
[`docs/evaluation/model-results.md`](docs/evaluation/model-results.md) for the
recorded result and the decision not to scale it yet.

Coordinates use viewport-relative CSS pixels. DOM boxes already use that system. Screenshot-pixel boxes are scaled by `viewport.width / image.width` and `viewport.height / image.height`, clamped to the viewport, and then exposed as visual boxes.

## Configuration and provider policy

Copy `backend/.env.example` to `.env` only when local configuration is needed. Provider variables are reserved for the later reasoning phase. OpenAI or Anthropic keys must remain in the backend environment; the browser extension will never call either provider directly.

## Next phases

1. Phase 5B: improve and re-evaluate the compact multi-box UI detector before any large run.
2. Add browser-compatible OCR and extend the fusion boundary across DOM, OCR, and visual detections.
3. Add redaction strategies plus a fail-closed verifier and privacy counters.
4. Add the backend provider abstraction and `/api/agent/plan` accepting sanitized context only.
5. Add strict local action validation and a small observe–reason–act loop.

Known risks are documented in [`docs/threat-model/threat-model.md`](docs/threat-model/threat-model.md), especially screenshot leakage, OCR leakage, prompt injection, browser API differences, and model/resource tradeoffs.
