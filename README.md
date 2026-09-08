<p align="center">
  <img src="docs/assets/Obscura.jpeg" alt="Obscura" width="700">
</p>

# Obscura

Obscura is a local-first browser perception project for SIH26171, **“On-device Visual Perception for Light-weight Browser Agents.”** It explores how a browser agent can observe a page, identify sensitive content locally, sanitize visual context, and only then ask a backend reasoning service for a constrained browser action.

The current repository contains a working controlled internal-round demonstration. It is not presented as a production-ready general browser agent or as a final UI detector.

## Overview

Obscura combines browser-side perception and privacy processing with a small local backend:

```text
Web page
   │
   ├─ Local DOM observation
   ├─ Local screenshot capture
   ├─ Local YOLOX-Nano / ONNX visual inference
   ├─ Local deterministic PII detection
   └─ Local screenshot redaction
          │
          ▼
   Sanitized screenshot + bounded safe UI metadata
          │
          ▼
   Local FastAPI backend
          │
          ▼
   OpenAI Responses API
          │
          ▼
   Strict structured action
          │
          ▼
   Local action validation and browser execution
```

The first observation and sanitization stages run in the extension. The backend is responsible for reasoning over the sanitized representation; it does not receive the original screenshot or the browser's raw form values in the controlled demo flow.

## Current status

Implemented now:

- Chrome MV3 and Firefox-compatible extension builds.
- Typed DOM `ScreenContext` collection with stable Obscura element identifiers.
- Local screenshot capture through the browser extension API.
- Worker-based browser inference with ONNX Runtime Web / Transformers.js.
- WebGPU-preferred execution with a packaged WASM fallback.
- YOLOS-tiny generic-object baseline and selectable YOLOX-Nano ScreenParse candidate.
- Local deterministic PII detection and canvas-based screenshot redaction for the controlled demo.
- FastAPI `/api/health` and `/api/agent` endpoints.
- Backend-only OpenAI Responses API integration with strict structured actions.
- Local validation and execution of `click`, `type`, `scroll`, and `none` actions.
- A synthetic, controlled demo page and popup status/preview UI.

The current UI detector remains experimental. The audited ScreenParse pilot contains 253 screenshots across 253 domains with a 182/35/36 train/validation/test split. The latest uniform-sampling control reached 25.65% precision, 26.11% recall, and 25.87% F1 on the held-out real split; this was a research checkpoint and did not justify scaling the dataset. See [the project status](docs/project-status.md) and [model results](docs/evaluation/model-results.md) for the full experiment history.

## Privacy boundary

The privacy boundary is scoped and explicit:

- Raw form values, including passwords, are read only inside the extension's local DOM/PII processing path and are not returned in `ScreenContext`.
- PII detection uses local DOM semantics and deterministic patterns. It is not OCR or a general-purpose identity detector.
- The original screenshot stays in the browser. It may be shown in the popup as a local-only preview, but it is not sent to the backend by the controlled demo.
- Redaction is performed locally on a canvas. The demo sends only the resulting sanitized PNG data URL, the user instruction, and bounded non-sensitive UI metadata to `POST /api/agent`.
- The backend keeps `OPENAI_API_KEY`; the browser extension never receives or sends the key.
- The backend sends the sanitized image and safe context to the configured reasoning model. The reasoning model therefore receives the locally sanitized representation, not the original screenshot.
- Returned actions are validated locally before any browser event is executed.

These guarantees describe the implemented controlled path. They do not claim complete protection against every form of sensitive visual content on arbitrary websites.

## Local visual perception

The extension keeps visual inference local in a dedicated worker. The worker can select the existing models explicitly:

- `Xenova/yolos-tiny` is the generic COCO-oriented baseline.
- `yolox-nano-screenparse` is the compact ScreenParse experiment used by the private demo.

Inference uses locally packaged ONNX/model assets, prefers WebGPU, and falls back to WASM when WebGPU is unavailable. The screenshot and raw pixels are not inserted into the serialized `ScreenContext` or sent to the backend by the generic observation path. Visual results are derived detections with boxes, labels, confidence, source, model, and backend metadata.

The detector is still a research component. The real web evaluation shows substantial false positives and weak rare-control detection, so it should not be described as a reliable UI understanding model for arbitrary sites. The controlled action path uses safe DOM metadata for target grounding when appropriate; it does not pretend that the current visual detector has production-level UI accuracy.

## Local PII detection and redaction

The current local detector is intentionally deterministic and demo-scoped. It identifies supported regions using:

- password input semantics;
- email and telephone input semantics/patterns;
- explicit demo PII markers;
- safe field metadata such as name, id, label, ARIA text, placeholder, and autocomplete metadata;
- limited local name/address classifications where the page semantics make them available.

It returns only derived region metadata such as type, bounding box, confidence, and source. It does not serialize field values.

For the controlled screenshot flow, the extension maps viewport-relative PII boxes to the captured image, paints opaque local redaction rectangles with a `[REDACTED]` marker, and creates a new sanitized PNG. The original image remains local and is not included in the request payload.

## Controlled internal-round demo

The primary demo page is [`data/webpages/obscura-demo.html`](data/webpages/obscura-demo.html). It uses synthetic values only and exposes stable `data-obscura-id` attributes for safe demonstration targets such as `update-profile`, `save-changes`, and form fields. It also includes a local password visibility toggle.

### 1. Install backend dependencies

From the repository root, create a backend environment and install the pinned backend requirements:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The repository also contains [`backend/.env.example`](backend/.env.example) as a configuration reference. Keep the real key in the local environment; do not commit it or place it in extension code.

### 2. Configure and start the local backend

Set the variables in the backend terminal. `OPENAI_MODEL` is optional and defaults to `gpt-4.1-mini` in the current backend configuration.

```powershell
$env:OPENAI_API_KEY = "<your-local-key>"
$env:OPENAI_MODEL = "gpt-4.1-mini"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The health endpoint is [`http://127.0.0.1:8000/api/health`](http://127.0.0.1:8000/api/health). `/api/agent` returns a clear service error when no API key is configured; the key is never returned to the extension.

### 3. Serve the controlled pages

In a second terminal from the repository root:

```powershell
node scripts/serve-test-pages.mjs
```

The page server listens on `http://127.0.0.1:4173` by default. Open [`http://127.0.0.1:4173/obscura-demo.html`](http://127.0.0.1:4173/obscura-demo.html) after loading the extension.

### 4. Build and load the extension

From `extension/`:

```powershell
cd extension
npm install
npm run build:chrome
```

In Chrome, open `chrome://extensions`, enable Developer mode, choose **Load unpacked**, and select `extension/dist`. The Firefox build is available with:

```powershell
npm run build:firefox
```

The build copies the popup assets, manifests, model/runtime assets, branding, and icons into `extension/dist`; do not edit generated `dist` files as the source of truth.

### 5. Run the private demo

Open the controlled page and click **Run private demo** in the Obscura popup. The observable flow is:

1. Capture the active page locally.
2. Run the selected local visual model.
3. Detect PII locally.
4. Create and preview the sanitized screenshot locally.
5. Send only sanitized image data, the instruction, and safe UI metadata to the local backend.
6. Receive a strict action from the backend reasoning service.
7. Validate and execute the action locally.

The popup shows local vision, PII, redaction, server-reasoning, and browser-action states. It also distinguishes the original local-only preview from the sanitized backend-input preview. The page and values are synthetic; this controlled flow is intended for demonstration and regression testing rather than unrestricted browsing.

## Backend and reasoning API

The backend is a small FastAPI application in [`backend/app`](backend/app). It exposes:

- `GET /api/health` for service/version and privacy-boundary status.
- `POST /api/agent` for a sanitized image, instruction, and bounded safe UI metadata.

The agent service calls the OpenAI Responses API directly over HTTPS. The model is configured by `OPENAI_MODEL`, with the current default `gpt-4.1-mini`. The backend requests a strict action schema and rejects malformed responses. Supported action forms are:

```json
{
  "action": "click",
  "target": { "obscura_id": "update-profile" },
  "reason": "The requested control is visible."
}
```

The actual schema also supports `type`, `text`, and bounded scroll amounts as appropriate. The backend instruction treats page content as untrusted and disallows code, arbitrary selectors, and arbitrary URLs.

## Safe browser actions

The extension does not execute model-generated JavaScript. Its local action layer accepts only:

- `click` on a validated observed interactive element;
- `type` into a validated non-sensitive text field;
- bounded `scroll`;
- `none`.

Targets are resolved through stable Obscura identifiers or safe text matching. Sensitive fields are excluded from typing targets, selectors are not accepted as arbitrary model commands, and `eval()`/`Function()` are not used.

## Build and test commands

Extension commands are defined in [`extension/package.json`](extension/package.json):

```powershell
cd extension
npm run typecheck
npm test
npm run build:chrome
npm run build:firefox
```

`npm test` runs the extension TypeScript/build checks and the configured Node-based extension tests. Backend tests are run from `backend/`:

```powershell
cd backend
python -m pytest
```

Training and dataset tests, when the training environment is installed, can be run from the repository root:

```powershell
python -m pytest training/tests
```

The training pipeline is separate from the browser demo. Do not download the full ScreenParse corpus without reviewing storage, provenance, and licensing constraints.

## Project structure

```text
backend/                 FastAPI health and sanitized-agent API
data/webpages/           Synthetic pages and controlled demo fixtures
docs/                    Architecture, privacy, demo, training, and results docs
extension/src/            Popup, service worker, content script, privacy, actions, and workers
extension/public/         Manifests, model/runtime assets, branding, and icons
extension/tests/          Extension contract and privacy tests
training/                 Dataset preparation, YOLOX experiments, and evaluation
scripts/                  Local test-page server and project utilities
```

## Training and evaluation status

The training pipeline remains available for reproducible experimentation. The retained YOLOX-Nano candidate was trained on the audited real ScreenParse pilot, while YOLOS-tiny remains available as the generic baseline. The pilot audit recorded invalid/out-of-bounds annotations and class imbalance rather than silently hiding them. Class-aware and uniform-sampling controls were evaluated on the same held-out split; neither justified a 10K–50K scale-up.

The current recommendation is to use the existing models for the internal demo and treat detector quality, taxonomy, and generalization as future engineering work. Refer to:

- [`docs/training/dataset.md`](docs/training/dataset.md)
- [`docs/training/taxonomy.md`](docs/training/taxonomy.md)
- [`docs/training/model-training.md`](docs/training/model-training.md)
- [`docs/evaluation/model-results.md`](docs/evaluation/model-results.md)

## Known limitations and future work

The repository intentionally stops short of a general autonomous browser agent. Known limitations include:

- the primary demo is controlled and synthetic;
- the current UI detector has limited accuracy and generalization on arbitrary web layouts;
- visual inference latency and browser resource use remain under evaluation;
- local PII coverage is deterministic and narrower than a full visual privacy system;
- OCR, sensitive visual-region detection, redaction verification, richer fusion, generalized planning, and broader action coverage are not implemented;
- the reasoning model is available only through the explicitly configured local backend and should not be treated as a cloud-independent or production deployment;
- page content is untrusted, so future agent work must preserve the existing structured-action and prompt-injection boundaries.

## Documentation

- [Project status](docs/project-status.md)
- [Architecture overview](docs/architecture/overview.md)
- [Privacy boundary](docs/privacy/boundary.md)
- [Internal-round demo notes](docs/demo/internal-round.md)
- [Threat model](docs/threat-model/threat-model.md)

## SIH context

Obscura is being developed for SIH26171, “On-device Visual Perception for Light-weight Browser Agents.” The project’s current contribution is a browser-side perception and privacy boundary with an observable local-sanitization-to-structured-action demo. The next major engineering steps are to improve real web UI detection and broaden local privacy coverage without weakening the rule that unsanitized screenshots and raw page values remain local.
