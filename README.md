<p align="center">
  <img src="docs/assets/Obscura.jpeg" alt="Obscura" width="700">
</p>

# Obscura

Obscura is a local-first browser perception project for SIH26171, **“On-device Visual Perception for Light-weight Browser Agents.”** It lets a browser extension observe a page, identify sensitive content locally, sanitize visual context, and request a constrained browser action from a local backend.

The current repository contains the implemented controlled internal-round path. Local observation, supported-case detection, local redaction, backend contracts, and action validation are present and tested. A live backend smoke test is recorded in the project status, but the complete popup-to-provider-to-browser-action flow has not been independently re-verified in the current checkout. Obscura is an honest engineering prototype—not a production-ready general browser agent or a final UI detector.

## Why Obscura?

Browser agents need webpage context to reason, but pages can contain passwords, email addresses, phone numbers, addresses, and other sensitive information. Obscura changes the order of operations: local perception, PII detection, and redaction happen before backend reasoning in the implemented controlled path.

The reasoning model receives only the locally sanitized representation and bounded safe UI metadata. This is a scoped privacy boundary, not a claim of complete protection against every kind of sensitive content on every website.

## How it works

```text
Web page
   → Observe locally
   → Perceive locally (DOM + screenshot)
   → Detect sensitive regions locally
   → Redact locally
   → Send sanitized context to the local backend
   → Reason over the sanitized representation
   → Return a strict structured action
   → Validate the action locally
   → Execute it in the browser
```

The extension owns observation, screenshot capture, visual inference, PII detection, redaction, and action validation. The backend owns the provider call and returns data matching the strict action contract. The stages are implemented as separate contracts; full live popup verification remains an explicit validation item.

## Implementation status

| Component | Status |
|---|---|
| Chrome MV3 extension | ✅ Implemented |
| Firefox build | ✅ Implemented |
| Local DOM observation | ✅ Implemented |
| Local screenshot capture | ✅ Implemented |
| Local visual inference | ✅ Implemented; detector remains experimental |
| Local PII detection | ✅ Implemented for the controlled path |
| Local screenshot redaction | ✅ Implemented for the controlled path |
| FastAPI backend | ✅ Implemented; local tests pass |
| Sanitized image-to-backend handoff | ✅ Implemented and contract-tested |
| AI model reasoning | ⚠️ Implemented; provider smoke-tested, full popup E2E not fully re-verified |
| Structured browser actions | ✅ Implemented schema and validation; full E2E not fully re-verified |
| Local action validation/execution | ✅ Implemented and unit-tested; full E2E not fully re-verified |
| Controlled demo | ⚠️ Implemented; full popup E2E re-verification pending |
| General arbitrary-site UI understanding | ⚠️ Experimental |

## Demo

The controlled demo is [`data/webpages/obscura-demo.html`](data/webpages/obscura-demo.html). It uses synthetic values and stable `data-obscura-id` attributes so the end-to-end flow can be demonstrated safely.

The implemented demo path covers:

- local visual perception;
- local PII detection;
- local screenshot redaction;
- an original local-only preview and sanitized screenshot preview;
- transmission of only the sanitized screenshot to the local backend;
- backend reasoning through the OpenAI Responses API when the local backend and provider configuration are available;
- a strict structured action;
- local action validation and browser execution.

See the detailed runbook in [`docs/demo/internal-round.md`](docs/demo/internal-round.md). Setup commands are provided below.

The repository tests verify the request schema, sanitized-only provider payload, response validation, and safe action behavior. The project status records a live backend smoke test using a tiny sanitized synthetic PNG. A complete popup-click run through provider reasoning and browser action execution is not claimed as fully verified here because the Chrome extension toolbar surface is environment-dependent.

## Privacy boundary

The implemented controlled path enforces a deliberate boundary:

- Raw form values, including passwords, are read only inside the extension's local DOM/PII processing path and are not returned in `ScreenContext`.
- PII detection uses local DOM semantics and deterministic patterns. It is not OCR or a general-purpose identity detector.
- The original screenshot remains in the browser. It can be shown in the popup as a local-only preview, but it is not sent to the backend by the controlled demo.
- Redaction runs locally on a canvas. The request contains only the resulting sanitized PNG data URL, the user instruction, and bounded non-sensitive UI metadata.
- `OPENAI_API_KEY` remains in the backend environment. It is never placed in or returned to the extension.
- The backend sends the sanitized image and safe context to the configured reasoning model; the model receives the locally sanitized representation, not the original screenshot.
- Returned actions are validated locally before a browser event is executed.

These guarantees describe the controlled demo path. They do not claim complete protection against all possible sensitive visual content on arbitrary websites.

## Current implementation

### Local visual perception

Visual inference runs in a dedicated extension worker using locally packaged ONNX/model assets through ONNX Runtime Web and Transformers.js. WebGPU is preferred, with a packaged WASM fallback.

The worker can select:

- `Xenova/yolos-tiny`, the retained generic COCO-oriented baseline;
- `yolox-nano-screenparse`, the compact ScreenParse experiment used by the private demo.

Only derived detections—boxes, labels, confidence, source, model, and backend metadata—are exposed to the rest of the extension. Raw screenshot pixels are not placed in serialized `ScreenContext` and are not sent by the generic observation path.

The current detector is a research component. Real web evaluation shows substantial false positives and weak rare-control detection, so it should not be described as reliable UI understanding for arbitrary websites. The controlled action path can use safe DOM metadata for target grounding; it does not pretend that the visual model has production-level UI accuracy.

### Local PII detection and redaction

The current PII detector is deterministic and demo-scoped. It uses password input semantics, email and telephone semantics/patterns, explicit demo PII markers, and safe field metadata such as name, id, label, ARIA text, placeholder, and autocomplete metadata. Limited local name/address classifications are available where page semantics provide them.

The detector returns only derived region metadata such as type, bounding box, confidence, and source. It does not serialize field values.

For the controlled screenshot flow, the extension maps viewport-relative PII boxes to image pixels, paints opaque local redaction rectangles with a `[REDACTED]` marker, and creates a sanitized PNG. The original image remains local.

### Backend and reasoning

The backend is a small FastAPI application in [`backend/app`](backend/app):

- `GET /api/health` reports service/version and privacy-boundary status.
- `POST /api/agent` accepts a sanitized image, instruction, and bounded safe UI metadata.

The agent service calls the OpenAI Responses API directly over HTTPS. `OPENAI_MODEL` configures the model and defaults to `gpt-4.1-mini` in the current backend configuration. The backend requests a strict action schema and rejects malformed responses. The provider key is read only from `OPENAI_API_KEY` in the backend environment.

The backend instruction treats page content as untrusted and disallows code, arbitrary selectors, and arbitrary URLs.

The backend contract and provider-payload behavior are covered by local tests, including a mocked provider response and rejection of raw/original screenshot fields. Project documentation also records a live route smoke test with a sanitized synthetic image. This is evidence that the integration is implemented, not a claim that every browser/provider environment has completed the full popup-to-action flow.

For example, a validated response may contain:

```json
{
  "action": "click",
  "target": { "obscura_id": "update-profile" },
  "reason": "The requested control is visible."
}
```

The action contract also supports `type`, bounded `scroll`, and `none`.

### Safe browser actions

The extension does not execute model-generated JavaScript. The local action layer accepts only:

- `click` on a validated observed interactive element;
- `type` into a validated non-sensitive text field;
- bounded `scroll`;
- `none`.

Targets are resolved through stable Obscura identifiers or safe text matching. Sensitive fields are excluded from typing targets, arbitrary selectors are not accepted as model commands, and `eval()`/`Function()` are not used.

## Setup and controlled demo

### Install backend dependencies

From the repository root:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

[`backend/.env.example`](backend/.env.example) is a configuration reference. Keep the real API key in the local environment; never commit it or place it in extension code.

### Start the backend

In the backend terminal:

```powershell
$env:OPENAI_API_KEY = "<your-local-key>"
$env:OPENAI_MODEL = "gpt-4.1-mini"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The health endpoint is [`http://127.0.0.1:8000/api/health`](http://127.0.0.1:8000/api/health). `/api/agent` returns a clear service error when no API key is configured; the key is never returned to the extension.

### Serve the controlled page

In a second terminal from the repository root:

```powershell
node scripts/serve-test-pages.mjs
```

The page server listens on `http://127.0.0.1:4173` by default. Open [`http://127.0.0.1:4173/obscura-demo.html`](http://127.0.0.1:4173/obscura-demo.html) after loading the extension.

### Build and load the extension

From `extension/`:

```powershell
cd extension
npm install
npm run build:chrome
```

In Chrome, open `chrome://extensions`, enable Developer mode, choose **Load unpacked**, and select `extension/dist`. For Firefox, run:

```powershell
npm run build:firefox
```

Then load `extension/dist/manifest.json` from `about:debugging#/runtime/this-firefox`.

The build copies manifests, popup assets, model/runtime assets, branding, and icons into `extension/dist`; generated files are not the source of truth.

### Run the demo

Open the controlled page and click **Run private demo** in the Obscura popup:

1. The extension captures the active page locally.
2. Local visual perception runs.
3. PII regions are detected locally.
4. The screenshot is redacted locally and previewed.
5. Only sanitized image data, the instruction, and safe UI metadata go to the local backend.
6. The backend returns a structured action.
7. The extension validates and executes that action locally.

The values and page are synthetic. This is a controlled demonstration and regression fixture, not unrestricted browser automation. During a live run, treat provider reasoning and browser execution as environment-dependent stages that should be checked from the popup status panel rather than assumed from a successful build.

## Build and testing

Extension commands are defined in [`extension/package.json`](extension/package.json):

```powershell
cd extension
npm run typecheck
npm test
npm run build:chrome
npm run build:firefox
```

`npm test` runs the extension TypeScript/build checks and configured Node-based tests. Backend tests run from `backend/`:

```powershell
cd backend
python -m pytest
```

Training and dataset tests, when the training environment is installed, run from the repository root:

```powershell
python -m pytest training/tests
```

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

## Training and evaluation

The training pipeline remains available for reproducible experimentation. The retained YOLOX-Nano candidate was trained on the audited real ScreenParse pilot, while YOLOS-tiny remains available as the generic baseline.

The pilot contains 253 unique screenshots from 253 domains, split 182 train / 35 validation / 36 test, with 4,187 accepted mapped objects. The audit recorded 305 invalid out-of-bounds source annotations and 3 duplicate image hashes; invalid annotations were retained in the audit record and excluded from training rather than silently discarded.

Class-aware and uniform-sampling controls were evaluated on the same held-out split. The latest uniform-sampling control reached:

| Metric | Held-out result |
|---|---:|
| Precision | 25.65% |
| Recall | 26.11% |
| F1 | 25.87% |

This was a research checkpoint and did not justify a 10K–50K dataset scale-up. The current recommendation is to use the existing models for the internal demo and treat detector quality, taxonomy, and generalization as future engineering work.

Detailed records are available in:

- [`docs/training/dataset.md`](docs/training/dataset.md)
- [`docs/training/taxonomy.md`](docs/training/taxonomy.md)
- [`docs/training/model-training.md`](docs/training/model-training.md)
- [`docs/evaluation/model-results.md`](docs/evaluation/model-results.md)

## Known limitations and future work

- The primary demo is controlled and synthetic.
- The current UI detector has limited accuracy and generalization on arbitrary web layouts.
- Visual inference latency and browser resource use remain under evaluation.
- Local PII coverage is deterministic and narrower than a full visual privacy system.
- OCR, sensitive visual-region detection, redaction verification, richer fusion, generalized planning, and broader action coverage are not implemented.
- The reasoning model is available only through the explicitly configured local backend; this is not a cloud-independent or production deployment.
- Page content is untrusted, so future agent work must preserve the structured-action and prompt-injection boundaries.

## Documentation

- [Project status](docs/project-status.md)
- [Architecture overview](docs/architecture/overview.md)
- [Privacy boundary](docs/privacy/boundary.md)
- [Internal-round demo notes](docs/demo/internal-round.md)
- [Threat model](docs/threat-model/threat-model.md)

## SIH context

Obscura is being developed for SIH26171, “On-device Visual Perception for Light-weight Browser Agents.” Its current contribution is a browser-side perception and privacy boundary with an observable local-sanitization-to-structured-action demo. The next major engineering steps are to improve real web UI detection and broaden local privacy coverage without weakening the rule that unsanitized screenshots and raw page values remain local.
