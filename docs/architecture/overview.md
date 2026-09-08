# Obscura architecture

## Phase 3 local perception boundary

Phase 3 composes two local sources into one typed context:

```text
active tab
  ├─ content script → DOM metadata + DOM sensitivity detections
  └─ service worker → privileged visible-tab screenshot
                              ↓
                    popup-owned dedicated worker
                    decode → preprocess → YOLOS-tiny → boxes
                              ↓
                    ScreenContext.visualDetections
```

The popup requests `OBSERVE_ACTIVE_TAB`. The service worker queries the
active tab, asks the content script for the DOM-only context, and calls the
browser's privileged `tabs.captureVisibleTab` API. The screenshot data URL is
an internal, short-lived message between extension contexts. It is not put in
`ScreenContext`, storage, logs, analytics, or a backend request.

The popup sends the screenshot to `vision/inference-worker.ts`, which owns
model initialization and inference. A worker keeps the popup responsive. The
worker returns only `VisualDetection[]`, `VisualPerceptionInfo`, and timing
metadata. The screenshot reference is cleared after each request.

## Model and runtime

The first model is `Xenova/yolos-tiny`, using its q4 ONNX artifact. YOLOS is a
real object-detection model that returns spatial boxes and is small enough for
an extension package. It is trained on COCO categories, not UI screenshots,
so this is a spatial foundation rather than a finished UI detector. DOM
semantics remain authoritative for element roles and sensitivity. The model
choice and asset digest are recorded in
`extension/models/Xenova/yolos-tiny/MODEL-ASSET.md`.

Transformers.js is configured with `allowRemoteModels=false`,
`local_files_only=true`, a packaged model path, and a fetch guard that accepts
only extension/blob/data schemes. WebGPU is selected when
`navigator.gpu.requestAdapter()` succeeds. Model initialization retries once
with WASM if a WebGPU session cannot be created. The matching ONNX Runtime
JSEP loader/wasm pair is packaged under `extension/public/runtime/`; the
fallback therefore stays local and does not fall back to a CDN. The Phase 4A
Chrome probe completed WebGPU inference but did not return from the forced
WASM q4 inference within the development timeout, so the fallback remains a
packaged code path requiring follow-up validation rather than a claimed
measured success.

## Context and fusion contracts

`ScreenContext` schema `1.1` preserves the Phase 2 `elements` and DOM
`detections` fields and adds:

- `visualDetections`: derived boxes only; no pixels
- `visualPerception`: model/backend and performance metrics
- privacy flags for screenshot inclusion, persistence, and visual transfer

`createPerceptionResult()` is the explicit DOM + vision boundary. OCR is not
implemented, but a future `ocrDetections` source can be added there without
changing capture or DOM extraction.

## Coordinate system

All boxes exposed in `ScreenContext` are viewport-relative CSS pixels, with
`(0, 0)` at the top-left of the visible page viewport. DOM boxes come directly
from `getBoundingClientRect()`. `captureVisibleTab` returns an image whose
dimensions can be device-pixel-scaled; the worker maps model boxes using the
viewport/image width and height ratios, clamps them to the viewport, and
rounds to two decimals. The same convention is used by the development
overlay.

## Worker lifecycle and resource policy

Observation is explicit and user-triggered; there is no repaint or timer
loop. The popup creates one dedicated worker and reuses its initialized model
for later observations while the popup remains open. Transformers.js browser
cache is enabled for packaged resources. Closing the popup terminates its
worker; the next popup instance lazily initializes again, while cached local
resources avoid external downloads. A future Chrome-specific refinement could
move the worker to an offscreen document, but that is intentionally outside
this MVP to preserve Firefox parity and keep the architecture small.

## Existing Phase 2 modules

- `content/main.ts` handles local messages and retains only derived visual boxes for the overlay.
- `perception/dom-perception.ts` extracts visible useful elements, safe metadata, geometry, stable IDs, and DOM sensitivity.
- `capture/screenshot-adapter.ts` isolates the privileged browser screenshot API.
- `background/service-worker.ts` routes messages and performs only the pre-existing backend health check.
- `popup/` is the operator surface and owns the inference worker.
- `shared/types.ts` contains all cross-component contracts.

Chrome uses a module MV3 service worker; Firefox uses its existing background
script declaration. Browser-specific capture behavior remains behind the
typed adapter.

## Phase 4A evaluation boundary

Phase 4A does not change the runtime perception contract. It adds a
development benchmark page and two pure evaluation modules:

```text
synthetic fixture → fixed viewport PNG + selector annotations
                         ├─ local inference worker → visual detections
                         └─ iframe DOM boxes       → ground truth / DOM comparison
                                      ↓
                           IoU + precision/recall/F1
```

`vision/benchmark.ts` evaluates spatial matches at a configurable IoU
threshold and reports per-class metrics. It never receives image pixels.
`vision/model-catalog.ts` records compatibility evidence for the installed
YOLOS baseline and researched UI-specific candidates. The benchmark page reads
only local synthetic annotations/images and sends screenshots to the same
extension worker; no backend, analytics, storage, or remote model endpoint is
used. It can select a full WebGPU corpus run or an identical one-page WASM
probe, keeping the slow fallback explicit rather than hiding it in an
aggregate.

## Phase 4B training and candidate boundary

The training path is intentionally outside the extension:

```text
licensed subset / synthetic edge cases
          ↓
normalized UI boxes + domain split
          ↓
compact detector training → ONNX checker
          ↓
extension/models/<candidate>/onnx
          ↓
dedicated worker → VisualDetection[]
```

`ui-probe-worker.ts` is the first candidate-specific worker. It uses the same
privileged screenshot message and `VisualDetection`/`VisualPerceptionInfo`
contracts as the YOLOS worker, but loads the checked-in `ui_grid_probe.onnx`
artifact and decodes its ten-class grid output locally. The benchmark selector
can run either worker against the same screenshots and ground truth. This
keeps the candidate comparison fair and leaves a clean place to add a future
real UI-trained detector without changing `ScreenContext`.

The probe was trained only on procedural images and is retained as a pipeline
test, not a production model. The dataset recommendation and domain-gap
analysis are in `docs/training/datasets.md`; the export/preprocessing contract
is in `docs/training/pipeline.md`.

## Phase 5A dataset/training boundary

The bounded real-data path is outside the extension and is reproducible from
`training/scripts/acquire_screenparse.py`:

```text
ScreenParse rows API + signed image assets
        ↓
safe labels/boxes, no source text fields
        ↓
SHA-256 deduplication + image/box validation
        ↓
site-aware train / validation / held-out test split
        ↓
YOLO-format export + compact pilot training
        ↓
ONNX checker → extension/models/screenparse-grid-probe
```

The first real-data artifact uses the existing grid-worker contract so it can
be benchmarked without replacing YOLOS or the procedural probe. It is a
capacity pilot, not a final detector: its one-prediction-per-cell head scored
0% AP50/F1 on the 253-image pilot. The next detector experiment should use a
true compact multi-box architecture after the data subset is scaled and
reviewed.

## Phase 5A hardening and Phase 5B preparation

The training-side hardening boundary is now explicit:

```text
ScreenParse rows API + signed assets
        ↓
bounded domain round-robin selection
        ↓
SHA-256/image/annotation audit
        ↓
validated objects + retained invalid-source trace
        ↓
domain-aware split + class statistics
        ↓
YOLO export / future real detector training
```

The audit rejects the pilot's 305 out-of-bounds boxes from training and
retains all of them in the source trace. It does not synthesize clipped boxes.
The existing grid probe remains a historical one-box-per-cell artifact. The
new sanity path emits three slots per cell and exports `[1,64,45]`; it is only
used to prove the multi-box/checkpoint/ONNX/browser contract before a genuine
compact detector is selected.

## Internal-round controlled demo boundary

The internal demonstration intentionally adds a narrow path around the
existing local perception primitives:

```text
controlled synthetic page
        ↓
service worker capture + content-script DOM context
        ↓
popup-owned YOLOX worker + local DOM PII regions
        ↓
popup-owned canvas redaction (original never in request)
        ↓
POST /api/agent to 127.0.0.1 only
        ↓
backend Responses API call with sanitized_image only
        ↓
strict click/type/scroll/none action
        ↓
content script revalidation + bounded local execution
```

The controlled page exposes `data-obscura-id` attributes solely for demo
grounding. The backend receives only safe UI metadata from non-sensitive
observed elements. The content script reads demo field values only inside the
local PII classifier to decide which regions to redact; it returns region type
and viewport CSS-pixel boxes, never values. Redaction maps viewport CSS pixels
to captured image pixels using the existing width/height ratio contract.

The OpenAI provider adapter uses the Responses API image-input shape and a
strict JSON Schema response. It is not a general browser agent: webpage text
is untrusted, selectors/code/URLs are not part of the action contract, and the
extension validates targets against the current observed non-sensitive DOM.
