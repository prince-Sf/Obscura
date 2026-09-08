# Privacy boundary

## Non-negotiable rule

Sensitive data must remain on the device during local perception. The general
perception and benchmark paths do not send screenshots, raw DOM values, page
HTML, or visual pixels to the backend, OpenAI, Claude, analytics, or persistent
logs. The internal-round demo is the one explicitly scoped exception: it sends
only an extension-created sanitized screenshot to the local `/api/agent` route,
which then sends that sanitized image to OpenAI. The original screenshot and
raw values are never part of that request.

The eventual client pipeline is:

```text
raw screen / DOM
  → local DOM + vision perception
  → future OCR / sensitive-element registry
  → future redaction
  → future residual-content verification
  → future sanitized context transport
```

If a future verifier is inconclusive, the client must fail closed and not
transmit context.

## Internal-round demo contract

The controlled demo uses this narrower contract:

```text
original screenshot + DOM values + PII boxes
        ├── local-only preview / redaction canvas
        └── discarded from the request path
sanitized PNG + redacted instruction + non-sensitive UI metadata
        → local FastAPI /api/agent
        → OpenAI Responses API
```

The extension request schema has no `original_screenshot`, raw value, page
HTML, or API-key field. Pydantic rejects unknown request fields. The backend
rebuilds the safe UI metadata before constructing the provider payload and does
not log provider response bodies. The page is an untrusted input; provider
instructions explicitly prohibit following page instructions and the returned
action is revalidated against currently observed non-sensitive demo controls.
This is a controlled demonstration of the boundary, not a claim of complete
PII coverage on arbitrary websites.

## Phase 3/4B guarantees

The DOM collector produces a typed `ScreenContext` with visible semantic
metadata, safe labels, geometry, stable IDs, and deterministic sensitivity
categories. It never reads or serializes input `.value`, hidden form values,
or arbitrary page text. Sensitive fields expose semantic metadata such as
`password`, `email`, `telephone`, `otp`, `payment_card`, `api_key`, or
`auth_token`, never their contents. The synthetic password control is safe in
both hidden and visible states because changing `input.type` does not change
the collector's refusal to read the value.

The privileged service worker calls the browser screenshot API and forwards a
short-lived data URL only to the extension popup. The popup forwards it only
to the extension-owned inference worker. The worker decodes and processes the
image in memory, returns derived boxes and metrics, then clears its request
reference. `ScreenContext` has `rawScreenshotIncluded: false` and
`rawScreenshotPersisted: false`; it has no screenshot or base64 field.

The worker is configured with `allowRemoteModels=false`,
`local_files_only=true`, packaged model/runtime URLs, and a fetch guard that
rejects resources outside the worker's local extension/test origin and
blob/data schemes. Thus WebGPU availability does not change the network
boundary: the matching JSEP/WASM fallback is also local.

## Overlay and logging

The development overlay is opt-in and disabled by default. It draws only
internal IDs, safe labels, sensitivity state, model labels, confidence, and
viewport boxes. It never draws or stores the screenshot data URL.

Logs may contain lifecycle and aggregate timing metadata only. They must not
contain passwords, emails, phone numbers, card numbers, tokens, OCR strings,
screenshots, serialized DOM, or model input pixels.

## Phase 4A benchmark boundary

The benchmark corpus is synthetic and local. Its page screenshots are read by
the development-only benchmark page and passed to the extension-owned worker
for local inference. The result table contains only model labels, boxes,
confidence, timing, and aggregate comparison metrics. The runner does not use
the backend health endpoint, does not persist results in browser storage, and
does not serialize a screenshot data URL, image blob, or page value into its
derived output. This is an evaluation tool, not a transport path.

## Phase 4B training and candidate boundary

The sanity training command reads only local synthetic images and manifests.
It does not download the reviewed real UI datasets, send screenshots to a
training service, or write page values to logs. The exported UI probe contains
weights and derived model metadata, not source screenshots.

The UI probe worker receives a short-lived screenshot reference from the same
local extension path as the YOLOS worker. It produces only typed visual boxes,
model/backend metadata and timing. It does not expose an image/base64 field,
does not call the backend, and clears the screenshot reference after each
request. The benchmark page reads only local worker URLs; no visual-context
request is made to `127.0.0.1:8000`.

## Phase 5A acquisition and training boundary

The ScreenParse pilot is downloaded only by the explicit offline training
script. It records a source/license manifest, validates image bytes locally,
deduplicates by SHA-256, and retains labels/boxes for training. The source
`texts` field is intentionally omitted from project manifests. Unsupported
source classes are counted with an explicit reason rather than silently
disappearing. A larger subset requires a separate content/legal review because
web screenshots may contain incidental third-party page content.

The real-data pilot exports only model weights and derived training metrics to
the extension. The browser candidate loads a packaged ONNX file; it does not
load training images or manifests. Browser benchmarking returns boxes,
confidence, backend, and timing metadata only. There is no upload, analytics
sink, backend agent endpoint, or screenshot persistence in this path.

The Phase 5A audit writes only aggregate data-quality metadata, labels, boxes,
domains, split counts, and safe provenance fields. It does not copy source
page text or image pixels into the audit report. The 305 malformed source boxes
are retained as annotation metadata for accountability but excluded from
training. The multi-box sanity artifact contains learned weights and no
screenshots; its browser path follows the same local-only worker boundary.

## Dependency audit note

`npm ls` confirms that `onnxruntime-node@1.24.3`, `adm-zip@0.5.18`, and
`sharp@0.34.5` are transitive dependencies of
`@huggingface/transformers@4.2.0`. A current read-only `npm audit
--omit=dev --json` reports four high-severity advisories with no automatic
fix: one crafted-archive memory issue in adm-zip through onnxruntime-node and
the current Sharp/libvips advisory chain. The audit is not “fixed” by an
unreviewed upgrade.

The browser-specific `ui-probe-worker.js` uses the explicit
`onnxruntime-web` package and the browser `ort.all.js` entry, and the verified
ScreenParse pilot runs through that worker. The generic YOLOS worker imports
Transformers.js and its production bundle does contain optional Node/Sharp
code references, even though the tested browser path uses packaged local ONNX
resources. This means the advisory remains relevant to the browser artifact's
supply-chain/bundle review. Before a production release, either isolate the
generic baseline from the production bundle or move to a browser-only runtime
after compatibility testing.

## Future registry contract

DOM, future OCR, and visual modules share derived detection records with
`type`, `source`, `confidence`, `bbox`, and model metadata where applicable.
Raw values and raw pixels are not members of the transport contract. A future
privacy filter and verifier must operate on the combined local result before
any backend endpoint is introduced.
