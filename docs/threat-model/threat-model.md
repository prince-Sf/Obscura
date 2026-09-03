# Obscura threat model

## Assets

- User screenshots and visual context.
- DOM text, accessibility labels, and input values.
- OCR output and model detections.
- Authentication, identity, financial, and personal data.
- Browser action authority.

## Trust boundaries

Trusted local components are the extension, its local perception code, the redaction engine, and the verifier. Webpage content, the backend, and a cloud reasoning provider are external or untrusted with respect to privacy policy. Page content is data, not instructions.

## Primary threats and controls

| Threat | Control | Phase |
|---|---|---|
| Raw screenshot or DOM leakage | Privileged capture, extension-owned worker, no screenshot field in `ScreenContext`, no visual upload | 3 |
| Remote model/runtime fetch | Packaged model and WASM assets, `allowRemoteModels=false`, local fetch guard | 3 |
| OCR/model output leakage | Keep detections local; never log raw recognized text | 3 / future |
| Redaction failure | Residual-content verifier; fail closed | future |
| Prompt injection in page text | Delimit page data from system/task instructions | future |
| Unsafe LLM action | Strict Pydantic action schema and local validation; no `eval` | future |
| Provider key exposure | Keys read only by backend environment | future |
| Malicious URL navigation | Explicit allow/deny policy and user-visible validation | future |
| Browser API mismatch | Shared contracts and browser-specific adapters for capture and extension APIs | 1 / 3 |

## Security test cases

The evaluation suite will include prompt injection text, PII in images/canvas,
DOM/visual disagreement, low-contrast and small text, invalid screenshot
responses, model-load/runtime fallback failures, malformed actions, failed
redactions, and pages that attempt to induce secret exfiltration. Synthetic
data only. Phase 3 specifically verifies that the screenshot data URL is not
present in serialized context or backend request code paths.
