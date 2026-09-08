# Obscura engineering rules

## Scope

Obscura is a local-first browser perception project for SIH26171. The
extension must keep screenshots, raw page values, and future sensitive visual
content on the client until a later, explicitly reviewed privacy-filter stage.

## Privacy invariants

- Never serialize or log raw input values, passwords, page HTML, screenshots,
  image pixels, or source page text.
- Do not add screenshot upload, cloud vision, OpenAI, Claude, OCR, redaction,
  autonomous actions, or agent planning outside the explicitly scoped
  internal-round demo. The demo may send only a client-created sanitized
  screenshot to the local backend; the original screenshot and raw values stay
  local.
- The backend health check is not a visual-context transport path.
- Development overlays may expose derived labels, boxes, IDs, and aggregate
  timing only. They are opt-in and disabled by default.

## Architecture

- Reuse the typed contracts in `extension/src/shared/types.ts`.
- Keep DOM, visual, and future OCR sources separate at the perception
  boundary.
- Keep expensive browser inference in the dedicated worker.
- Keep WebGPU preferred with a packaged WASM fallback.
- Keep the YOLOS-tiny baseline and older probe artifacts available for
  comparison; do not silently promote an experimental model.

## Training and data

- Treat downloaded web screenshots as local, sensitive development data.
- Do not download an entire public dataset without an explicit storage and
  licensing review.
- Keep provenance, revision limitations, filtering, duplicates, invalid-box
  decisions, class mappings, and split strategy in generated reports.
- Use site/domain-aware held-out splits whenever source metadata permits it.
- Synthetic pages are regression fixtures, not a substitute for real web UI
  training data.

## Verification

Before claiming a detector is usable, run the relevant Python tests, extension
typecheck/build, ONNX graph validation, and browser benchmark. Report
unmeasured browser resource values as unavailable rather than inventing them.
