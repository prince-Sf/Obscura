# Obscura project status

## Current checkpoint

**Phase 5A hardening checkpoint — complete after the `chore: harden Phase 5A
dataset pipeline` commit.** The repository has a validated bounded ScreenParse
pilot, explicit provenance and data-quality reporting, and a small true
multi-box sanity detector path. A full Phase 5B training run has not been
started.

## Completed foundations

- Phase 1: extension and FastAPI foundation.
- Phase 2: local DOM perception and privacy-safe `ScreenContext`.
- Phase 3: local screenshot capture and worker-based ONNX inference.
- Phase 4A: YOLOS-tiny generic-object baseline benchmark.
- Phase 4B: UI taxonomy, dataset/model research, and pipeline proof.
- Phase 5A pilot: bounded ScreenParse acquisition, mapping, validation,
  domain-aware splitting, YOLO conversion, and pilot export.

## Evidence checkpoint

The current ScreenParse pilot contains 253 unique screenshots from 253 domains,
split 182 train / 35 validation / 36 test, with 4,187 accepted mapped objects.
There are 305 invalid out-of-bounds source annotations and 3 duplicate image
hashes. All 305 invalid annotations are retained in the raw manifest and audit
report but excluded from training; none is silently dropped.

The ScreenParse Grid Probe has 4,111 parameters and a checked 16,851-byte ONNX
artifact. Its loss decreased, but train/validation/test AP50, precision,
recall, and F1 are all 0%. It remains a capacity/pipeline artifact because its
one-prediction-per-cell head is not a genuine dense multi-box detector.

## Exact next phase

Phase 5B is the first meaningful compact multi-box detector experiment on a
larger, legally reviewed, domain-diverse real web subset. It must preserve the
YOLOS baseline, use held-out domains, export to ONNX, and run through the
existing browser worker with WebGPU/WASM benchmarking.

Do not begin OCR, PII detection, redaction, cloud reasoning, provider
integration, or browser actions as part of Phase 5B.
