# Internal-round demo

This is a controlled, demo-scoped pipeline for SIH26171. It demonstrates the
privacy boundary without claiming that the current YOLOX-Nano detector is a
production UI detector.

```text
page → local capture/DOM → local YOLOX + local PII regions
     → local canvas redaction → sanitized PNG
     → local FastAPI → OpenAI structured action
     → local validation → controlled DOM action
```

## Setup

From the repository root:

```powershell
$env:OPENAI_API_KEY = "<your-key>"
$env:OPENAI_MODEL = "gpt-4.1-mini"
training\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
node scripts/serve-test-pages.mjs
cd extension
npm run build:chrome
```

Load `extension/dist` in Chrome, open
`http://127.0.0.1:4173/obscura-demo.html`, and open the Obscura popup. Use
`Click Update Profile` and click **Run private demo**.

## What is demonstrated

- The service worker captures the visible tab using the existing privileged
  screenshot adapter.
- The existing YOLOX-Nano worker runs locally; its quality remains an honest
  development limitation.
- The content script returns only PII region type and viewport CSS-pixel box.
  It never returns field values.
- The popup redacts the screenshot locally and shows both local previews.
- The request contains only `instruction`, `sanitized_image`, and bounded
  non-sensitive UI metadata.
- The backend keeps `OPENAI_API_KEY` server-side and requests strict JSON.
- The content script validates the action against the current controlled DOM;
  it does not accept selectors, URLs, JavaScript, or arbitrary code.

The status panel is truthful: backend/reasoning/action states remain
unavailable when FastAPI or the provider key is unavailable. The demo does not
provide a fake fallback success.

## Boundaries and limitations

This is not general PII detection, OCR, redaction verification, autonomous
browsing, or a production action planner. The page uses synthetic values and
stable demo IDs for reliable presentation. Users should not enter real secrets
into the fixture. The screenshot is sent outside the browser only after local
redaction, as requested for this internal-round demonstration.
