import type {
  AgentActionExecutionResponse,
  AgentApiResponse,
  BackendCheckResponse,
  DebugOverlayResponse,
  ExtensionStatus,
  LocalPiiResponse,
  ObserveActiveTabResponse,
  VisualInferenceError,
  VisualInferenceRequest,
  VisualInferenceResult,
  VisualInferenceStatusEvent,
} from "../shared/types";
import { mergeVisualPerception } from "../vision/fusion";
import { requestAgent } from "../agent/agent-client";
import { validateAgentAction } from "../actions/safe-action";
import { redactScreenshot } from "../privacy/redact";

const extensionApi = (globalThis as unknown as {
  chrome?: ExtensionBrowserApi;
  browser?: ExtensionBrowserApi;
}).chrome ?? (globalThis as unknown as {
  browser?: ExtensionBrowserApi;
}).browser;

const statusElement = document.querySelector<HTMLElement>("#status")!;
const backendElement = document.querySelector<HTMLElement>("#backend")!;
const pageElement = document.querySelector<HTMLElement>("#page")!;
const visionElement = document.querySelector<HTMLElement>("#vision")!;
const phaseElement = document.querySelector<HTMLElement>("#phase")!;
const debugStatusElement = document.querySelector<HTMLElement>("#debug-status")!;
const inspectButton = document.querySelector<HTMLButtonElement>("#inspect")!;
const debugButton = document.querySelector<HTMLButtonElement>("#debug")!;
const demoInstruction = document.querySelector<HTMLInputElement>("#demo-instruction")!;
const demoButton = document.querySelector<HTMLButtonElement>("#demo-run")!;
const piiElement = document.querySelector<HTMLElement>("#pii")!;
const redactionElement = document.querySelector<HTMLElement>("#redaction")!;
const reasoningElement = document.querySelector<HTMLElement>("#reasoning")!;
const actionElement = document.querySelector<HTMLElement>("#action")!;
const demoMessageElement = document.querySelector<HTMLElement>("#demo-message")!;
const originalPreview = document.querySelector<HTMLImageElement>("#original-preview")!;
const sanitizedPreview = document.querySelector<HTMLImageElement>("#sanitized-preview")!;
const piiSummary = document.querySelector<HTMLElement>("#pii-summary")!;
const networkSummary = document.querySelector<HTMLElement>("#network-summary")!;
const actionSummary = document.querySelector<HTMLElement>("#action-summary")!;
const originalPreviewTrigger = document.querySelector<HTMLButtonElement>("#original-preview-trigger")!;
const sanitizedPreviewTrigger = document.querySelector<HTMLButtonElement>("#sanitized-preview-trigger")!;
const previewDialog = document.querySelector<HTMLDialogElement>("#preview-dialog")!;
const previewTitle = document.querySelector<HTMLElement>("#preview-title")!;
const previewResetZoom = document.querySelector<HTMLButtonElement>("#preview-reset-zoom")!;
const previewImage = document.querySelector<HTMLImageElement>("#preview-image")!;
const previewClose = document.querySelector<HTMLButtonElement>("#preview-close")!;

type StatusState =
  | "checking"
  | "ready"
  | "connected"
  | "observed"
  | "running"
  | "complete"
  | "error"
  | "neutral";

type VisionWorkerMessage =
  | VisualInferenceStatusEvent
  | VisualInferenceResult
  | VisualInferenceError;

interface PendingInference {
  resolve: (result: VisualInferenceResult) => void;
  reject: (error: Error) => void;
  onStatus: (event: VisualInferenceStatusEvent) => void;
}

let visionWorker: Worker | undefined;
let nextRequestNumber = 1;
const pendingInferences = new Map<string, PendingInference>();

function setDemoMessage(message: string, error = false): void {
  demoMessageElement.textContent = message;
  demoMessageElement.dataset.state = error ? "error" : "neutral";
}

function setStatus(element: HTMLElement, state: StatusState, message: string): void {
  element.dataset.state = state;
  const copy = element.querySelector<HTMLElement>(".status-copy");
  if (copy) copy.textContent = message;
}

function openScreenshotPreview(source: HTMLImageElement, title: string): void {
  const sourceUrl = source.getAttribute("src");
  if (!sourceUrl) return;
  setPreviewZoomed(false);
  previewTitle.textContent = title;
  previewImage.alt = title;
  previewImage.setAttribute("aria-label", `Zoom ${title.toLowerCase()}`);
  previewImage.src = sourceUrl;
  previewDialog.showModal();
}

function setPreviewZoomed(zoomed: boolean): void {
  previewImage.classList.toggle("is-zoomed", zoomed);
  previewResetZoom.hidden = !zoomed;
}

function closeScreenshotPreview(): void {
  if (previewDialog.open) previewDialog.close();
  setPreviewZoomed(false);
  previewImage.removeAttribute("src");
}

async function sendMessage<T>(message: unknown): Promise<T> {
  if (!extensionApi) throw new Error("WebExtension runtime is unavailable.");
  return (await extensionApi.runtime.sendMessage(message)) as T;
}

function isVisionWorkerMessage(value: unknown): value is VisionWorkerMessage {
  if (typeof value !== "object" || value === null) return false;
  const message = value as Partial<VisionWorkerMessage>;
  return (
    (message.type === "VISION_STATUS" ||
      message.type === "VISION_RESULT" ||
      message.type === "VISION_ERROR") &&
    typeof message.requestId === "string"
  );
}

function ensureVisionWorker(): Worker {
  if (visionWorker) return visionWorker;
  if (!extensionApi) throw new Error("WebExtension runtime is unavailable.");

  const worker = new Worker(
    extensionApi.runtime.getURL("vision/inference-worker.js"),
    { type: "module" },
  );
  worker.addEventListener("message", (event: MessageEvent<unknown>) => {
    if (!isVisionWorkerMessage(event.data)) return;
    const message = event.data;
    const pending = pendingInferences.get(message.requestId);
    if (!pending) return;

    if (message.type === "VISION_STATUS") {
      pending.onStatus(message);
      return;
    }
    pendingInferences.delete(message.requestId);
    if (message.type === "VISION_RESULT") {
      pending.resolve(message);
    } else {
      pending.reject(new Error(message.message));
    }
  });
  worker.addEventListener("error", () => {
    const error = new Error("The local visual worker stopped unexpectedly.");
    for (const pending of pendingInferences.values()) pending.reject(error);
    pendingInferences.clear();
    worker.terminate();
    if (visionWorker === worker) visionWorker = undefined;
  });
  visionWorker = worker;
  return worker;
}

function runVisualInference(
  request: VisualInferenceRequest,
  onStatus: (event: VisualInferenceStatusEvent) => void,
): Promise<VisualInferenceResult> {
  const worker = ensureVisionWorker();
  return new Promise((resolve, reject) => {
    const timeoutId = globalThis.setTimeout(() => {
      pendingInferences.delete(request.requestId);
      reject(new Error("Local visual inference timed out."));
    }, 60_000);
    pendingInferences.set(request.requestId, {
      resolve: (result) => {
        globalThis.clearTimeout(timeoutId);
        resolve(result);
      },
      reject: (error) => {
        globalThis.clearTimeout(timeoutId);
        reject(error);
      },
      onStatus,
    });
    worker.postMessage(request);
  });
}

async function loadStatus(): Promise<void> {
  try {
    const status = await sendMessage<ExtensionStatus>({ type: "GET_STATUS" });
    setStatus(statusElement, "ready", `Ready · ${status.phase}`);
    phaseElement.textContent = "Phase 5B · UI detector sanity";
  } catch {
    setStatus(statusElement, "error", "Unavailable");
  }
}

async function loadBackendStatus(): Promise<void> {
  setStatus(backendElement, "checking", "Checking…");
  try {
    const result = await sendMessage<BackendCheckResponse>({ type: "CHECK_BACKEND" });
    setStatus(
      backendElement,
      result.ok ? "connected" : "error",
      result.ok ? `Connected · ${result.health?.version ?? "ready"}` : "Unavailable",
    );
  } catch {
    setStatus(backendElement, "error", "Unavailable");
  }
}

function updateVisionStatus(event: VisualInferenceStatusEvent): void {
  const state: StatusState =
    event.stage === "loading-model"
      ? "checking"
      : event.stage === "inference-running"
        ? "running"
        : event.stage === "complete"
          ? "complete"
          : "ready";
  setStatus(visionElement, state, event.message);
}

async function observePage(): Promise<void> {
  inspectButton.disabled = true;
  setStatus(pageElement, "checking", "Observing locally…");
  setStatus(visionElement, "checking", "Preparing local vision…");
  let screenshotDataUrl = "";

  try {
    const result = await sendMessage<ObserveActiveTabResponse>({
      type: "OBSERVE_ACTIVE_TAB",
    });
    if (!result.ok || !result.context || !result.screenshot) {
      setStatus(pageElement, "error", result.message ?? "Unavailable");
      setStatus(visionElement, "error", "Unavailable");
      return;
    }

    screenshotDataUrl = result.screenshot.dataUrl;
    const request: VisualInferenceRequest = {
      type: "INFER_SCREENSHOT",
      requestId: `vision-request-${nextRequestNumber++}`,
      screenshotDataUrl,
      viewport: result.context.viewport,
      captureTimeMs: result.screenshot.captureTimeMs,
    };
    const visualResult = await runVisualInference(request, updateVisionStatus);
    const context = mergeVisualPerception(
      result.context,
      visualResult.visualDetections,
      visualResult.visualPerception,
    );

    await sendMessage({
      type: "SET_VISUAL_DETECTIONS",
      visualDetections: context.visualDetections,
    });

    const sensitive = context.detections.length;
    setStatus(
      pageElement,
      "observed",
      `Observed · ${context.elements.length} elements · ${sensitive} sensitive`,
    );
    const metrics = visualResult.visualPerception.metrics;
    setStatus(
      visionElement,
      "complete",
      `Complete · ${context.visualDetections.length} detections · ${Math.round(metrics.totalMs)} ms`,
    );
    debugStatusElement.textContent = "Development view · off";
  } catch (error) {
    setStatus(pageElement, "error", "Local observation unavailable");
    setStatus(
      visionElement,
      "error",
      error instanceof Error ? error.message.slice(0, 100) : "Local vision unavailable",
    );
  } finally {
    // The screenshot is never placed in ScreenContext, storage, logs, or a network request.
    screenshotDataUrl = "";
    inspectButton.disabled = false;
  }
}

async function runPrivateDemo(): Promise<void> {
  demoButton.disabled = true;
  setDemoMessage("Capturing and inspecting locally…");
  setStatus(piiElement, "checking", "Detecting locally…");
  setStatus(redactionElement, "checking", "Waiting");
  setStatus(reasoningElement, "checking", "Waiting");
  setStatus(actionElement, "checking", "Waiting");
  actionSummary.textContent = "Waiting for structured action…";
  let originalDataUrl = "";
  try {
    const observed = await sendMessage<ObserveActiveTabResponse>({ type: "OBSERVE_ACTIVE_TAB" });
    if (!observed.ok || !observed.context || !observed.screenshot) {
      throw new Error(observed.message ?? "The active page could not be observed locally.");
    }
    originalDataUrl = observed.screenshot.dataUrl;
    // This preview is extension-local only. It is never placed in the API payload.
    originalPreview.src = originalDataUrl;

    const request: VisualInferenceRequest = {
      type: "INFER_SCREENSHOT",
      requestId: `demo-vision-${nextRequestNumber++}`,
      screenshotDataUrl: originalDataUrl,
      viewport: observed.context.viewport,
      captureTimeMs: observed.screenshot.captureTimeMs,
      modelId: "yolox-nano-screenparse",
    };
    const visualResult = await runVisualInference(request, updateVisionStatus);
    const context = mergeVisualPerception(
      observed.context,
      visualResult.visualDetections,
      visualResult.visualPerception,
    );
    await sendMessage({ type: "SET_VISUAL_DETECTIONS", visualDetections: context.visualDetections });
    const visionMs = Math.round(visualResult.visualPerception.metrics.totalMs);
    setStatus(visionElement, "complete", `Local · YOLOX-Nano · ${visionMs} ms`);
    setStatus(pageElement, "observed", `Observed · ${context.elements.length} elements`);

    const piiResult = await sendMessage<LocalPiiResponse>({ type: "COLLECT_LOCAL_PII" });
    if (!piiResult.ok || !piiResult.regions) throw new Error(piiResult.message ?? "Local PII detection failed.");
    setStatus(piiElement, "complete", `${piiResult.regions.length} regions · local`);
    const redactionLabels = [...new Set(piiResult.regions.map((region) =>
      region.type.replaceAll("_", " ").replace(/\b\w/g, (character) => character.toUpperCase()),
    ))];
    piiSummary.textContent = redactionLabels.length > 0
      ? redactionLabels.map((label) => `✓ ${label} redacted locally`).join("\n")
      : "No sensitive regions detected locally.";

    const redacted = await redactScreenshot(originalDataUrl, piiResult.regions, observed.context.viewport);
    sanitizedPreview.src = redacted.sanitizedDataUrl;
    setStatus(redactionElement, "complete", `Complete · ${redacted.redactedRegions} redacted`);
    networkSummary.textContent = "Original screenshot · NEVER SENT\nSanitized screenshot · sent to local backend";

    const actionStartedAt = performance.now();
    setStatus(reasoningElement, "running", "OpenAI · reasoning…");
    setDemoMessage("Only the sanitized screenshot is leaving the extension.");
    const agentResult: AgentApiResponse = await requestAgent(
      demoInstruction.value || "Click Update Profile",
      redacted.sanitizedDataUrl,
      context,
    );
    setStatus(reasoningElement, "complete", `Complete · ${agentResult.model} · ${Math.round(performance.now() - actionStartedAt)} ms`);

    validateAgentAction(agentResult.action, context);
    setStatus(actionElement, "running", "Validating locally…");
    const execution = await sendMessage<AgentActionExecutionResponse>({
      type: "EXECUTE_AGENT_ACTION",
      action: agentResult.action,
    });
    if (!execution.ok) throw new Error(execution.message);
    actionSummary.textContent = `Action returned · ${agentResult.action.action} · ${agentResult.action.target?.value ?? "no target"}`;
    setStatus(actionElement, "complete", "Executed locally");
    setDemoMessage(`${agentResult.action.action.toUpperCase()} validated and executed locally.`);
  } catch (error) {
    const message = error instanceof Error ? error.message : "The private demo could not complete.";
    setDemoMessage(message.slice(0, 180), true);
    for (const element of [piiElement, redactionElement, reasoningElement, actionElement]) {
      if (element.dataset.state === "checking" || element.dataset.state === "running") setStatus(element, "error", "Unavailable");
    }
  } finally {
    // Drop local JS references. The two previews remain visible only in this
    // ephemeral extension popup and are cleared on the next run/close.
    originalDataUrl = "";
    demoButton.disabled = false;
  }
}

async function toggleDebugOverlay(): Promise<void> {
  debugButton.disabled = true;
  try {
    const result = await sendMessage<DebugOverlayResponse>({ type: "TOGGLE_DEBUG_OVERLAY" });
    if (result.kind !== "debug-overlay") {
      debugStatusElement.textContent = "Development view · unavailable";
      return;
    }
    debugButton.textContent = result.enabled ? "Hide element map" : "Show element map";
    debugStatusElement.textContent = result.enabled
      ? `Development view · ${result.elementCount} DOM + ${result.visualDetectionCount ?? 0} vision mapped`
      : "Development view · off";
  } catch {
    debugStatusElement.textContent = "Development view · unavailable";
  } finally {
    debugButton.disabled = false;
  }
}

inspectButton.addEventListener("click", () => void observePage());
debugButton.addEventListener("click", () => void toggleDebugOverlay());
demoButton.addEventListener("click", () => void runPrivateDemo());
originalPreviewTrigger.addEventListener("click", () => openScreenshotPreview(originalPreview, "Original screenshot — retained locally"));
sanitizedPreviewTrigger.addEventListener("click", () => openScreenshotPreview(sanitizedPreview, "Sanitized screenshot — backend input"));
previewClose.addEventListener("click", closeScreenshotPreview);
previewResetZoom.addEventListener("click", () => setPreviewZoomed(false));
previewImage.addEventListener("click", () => setPreviewZoomed(!previewImage.classList.contains("is-zoomed")));
previewImage.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    setPreviewZoomed(!previewImage.classList.contains("is-zoomed"));
  }
});
previewDialog.addEventListener("cancel", closeScreenshotPreview);
previewDialog.addEventListener("click", (event) => {
  if (event.target === previewDialog) closeScreenshotPreview();
});
void loadStatus();
void loadBackendStatus();
