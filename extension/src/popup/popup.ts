import type {
  BackendCheckResponse,
  DebugOverlayResponse,
  ExtensionStatus,
  ObserveActiveTabResponse,
  VisualInferenceError,
  VisualInferenceRequest,
  VisualInferenceResult,
  VisualInferenceStatusEvent,
} from "../shared/types";
import { mergeVisualPerception } from "../vision/fusion";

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

function setStatus(element: HTMLElement, state: StatusState, message: string): void {
  element.dataset.state = state;
  const copy = element.querySelector<HTMLElement>(".status-copy");
  if (copy) copy.textContent = message;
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
    phaseElement.textContent = "Phase 4B · UI detector evaluation";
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
void loadStatus();
void loadBackendStatus();
