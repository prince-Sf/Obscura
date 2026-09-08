import type {
  DebugOverlayResponse,
  ObscuraMessage,
  PagePresence,
  LocalPiiResponse,
  ScreenContext,
  ScreenContextResponse,
  VisualDetection,
} from "../shared/types";
import { collectLocalPiiRegions } from "../privacy/pii";
import { executeSafeAgentAction } from "../actions/safe-action";

const extensionApi = (globalThis as unknown as {
  chrome?: ExtensionBrowserApi;
  browser?: ExtensionBrowserApi;
}).chrome ?? (globalThis as unknown as {
  browser?: ExtensionBrowserApi;
}).browser;

type DomPerceptionModule = typeof import("../perception/dom-perception");
let perceptionModulePromise: Promise<DomPerceptionModule> | undefined;
let latestVisualDetections: VisualDetection[] = [];

/** Load perception code only when requested, keeping page startup light. */
function loadPerceptionModule(): Promise<DomPerceptionModule> {
  if (!extensionApi) return Promise.reject(new Error("Extension runtime unavailable."));
  perceptionModulePromise ??= import(
    extensionApi.runtime.getURL("perception/dom-perception.js")
  ) as Promise<DomPerceptionModule>;
  return perceptionModulePromise;
}

async function collectContext(): Promise<ScreenContext> {
  const perception = await loadPerceptionModule();
  const context = perception.collectScreenContext(document);
  return {
    ...context,
    visualDetections: [...latestVisualDetections],
  };
}

async function collectPagePresence(): Promise<PagePresence> {
  const context = await collectContext();
  return {
    kind: "page-presence",
    ready: document.readyState !== "loading",
    interactiveElementCount: context.elements.filter((element) =>
      [
        "button",
        "link",
        "text-input",
        "password",
        "email",
        "telephone",
        "textarea",
        "select",
        "checkbox",
        "radio",
        "interactive",
      ].includes(element.type),
    ).length,
    formFieldCount: context.elements.filter((element) =>
      [
        "text-input",
        "password",
        "email",
        "telephone",
        "textarea",
        "select",
        "checkbox",
        "radio",
      ].includes(element.type),
    ).length,
  };
}

document.documentElement.dataset.obscuraClient = "phase-5b-ready";

/**
 * Context requests stay in the extension. No handler in this content script
 * calls fetch or forwards the context to the backend.
 */
extensionApi?.runtime.onMessage.addListener(
  (
    message: unknown,
    _sender: { tab?: ExtensionTab },
    sendResponse: (response: unknown) => void,
  ) => {
    const messageType = (message as ObscuraMessage | undefined)?.type;
    if (messageType === "GET_PAGE_PRESENCE") {
      void collectPagePresence()
        .then(sendResponse)
        .catch(() => sendResponse({ kind: "page-presence-error" }));
      return true;
    }

    if (messageType === "GET_SCREEN_CONTEXT") {
      void collectContext()
        .then((context) => sendResponse({ ok: true, context } satisfies ScreenContextResponse))
        .catch((error: unknown) =>
          sendResponse({
            ok: false,
            message: error instanceof Error ? error.message : "Local perception failed.",
          } satisfies ScreenContextResponse),
        );
      return true;
    }

    if (messageType === "COLLECT_LOCAL_PII") {
      try {
        const regions = collectLocalPiiRegions(document);
        sendResponse({ ok: true, regions } satisfies LocalPiiResponse);
      } catch {
        sendResponse({ ok: false, message: "Local PII detection failed." } satisfies LocalPiiResponse);
      }
      return false;
    }

    if (messageType === "EXECUTE_AGENT_ACTION") {
      const actionMessage = message as Extract<ObscuraMessage, { type: "EXECUTE_AGENT_ACTION" }>;
      void collectContext()
        .then((context) => sendResponse(executeSafeAgentAction(actionMessage.action, context, document)))
        .catch(() => sendResponse({ ok: false, message: "The page could not be revalidated locally." }));
      return true;
    }

    if (messageType === "SET_VISUAL_DETECTIONS") {
      const visualMessage = message as Extract<ObscuraMessage, { type: "SET_VISUAL_DETECTIONS" }>;
      latestVisualDetections = Array.isArray(visualMessage.visualDetections)
        ? visualMessage.visualDetections.filter(isVisualDetection).slice(0, 64)
        : [];
      sendResponse({ ok: true, count: latestVisualDetections.length });
      return false;
    }

    if (messageType === "TOGGLE_DEBUG_OVERLAY") {
      void Promise.all([loadPerceptionModule(), collectContext()])
        .then(([perception, context]) => {
          const result = perception.toggleDebugOverlay(context, document);
          sendResponse({ kind: "debug-overlay", ...result } satisfies DebugOverlayResponse);
        })
        .catch(() =>
          sendResponse({
            kind: "debug-overlay-error",
            enabled: false,
            elementCount: 0,
          }),
        );
      return true;
    }

    return false;
  },
);

function isVisualDetection(value: unknown): value is VisualDetection {
  if (typeof value !== "object" || value === null) return false;
  const detection = value as Partial<VisualDetection>;
  return (
    typeof detection.id === "string" &&
    typeof detection.type === "string" &&
    typeof detection.label === "string" &&
    typeof detection.confidence === "number" &&
    typeof detection.model === "string" &&
    typeof detection.modelVersion === "string" &&
    (detection.backend === "webgpu" || detection.backend === "wasm") &&
    detection.source === "vision" &&
    typeof detection.bbox === "object" &&
    detection.bbox !== null
  );
}
