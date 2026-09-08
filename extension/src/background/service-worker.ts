import type {
  BackendCheckResponse,
  BackendHealthResponse,
  ExtensionStatus,
  InspectActiveTabResponse,
  LocalPiiResponse,
  ObscuraMessage,
  ObserveActiveTabResponse,
  ScreenContextResponse,
  VisualDetection,
} from "../shared/types";
import { captureVisibleTab } from "../capture/screenshot-adapter";

const extensionApi = (globalThis as unknown as {
  chrome?: ExtensionBrowserApi;
  browser?: ExtensionBrowserApi;
}).chrome ?? (globalThis as unknown as {
  browser?: ExtensionBrowserApi;
}).browser;

const backendHealthUrl = "http://127.0.0.1:8000/api/health";

function isObscuraMessage(value: unknown): value is ObscuraMessage {
  return (
    typeof value === "object" &&
    value !== null &&
    "type" in value &&
    typeof value.type === "string"
  );
}

function getStatus(): ExtensionStatus {
  const version = extensionApi?.runtime.getManifest().version ?? "unknown";
  return {
    phase: "phase-5b",
    extensionVersion: version,
    privacyPipeline: "dom-and-vision-local",
    message:
      "DOM and visual perception run locally. External context transfer remains disabled.",
  };
}

async function activeTab(): Promise<ExtensionTab | undefined> {
  const tabs = await extensionApi?.tabs.query({
    active: true,
    currentWindow: true,
  });
  return tabs?.[0];
}

async function inspectTab(tab: ExtensionTab): Promise<InspectActiveTabResponse> {
  const tabId = tab.id;
  if (typeof tabId !== "number") {
    return { ok: false, message: "No active tab is available." };
  }

  try {
    const response = (await extensionApi?.tabs.sendMessage(tabId, {
      type: "GET_SCREEN_CONTEXT",
    })) as ScreenContextResponse | undefined;
    return response?.ok && response.context
      ? { ok: true, context: response.context }
      : { ok: false, message: response?.message ?? "Local perception returned no context." };
  } catch {
    return {
      ok: false,
      message: "This page does not allow an Obscura content probe.",
    };
  }
}

async function inspectActiveTab(): Promise<InspectActiveTabResponse> {
  const tab = await activeTab();
  if (!tab) return { ok: false, message: "No active tab is available." };
  return inspectTab(tab);
}

async function collectLocalPii(): Promise<LocalPiiResponse> {
  const tab = await activeTab();
  if (!tab || typeof tab.id !== "number") return { ok: false, message: "No active tab is available." };
  try {
    const response = (await extensionApi?.tabs.sendMessage(tab.id, {
      type: "COLLECT_LOCAL_PII",
    })) as LocalPiiResponse | undefined;
    return response?.ok ? response : { ok: false, message: response?.message ?? "Local PII detection returned no regions." };
  } catch {
    return { ok: false, message: "This page does not allow local PII detection." };
  }
}

async function executeAgentAction(message: Extract<ObscuraMessage, { type: "EXECUTE_AGENT_ACTION" }>): Promise<unknown> {
  const tab = await activeTab();
  if (!tab || typeof tab.id !== "number") return { ok: false, message: "No active tab is available." };
  try {
    return await extensionApi?.tabs.sendMessage(tab.id, {
      type: "EXECUTE_AGENT_ACTION",
      action: message.action,
    });
  } catch {
    return { ok: false, message: "The active page rejected the local action." };
  }
}

/** Capture and inspect only in privileged extension contexts. */
async function observeActiveTab(): Promise<ObserveActiveTabResponse> {
  const tab = await activeTab();
  if (!tab || typeof tab.id !== "number") {
    return { ok: false, message: "No active tab is available." };
  }

  const contextResult = await inspectTab(tab);
  if (!contextResult.ok || !contextResult.context) {
    return contextResult;
  }

  if (!extensionApi) {
    return { ok: false, message: "Extension runtime is unavailable." };
  }

  try {
    const captureStartedAt = performance.now();
    const dataUrl = await captureVisibleTab(extensionApi, tab.windowId);
    return {
      ok: true,
      context: contextResult.context,
      screenshot: {
        dataUrl,
        captureTimeMs: performance.now() - captureStartedAt,
      },
    };
  } catch {
    return {
      ok: false,
      message: "The browser could not capture the active tab locally.",
    };
  }
}

async function toggleDebugOverlay(): Promise<unknown> {
  const tabs = await extensionApi?.tabs.query({
    active: true,
    currentWindow: true,
  });
  const tabId = tabs?.[0]?.id;

  if (typeof tabId !== "number") {
    return { kind: "debug-overlay-error", enabled: false, elementCount: 0 };
  }

  try {
    return await extensionApi?.tabs.sendMessage(tabId, {
      type: "TOGGLE_DEBUG_OVERLAY",
    });
  } catch {
    return { kind: "debug-overlay-error", enabled: false, elementCount: 0 };
  }
}

async function setVisualDetections(visualDetections: VisualDetection[]): Promise<unknown> {
  const tab = await activeTab();
  if (!tab || typeof tab.id !== "number") {
    return { ok: false, message: "No active tab is available." };
  }
  try {
    return await extensionApi?.tabs.sendMessage(tab.id, {
      type: "SET_VISUAL_DETECTIONS",
      visualDetections,
    });
  } catch {
    return { ok: false, message: "This page does not allow visual metadata mapping." };
  }
}

async function checkBackend(): Promise<BackendCheckResponse> {
  try {
    const response = await fetch(backendHealthUrl, {
      method: "GET",
      headers: { Accept: "application/json" },
    });

    if (!response.ok) {
      return { ok: false, message: `Backend returned HTTP ${response.status}.` };
    }

    const health = (await response.json()) as Partial<BackendHealthResponse>;
    if (
      health.status !== "ok" ||
      health.privacy_boundary !== "sanitized-context-only"
    ) {
      return {
        ok: false,
        message: "Backend health response did not meet the Phase 1 contract.",
      };
    }

    return { ok: true, health: health as BackendHealthResponse };
  } catch {
    return {
      ok: false,
      message: "Backend is unreachable. Start FastAPI on 127.0.0.1:8000.",
    };
  }
}

extensionApi?.runtime.onInstalled.addListener(() => {
  // Keep install logs metadata-only. Page content must never enter logs.
  console.info("Obscura extension installed", { phase: "phase-5b" });
});

extensionApi?.runtime.onMessage.addListener(
  (
    message: unknown,
    _sender: { tab?: ExtensionTab },
    sendResponse: (response: unknown) => void,
  ) => {
    if (!isObscuraMessage(message)) {
      return false;
    }

    if (message.type === "GET_STATUS") {
      sendResponse(getStatus());
      return false;
    }

    if (message.type === "INSPECT_ACTIVE_TAB") {
      void inspectActiveTab().then(sendResponse);
      return true;
    }

    if (message.type === "OBSERVE_ACTIVE_TAB") {
      void observeActiveTab().then(sendResponse);
      return true;
    }

    if (message.type === "COLLECT_LOCAL_PII") {
      void collectLocalPii().then(sendResponse);
      return true;
    }

    if (message.type === "CHECK_BACKEND") {
      void checkBackend().then(sendResponse);
      return true;
    }

    if (message.type === "SET_VISUAL_DETECTIONS") {
      void setVisualDetections(message.visualDetections).then(sendResponse);
      return true;
    }

    if (message.type === "TOGGLE_DEBUG_OVERLAY") {
      void toggleDebugOverlay().then(sendResponse);
      return true;
    }

    if (message.type === "EXECUTE_AGENT_ACTION") {
      void executeAgentAction(message).then(sendResponse);
      return true;
    }

    return false;
  },
);
