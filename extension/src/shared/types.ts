/** Messages exchanged between popup, service worker, and content script. */

export type ObscuraMessage =
  | { type: "GET_STATUS" }
  | { type: "INSPECT_ACTIVE_TAB" }
  | { type: "CHECK_BACKEND" }
  | { type: "GET_PAGE_PRESENCE" }
  | { type: "GET_SCREEN_CONTEXT" }
  | { type: "COLLECT_LOCAL_PII" }
  | { type: "OBSERVE_ACTIVE_TAB" }
  | { type: "SET_VISUAL_DETECTIONS"; visualDetections: VisualDetection[] }
  | { type: "TOGGLE_DEBUG_OVERLAY" }
  | { type: "EXECUTE_AGENT_ACTION"; action: AgentAction };

export interface ExtensionStatus {
  phase: "phase-5b";
  extensionVersion: string;
  privacyPipeline: "dom-and-vision-local";
  message: string;
}

export interface PagePresence {
  kind: "page-presence";
  ready: boolean;
  interactiveElementCount: number;
  formFieldCount: number;
}

export interface InspectActiveTabResponse {
  ok: boolean;
  context?: ScreenContext;
  message?: string;
}

export interface ScreenshotPayload {
  /** A local-only data URL. It must be consumed and discarded by the caller. */
  dataUrl: string;
  captureTimeMs: number;
}

export interface ObserveActiveTabResponse {
  ok: boolean;
  context?: ScreenContext;
  screenshot?: ScreenshotPayload;
  message?: string;
}

export type ElementKind =
  | "button"
  | "link"
  | "text-input"
  | "password"
  | "email"
  | "telephone"
  | "textarea"
  | "select"
  | "checkbox"
  | "radio"
  | "image"
  | "heading"
  | "label"
  | "form"
  | "interactive";

export type SensitivityType =
  | "password"
  | "email"
  | "telephone"
  | "username"
  | "otp"
  | "pin"
  | "payment_card"
  | "cvv"
  | "bank_account"
  | "upi_id"
  | "api_key"
  | "auth_token"
  | "name"
  | "address"
  | "date_of_birth";

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ElementCoordinates {
  centerX: number;
  centerY: number;
}

export interface AriaMetadata {
  label?: string;
  labelledBy?: string;
  describedBy?: string;
  controls?: string;
  required?: boolean;
  invalid?: boolean;
  disabled?: boolean;
  expanded?: boolean;
  checked?: boolean;
}

export interface SensitivityClassification {
  sensitive: boolean;
  sensitivityType: SensitivityType | null;
  confidence: number;
  source: "dom";
}

export interface ScreenElement {
  id: string;
  /** Optional stable identifier exposed only by the controlled Obscura demo page. */
  obscuraId?: string;
  type: ElementKind;
  role: string;
  label?: string;
  inputType?: string;
  placeholder?: string;
  autocomplete?: string;
  aria?: AriaMetadata;
  bbox: BoundingBox;
  coordinates: ElementCoordinates;
  visible: true;
  enabled: boolean;
  sensitive: boolean;
  sensitivityType: SensitivityType | null;
  confidence: number;
  source: "dom";
}

export interface ScreenDetection {
  elementId: string;
  type: SensitivityType;
  bbox: BoundingBox;
  confidence: number;
  source: "dom";
}

export type InferenceBackend = "webgpu" | "wasm";

export interface VisualDetection {
  id: string;
  type: string;
  label: string;
  confidence: number;
  bbox: BoundingBox;
  source: "vision";
  model: string;
  modelVersion: string;
  backend: InferenceBackend;
}

export interface VisualPerceptionMetrics {
  screenshotCaptureMs: number;
  imageDecodeMs: number;
  preprocessingMs: number;
  modelInitializationMs: number;
  inferenceMs: number;
  postprocessingMs: number;
  totalMs: number;
  imageWidth: number;
  imageHeight: number;
  modelSizeBytes: number;
  modelReused: boolean;
}

export interface VisualPerceptionInfo {
  status: "complete";
  model: string;
  modelVersion: string;
  backend: InferenceBackend;
  metrics: VisualPerceptionMetrics;
}

export type VisualInferenceStatusStage =
  | "loading-model"
  | "model-ready"
  | "inference-running"
  | "complete";

/** Internal popup-to-worker request. The screenshot is consumed in memory only. */
export interface VisualInferenceRequest {
  type: "INFER_SCREENSHOT";
  requestId: string;
  screenshotDataUrl: string;
  /** Optional development benchmark override; normal observation uses capability detection. */
  preferredBackend?: InferenceBackend;
  /** Development model selection; normal popup observation defaults to the sanity artifact. */
  modelId?: "ui-grid-probe" | "screenparse-grid-probe" | "multibox-sanity" | "yolox-nano-screenparse";
  viewport: {
    width: number;
    height: number;
    devicePixelRatio: number;
  };
  captureTimeMs: number;
}

export interface VisualInferenceStatusEvent {
  type: "VISION_STATUS";
  requestId: string;
  stage: VisualInferenceStatusStage;
  message: string;
}

export interface VisualInferenceResult {
  type: "VISION_RESULT";
  requestId: string;
  visualDetections: VisualDetection[];
  visualPerception: VisualPerceptionInfo;
}

export interface VisualInferenceError {
  type: "VISION_ERROR";
  requestId: string;
  message: string;
}

/** Stable fusion boundary for DOM, vision, and future OCR detections. */
export interface PerceptionResult {
  domDetections: ScreenDetection[];
  visualDetections: VisualDetection[];
}

export interface ScreenContext {
  schemaVersion: "1.1";
  timestamp: string;
  viewport: {
    width: number;
    height: number;
    devicePixelRatio: number;
  };
  page: {
    origin: string | null;
  };
  elements: ScreenElement[];
  detections: ScreenDetection[];
  visualDetections: VisualDetection[];
  visualPerception?: VisualPerceptionInfo;
  privacy: {
    captureScope: "visible-viewport-dom" | "visible-viewport-dom-and-screen";
    rawInputValuesIncluded: false;
    rawScreenshotIncluded: false;
    rawScreenshotPersisted: false;
    externalTransmissionAllowed: false;
    visualContextTransmissionAllowed: false;
  };
}

export interface ScreenContextResponse {
  ok: boolean;
  context?: ScreenContext;
  message?: string;
}

export type LocalPiiType = "email" | "telephone" | "password" | "name" | "address";

/** Derived local-only region. It deliberately contains no value or text. */
export interface LocalPiiRegion {
  type: LocalPiiType;
  bbox: BoundingBox;
  confidence: number;
  source: "local-dom";
}

export interface LocalPiiResponse {
  ok: boolean;
  regions?: LocalPiiRegion[];
  message?: string;
}

export type AgentActionName = "click" | "type" | "scroll" | "none";

export interface AgentActionTarget {
  type: "obscura_id" | "text";
  value: string;
}

export interface AgentAction {
  action: AgentActionName;
  target: AgentActionTarget | null;
  text: string | null;
  amount: number | null;
  reason: string;
}

export interface SafeUiContextItem {
  id: string;
  type: string;
  role: string;
  label: string;
  bbox: BoundingBox;
  enabled: boolean;
}

export interface AgentRequestPayload {
  instruction: string;
  sanitized_image: string;
  ui_context: SafeUiContextItem[];
}

export interface AgentApiResponse {
  ok: true;
  action: AgentAction;
  model: string;
  reasoningMs: number;
}

export interface AgentActionExecutionResponse {
  ok: boolean;
  action?: AgentActionName;
  targetId?: string;
  message: string;
}

export interface DebugOverlayResponse {
  kind: "debug-overlay";
  enabled: boolean;
  elementCount: number;
  visualDetectionCount?: number;
}

export interface BackendHealthResponse {
  status: "ok";
  service: string;
  version: string;
  phase: "phase-1";
  privacy_boundary: "sanitized-context-only";
}

export interface BackendCheckResponse {
  ok: boolean;
  health?: BackendHealthResponse;
  message?: string;
}
