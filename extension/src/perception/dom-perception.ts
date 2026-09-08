import type {
  AriaMetadata,
  BoundingBox,
  ElementCoordinates,
  ElementKind,
  ScreenContext,
  ScreenDetection,
  ScreenElement,
  SensitivityClassification,
  SensitivityType,
} from "../shared/types";

const USEFUL_ELEMENT_SELECTOR = [
  "button",
  "a",
  "input",
  "textarea",
  "select",
  "img",
  "h1",
  "h2",
  "h3",
  "h4",
  "h5",
  "h6",
  "label",
  "form",
  "[role=button]",
  "[role=link]",
  "[role=checkbox]",
  "[role=radio]",
  "[role=tab]",
  "[role=menuitem]",
  "[role=combobox]",
  "[role=switch]",
  "[role=menuitemcheckbox]",
  "[role=menuitemradio]",
  "[contenteditable=true]",
].join(",");

// These substitutions protect obvious PII that could appear in a control
// label or placeholder while keeping the label useful to later reasoning.
const SENSITIVE_TEXT_PATTERNS: Array<[RegExp, string]> = [
  [/\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/gi, "[redacted email]"],
  [/\b(?:\+?\d[\d\s().-]{6,}\d)\b/g, "[redacted phone]"],
  [/\b(?:\d[ -]?){13,19}\b/g, "[redacted card]"],
  [/\b(?:sk|pk|api|token|bearer)[_-]?[a-z0-9._-]{12,}\b/gi, "[redacted secret]"],
];

const elementIds = new WeakMap<Element, string>();
const elementRegistry = new Map<string, Element>();
let nextElementNumber = 1;
let debugOverlay: HTMLElement | null = null;

function getExtensionElementId(element: Element): string {
  const existing = elementIds.get(element);
  if (existing) return existing;

  const id = `obscura-element-${String(nextElementNumber).padStart(3, "0")}`;
  nextElementNumber += 1;
  elementIds.set(element, id);
  return id;
}

function normalizedAttribute(element: Element, name: string): string {
  return element.getAttribute(name)?.trim() ?? "";
}

function normalizedTagName(element: Element): string {
  return element.tagName.toLowerCase();
}

function inputType(element: Element): string {
  return normalizedTagName(element) === "input"
    ? normalizedAttribute(element, "type").toLowerCase() || "text"
    : "";
}

function autocompleteTokens(element: Element): string[] {
  return normalizedAttribute(element, "autocomplete")
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
}

function elementLabelText(element: Element, documentRef?: Document): string {
  const documentForLookup = documentRef ?? element.ownerDocument;
  const id = normalizedAttribute(element, "id");
  if (id && documentForLookup) {
    const labels = Array.from(documentForLookup.querySelectorAll("label"));
    const associatedLabel = labels.find(
      (label) => normalizedAttribute(label, "for") === id,
    );
    if (associatedLabel?.textContent) return associatedLabel.textContent;
  }

  const parent = element.parentElement;
  if (parent && normalizedTagName(parent) === "label" && parent.textContent) {
    return parent.textContent;
  }

  return "";
}

function semanticSource(element: Element, documentRef?: Document): string {
  return [
    normalizedAttribute(element, "type"),
    normalizedAttribute(element, "name"),
    normalizedAttribute(element, "id"),
    normalizedAttribute(element, "role"),
    normalizedAttribute(element, "aria-label"),
    referencedText(element, documentRef ?? element.ownerDocument, "aria-labelledby"),
    normalizedAttribute(element, "placeholder"),
    normalizedAttribute(element, "autocomplete"),
    elementLabelText(element, documentRef),
  ]
    .join(" ")
    .toLowerCase();
}

function classification(
  sensitivityType: SensitivityType,
  confidence: number,
): SensitivityClassification {
  return {
    sensitive: true,
    sensitivityType,
    confidence,
    source: "dom",
  };
}

/** Classify semantic sensitivity without reading an element's value property. */
export function classifySensitivity(
  element: Element,
  documentRef?: Document,
): SensitivityClassification {
  const type = inputType(element);
  const autocomplete = autocompleteTokens(element);
  const semantic = semanticSource(element, documentRef);

  if (type === "password") return classification("password", 1);
  if (autocomplete.includes("one-time-code")) return classification("otp", 1);
  if (autocomplete.includes("cc-number")) return classification("payment_card", 1);
  if (autocomplete.includes("cc-csc") || autocomplete.includes("cc-cvv")) {
    return classification("cvv", 1);
  }
  if (autocomplete.includes("new-password") || autocomplete.includes("current-password")) {
    return classification("password", 1);
  }
  if (autocomplete.includes("username")) return classification("username", 0.95);
  if (autocomplete.includes("email")) return classification("email", 1);
  if (autocomplete.includes("tel")) return classification("telephone", 1);
  if (autocomplete.some((token) => ["name", "given-name", "family-name"].includes(token))) {
    return classification("name", 0.95);
  }
  if (autocomplete.some((token) => ["bday", "bday-day", "bday-month", "bday-year"].includes(token))) {
    return classification("date_of_birth", 0.95);
  }
  if (autocomplete.some((token) => ["street-address", "address-line1", "address-line2", "postal-code"].includes(token))) {
    return classification("address", 0.95);
  }
  if (autocomplete.some((token) => ["cc-exp", "cc-name"].includes(token))) {
    return classification("payment_card", 0.95);
  }

  if (type === "email" || /\b(e-?mail|email address)\b/.test(semantic)) {
    return classification("email", type === "email" ? 1 : 0.9);
  }
  if (type === "tel" || /\b(phone|mobile|telephone|tel)\b/.test(semantic)) {
    return classification("telephone", type === "tel" ? 1 : 0.9);
  }
  if (/\b(pin|passcode)\b/.test(semantic)) return classification("pin", 0.9);
  if (/\b(cvv|cvc)\b/.test(semantic)) return classification("cvv", 0.9);
  if (/\b(otp|one[- ]time|verification code|security code)\b/.test(semantic)) {
    return classification("otp", 0.9);
  }
  if (/\b(api[_ -]?key|secret key|client secret)\b/.test(semantic)) {
    return classification("api_key", 0.9);
  }
  if (/\b(token|auth[-_ ]?token|access[-_ ]?token|refresh[-_ ]?token)\b/.test(semantic)) {
    return classification("auth_token", 0.9);
  }
  if (/\b(card|credit card|debit card|card number|card[_ -]?number)\b/.test(semantic)) {
    return classification("payment_card", 0.85);
  }
  if (/\b(upi|vpa)\b|\bupi[_ -]?id\b/.test(semantic)) return classification("upi_id", 0.9);
  if (/\b(bank|account|iban|routing)\b|\bbank[_ -]?account\b|\baccount[_ -]?number\b/.test(semantic)) {
    return classification("bank_account", 0.85);
  }
  if (/\b(date of birth|dob|birth[- ]?date)\b/.test(semantic)) {
    return classification("date_of_birth", 0.9);
  }
  if (/\b(address|street|postal|zip code|pincode)\b/.test(semantic)) {
    return classification("address", 0.85);
  }
  if (/\b(name|full name|first name|last name|given name|family name)\b/.test(semantic)) {
    return classification("name", 0.85);
  }
  if (/\b(user[- ]?name|login name)\b/.test(semantic)) {
    return classification("username", 0.85);
  }

  // Ordinary controls are not sensitive merely because they are interactive.
  return {
    sensitive: false,
    sensitivityType: null,
    confidence: 0,
    source: "dom",
  };
}

function computedStyleFor(element: Element, documentRef: Document): CSSStyleDeclaration | undefined {
  try {
    return documentRef.defaultView?.getComputedStyle(element);
  } catch {
    return undefined;
  }
}

function hasDisabledAncestor(element: Element): boolean {
  let current: Element | null = element;
  while (current) {
    if (current.hasAttribute("disabled") || normalizedAttribute(current, "aria-disabled") === "true") {
      return true;
    }
    current = current.parentElement;
  }
  return false;
}

/** Return true only when the element intersects the current viewport. */
export function isElementVisible(element: Element, documentRef: Document): boolean {
  if (element.hasAttribute("hidden") || normalizedAttribute(element, "aria-hidden") === "true") {
    return false;
  }
  if (inputType(element) === "hidden") return false;

  let current: Element | null = element;
  while (current) {
    const style = computedStyleFor(current, documentRef);
    if (
      style?.display === "none" ||
      style?.visibility === "hidden" ||
      style?.visibility === "collapse" ||
      Number.parseFloat(style?.opacity ?? "1") <= 0
    ) {
      return false;
    }
    current = current.parentElement;
  }

  const rectangle = element.getBoundingClientRect();
  if (rectangle.width <= 0 || rectangle.height <= 0) return false;

  const viewportWidth = documentRef.defaultView?.innerWidth ?? Number.POSITIVE_INFINITY;
  const viewportHeight = documentRef.defaultView?.innerHeight ?? Number.POSITIVE_INFINITY;
  return (
    rectangle.right > 0 &&
    rectangle.bottom > 0 &&
    rectangle.left < viewportWidth &&
    rectangle.top < viewportHeight
  );
}

function boundingBox(element: Element): BoundingBox {
  const rectangle = element.getBoundingClientRect();
  return {
    x: Math.round(rectangle.x * 100) / 100,
    y: Math.round(rectangle.y * 100) / 100,
    width: Math.round(rectangle.width * 100) / 100,
    height: Math.round(rectangle.height * 100) / 100,
  };
}

function coordinates(box: BoundingBox): ElementCoordinates {
  return {
    centerX: Math.round((box.x + box.width / 2) * 100) / 100,
    centerY: Math.round((box.y + box.height / 2) * 100) / 100,
  };
}

function safeMetadataText(value: string, fallback = ""): string {
  let safe = value.replace(/\s+/g, " ").trim();
  for (const [pattern, replacement] of SENSITIVE_TEXT_PATTERNS) {
    safe = safe.replace(pattern, replacement);
  }
  safe = safe.slice(0, 160);
  return safe || fallback;
}

function inferredKind(element: Element): ElementKind {
  const tagName = normalizedTagName(element);
  const role = normalizedAttribute(element, "role").toLowerCase();
  const type = inputType(element);

  if (role === "button" || tagName === "button") return "button";
  if (role === "link" || tagName === "a") return "link";
  if (tagName === "input") {
    if (type === "password") return "password";
    if (type === "email") return "email";
    if (type === "tel") return "telephone";
    if (["button", "image", "reset", "submit"].includes(type)) return "button";
    if (type === "checkbox" || role === "checkbox") return "checkbox";
    if (type === "radio" || role === "radio") return "radio";
    return "text-input";
  }
  if (tagName === "textarea") return "textarea";
  if (tagName === "select") return "select";
  if (tagName === "img") return "image";
  if (/^h[1-6]$/.test(tagName)) return "heading";
  if (tagName === "label") return "label";
  if (tagName === "form") return "form";
  return "interactive";
}

function inferredRole(element: Element, kind: ElementKind): string {
  const explicitRole = normalizedAttribute(element, "role");
  if (explicitRole) return explicitRole;
  if (["text-input", "email", "telephone", "password", "textarea"].includes(kind)) return "textbox";
  if (kind === "select") return "combobox";
  if (kind === "image") return "img";
  if (kind === "heading") return "heading";
  return kind;
}

function safeAccessibleName(
  element: Element,
  kind: ElementKind,
  classificationResult: SensitivityClassification,
  documentRef: Document,
): string | undefined {
  const ariaLabel = normalizedAttribute(element, "aria-label");
  const referencedLabel = referencedText(element, documentRef, "aria-labelledby");
  const label = elementLabelText(element, documentRef);
  const tagName = normalizedTagName(element);
  const ownText = ["button", "a", "h1", "h2", "h3", "h4", "h5", "h6", "label", "form"].includes(tagName)
    ? element.textContent ?? ""
    : tagName === "img"
      ? normalizedAttribute(element, "alt")
      : "";
  const fallback = classificationResult.sensitive
    ? classificationResult.sensitivityType?.replaceAll("_", " ")
    : kind;
  // Sensitive controls expose only a canonical semantic label. A field label
  // can contain a person's name or an account identifier even when it looks
  // like ordinary DOM metadata.
  if (classificationResult.sensitive) return fallback;
  return safeMetadataText(ariaLabel || referencedLabel || label || ownText, fallback);
}

function referencedText(element: Element, documentRef: Document | undefined, attribute: string): string {
  if (!documentRef) return "";
  const references = normalizedAttribute(element, attribute).split(/\s+/).filter(Boolean);
  return references
    .map((id) => documentRef.getElementById(id)?.textContent ?? "")
    .join(" ");
}

function ariaMetadata(element: Element, sensitive: boolean): AriaMetadata | undefined {
  const aria: AriaMetadata = {};
  const label = normalizedAttribute(element, "aria-label");
  const labelledBy = normalizedAttribute(element, "aria-labelledby");
  const describedBy = normalizedAttribute(element, "aria-describedby");
  const controls = normalizedAttribute(element, "aria-controls");
  if (label && !sensitive) aria.label = safeMetadataText(label);
  if (labelledBy) aria.labelledBy = labelledBy;
  if (describedBy) aria.describedBy = describedBy;
  if (controls) aria.controls = controls;
  for (const [attribute, key] of [
    ["aria-required", "required"],
    ["aria-invalid", "invalid"],
    ["aria-disabled", "disabled"],
    ["aria-expanded", "expanded"],
    ["aria-checked", "checked"],
  ] as const) {
    const value = normalizedAttribute(element, attribute);
    if (value) aria[key] = value === "true";
  }
  return Object.keys(aria).length > 0 ? aria : undefined;
}

function extractElement(
  element: Element,
  documentRef: Document,
): ScreenElement {
  const kind = inferredKind(element);
  const classificationResult = classifySensitivity(element, documentRef);
  const box = boundingBox(element);
  const id = getExtensionElementId(element);
  elementRegistry.set(id, element);

  const result: ScreenElement = {
    id,
    type: kind,
    role: inferredRole(element, kind),
    label: safeAccessibleName(element, kind, classificationResult, documentRef),
    bbox: box,
    coordinates: coordinates(box),
    visible: true,
    enabled: !hasDisabledAncestor(element),
    sensitive: classificationResult.sensitive,
    sensitivityType: classificationResult.sensitivityType,
    confidence: classificationResult.confidence,
    source: "dom",
  };

  const controlledId = normalizedAttribute(element, "data-obscura-id");
  if (/^[a-z0-9][a-z0-9-]{0,79}$/i.test(controlledId)) {
    result.obscuraId = controlledId;
  }

  if (normalizedTagName(element) === "input") result.inputType = inputType(element);
  const placeholder = normalizedAttribute(element, "placeholder");
  const autocomplete = normalizedAttribute(element, "autocomplete");
  if (placeholder && !classificationResult.sensitive) {
    result.placeholder = safeMetadataText(placeholder);
  }
  if (autocomplete) result.autocomplete = autocomplete.toLowerCase().slice(0, 80);
  result.aria = ariaMetadata(element, classificationResult.sensitive);
  return result;
}

function screenDetection(element: ScreenElement): ScreenDetection | undefined {
  if (!element.sensitive || !element.sensitivityType) return undefined;
  return {
    elementId: element.id,
    type: element.sensitivityType,
    bbox: element.bbox,
    confidence: element.confidence,
    source: "dom",
  };
}

/** Collect visible, semantic DOM metadata locally without reading input values. */
export function collectScreenContext(
  documentRef: Document = document,
  capturedAt = new Date(),
): ScreenContext {
  elementRegistry.clear();
  const visibleElements = Array.from(
    documentRef.querySelectorAll(USEFUL_ELEMENT_SELECTOR),
  ).filter((element) => isElementVisible(element, documentRef));
  const elements = visibleElements.map((element) => extractElement(element, documentRef));
  const detections = elements
    .map(screenDetection)
    .filter((detection): detection is ScreenDetection => detection !== undefined);
  const windowRef = documentRef.defaultView;

  return {
    schemaVersion: "1.1",
    timestamp: capturedAt.toISOString(),
    viewport: {
      width: windowRef?.innerWidth ?? 0,
      height: windowRef?.innerHeight ?? 0,
      devicePixelRatio: windowRef?.devicePixelRatio ?? 1,
    },
    page: {
      origin: documentRef.location?.origin && documentRef.location.origin !== "null"
        ? documentRef.location.origin
        : null,
    },
    elements,
    detections,
    visualDetections: [],
    privacy: {
      captureScope: "visible-viewport-dom",
      rawInputValuesIncluded: false,
      rawScreenshotIncluded: false,
      rawScreenshotPersisted: false,
      externalTransmissionAllowed: false,
      visualContextTransmissionAllowed: false,
    },
  };
}

function removeDebugOverlay(documentRef: Document): void {
  const existing = documentRef.querySelector("[data-obscura-debug-overlay]");
  existing?.remove();
  debugOverlay = null;
}

/** Toggle an opt-in development overlay; it is never enabled by default. */
export function toggleDebugOverlay(
  context: ScreenContext,
  documentRef: Document = document,
): { enabled: boolean; elementCount: number; visualDetectionCount?: number } {
  if (debugOverlay || documentRef.querySelector("[data-obscura-debug-overlay]")) {
    removeDebugOverlay(documentRef);
    return { enabled: false, elementCount: 0 };
  }

  const overlay = documentRef.createElement("div");
  overlay.dataset.obscuraDebugOverlay = "true";
  overlay.setAttribute("aria-hidden", "true");
  Object.assign(overlay.style, {
    position: "fixed",
    inset: "0",
    zIndex: "2147483647",
    pointerEvents: "none",
  });

  for (const element of context.elements) {
    const box = documentRef.createElement("div");
    const sensitiveClass = element.sensitive ? "sensitive" : "safe";
    box.className = `obscura-debug-box ${sensitiveClass}`;
    box.textContent = `${element.id} · ${element.type.toUpperCase()} · ${element.sensitive ? "SENSITIVE" : "SAFE"}`;
    Object.assign(box.style, {
      position: "fixed",
      left: `${element.bbox.x}px`,
      top: `${element.bbox.y}px`,
      width: `${element.bbox.width}px`,
      height: `${element.bbox.height}px`,
      boxSizing: "border-box",
      border: element.sensitive ? "2px solid #c78478" : "2px solid #89a38e",
      background: "transparent",
      color: element.sensitive ? "#ffd9d2" : "#dbe9dc",
      font: "10px/1.2 ui-monospace, SFMono-Regular, Consolas, monospace",
      padding: "2px",
      overflow: "hidden",
      textShadow: "0 1px 2px #000",
    });
    overlay.appendChild(box);
  }

  for (const detection of context.visualDetections) {
    const box = documentRef.createElement("div");
    box.className = "obscura-debug-box vision";
    box.textContent = `${detection.id} · ${detection.label.toUpperCase()} · ${Math.round(detection.confidence * 100)}% · VISION`;
    Object.assign(box.style, {
      position: "fixed",
      left: `${detection.bbox.x}px`,
      top: `${detection.bbox.y}px`,
      width: `${detection.bbox.width}px`,
      height: `${detection.bbox.height}px`,
      boxSizing: "border-box",
      border: "2px dashed #86aa91",
      background: "transparent",
      color: "#f1f0ea",
      font: "10px/1.2 ui-monospace, SFMono-Regular, Consolas, monospace",
      padding: "2px",
      overflow: "hidden",
      textShadow: "0 1px 2px #000",
    });
    overlay.appendChild(box);
  }

  (documentRef.body ?? documentRef.documentElement).appendChild(overlay);
  debugOverlay = overlay;
  return {
    enabled: true,
    elementCount: context.elements.length,
    visualDetectionCount: context.visualDetections.length,
  };
}
