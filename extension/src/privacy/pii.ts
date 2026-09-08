import type { BoundingBox, LocalPiiRegion, LocalPiiType } from "../shared/types";

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/i;
const PHONE_PATTERN = /^(?:\+?\d[\d\s().-]{6,}\d)$/;
const ALLOWED_TYPES = new Set<LocalPiiType>([
  "email",
  "telephone",
  "password",
  "name",
  "address",
]);

function normalized(value: string): string {
  return value.replace(/\s+/g, " ").trim().toLowerCase();
}

function rectangleFor(element: Element): BoundingBox {
  const rect = element.getBoundingClientRect();
  return {
    x: Math.round(rect.x * 100) / 100,
    y: Math.round(rect.y * 100) / 100,
    width: Math.round(rect.width * 100) / 100,
    height: Math.round(rect.height * 100) / 100,
  };
}

function isVisible(element: Element, documentRef: Document): boolean {
  if (element.hasAttribute("hidden") || element.getAttribute("aria-hidden") === "true") {
    return false;
  }
  let current: Element | null = element;
  while (current) {
    const style = documentRef.defaultView?.getComputedStyle(current);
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
  const rect = element.getBoundingClientRect();
  const width = documentRef.defaultView?.innerWidth ?? Number.POSITIVE_INFINITY;
  const height = documentRef.defaultView?.innerHeight ?? Number.POSITIVE_INFINITY;
  return rect.width > 0 && rect.height > 0 && rect.right > 0 && rect.bottom > 0 && rect.left < width && rect.top < height;
}

function associatedLabel(element: Element, documentRef: Document): string {
  const id = element.getAttribute("id")?.trim();
  if (!id) return "";
  return Array.from(documentRef.querySelectorAll("label"))
    .find((label) => label.getAttribute("for")?.trim() === id)
    ?.textContent ?? "";
}

function explicitType(element: Element): LocalPiiType | null {
  const value = element.getAttribute("data-obscura-pii")?.trim().toLowerCase() ?? "";
  return ALLOWED_TYPES.has(value as LocalPiiType) ? (value as LocalPiiType) : null;
}

/**
 * Classify a field locally. The value is read only inside this function and
 * is never returned, logged, or passed to another component.
 */
export function classifyLocalPiiField(element: Element, documentRef: Document): LocalPiiType | null {
  const explicit = explicitType(element);
  if (explicit) return explicit;

  const input = element as HTMLInputElement | HTMLTextAreaElement;
  const type = (element.getAttribute("type") ?? "").toLowerCase();
  const semantic = normalized([
    type,
    element.getAttribute("name") ?? "",
    element.getAttribute("id") ?? "",
    element.getAttribute("autocomplete") ?? "",
    element.getAttribute("aria-label") ?? "",
    element.getAttribute("placeholder") ?? "",
    associatedLabel(element, documentRef),
  ].join(" "));

  if (type === "password" || /\b(password|passcode|pin)\b/.test(semantic)) return "password";
  if (type === "email" || /\b(email|e-mail)\b/.test(semantic)) return "email";
  if (type === "tel" || /\b(phone|telephone|mobile|tel)\b/.test(semantic)) return "telephone";
  if (/\b(address|street|postal|zip|pincode)\b/.test(semantic)) return "address";
  if (/\b(name|full[- ]?name|given[- ]?name|family[- ]?name)\b/.test(semantic)) return "name";

  // Pattern checks remain local to this classifier. They provide a controlled
  // demo fallback for generic text fields without exposing the matched value.
  const value = typeof input.value === "string" ? input.value.trim() : "";
  if (value && EMAIL_PATTERN.test(value)) return "email";
  if (value && PHONE_PATTERN.test(value)) return "telephone";
  return null;
}

/** Collect only region/type metadata. Raw field values never leave the page. */
export function collectLocalPiiRegions(documentRef: Document = document): LocalPiiRegion[] {
  const candidates = Array.from(documentRef.querySelectorAll("input, textarea, [data-obscura-pii]"));
  const regions: LocalPiiRegion[] = [];
  const seen = new Set<Element>();
  for (const element of candidates) {
    if (seen.has(element) || !isVisible(element, documentRef)) continue;
    const type = classifyLocalPiiField(element, documentRef);
    if (!type) continue;
    const bbox = rectangleFor(element);
    if (bbox.width <= 0 || bbox.height <= 0) continue;
    seen.add(element);
    regions.push({ type, bbox, confidence: element.hasAttribute("data-obscura-pii") ? 1 : 0.9, source: "local-dom" });
  }
  return regions;
}

export function redactInstruction(value: string): string {
  return value
    .replace(/\b[^\s@]+@[^\s@]+\.[A-Za-z]{2,}\b/g, "[redacted email]")
    .replace(/\b(?:\+?\d[\d\s().-]{6,}\d)\b/g, "[redacted phone]")
    .replace(/\b(?:\d[ -]?){13,19}\b/g, "[redacted number]")
    .slice(0, 500);
}
