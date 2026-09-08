import type {
  AgentAction,
  AgentActionExecutionResponse,
  ScreenContext,
  ScreenElement,
} from "../shared/types";

const CLICKABLE_TYPES = new Set(["button", "interactive"]);
const TYPEABLE_TYPES = new Set(["text-input", "email", "telephone", "textarea"]);
const SAFE_ID_PATTERN = /^[a-z0-9][a-z0-9-]{0,79}$/i;

export interface ValidatedAction {
  action: AgentAction;
  target?: ScreenElement;
}

function targetValue(action: AgentAction): string | null {
  const value = action.target?.value.trim() ?? "";
  return value && value.length <= 120 ? value : null;
}

function resolveSafeTarget(action: AgentAction, context: ScreenContext): ScreenElement | undefined {
  const value = targetValue(action);
  if (!value || !action.target) return undefined;
  if (action.target.type === "obscura_id") {
    if (!SAFE_ID_PATTERN.test(value)) return undefined;
    return context.elements.find((element) => element.obscuraId === value && element.enabled && !element.sensitive);
  }
  const normalizedValue = value.replace(/\s+/g, " ").toLowerCase();
  return context.elements.find((element) =>
    !element.sensitive &&
    element.enabled &&
    element.label?.replace(/\s+/g, " ").trim().toLowerCase() === normalizedValue,
  );
}

/** Validate model output without touching the DOM. */
export function validateAgentAction(action: AgentAction, context: ScreenContext): ValidatedAction {
  if (!action || !["click", "type", "scroll", "none"].includes(action.action)) {
    throw new Error("The server returned an unsupported browser action.");
  }
  if (action.action === "none") return { action };
  if (action.action === "scroll") {
    const amount = action.amount;
    if (action.target !== null || typeof amount !== "number" || !Number.isInteger(amount) || Math.abs(amount) > 800) {
      throw new Error("The requested scroll was outside the safe limit.");
    }
    return { action };
  }

  const target = resolveSafeTarget(action, context);
  if (!target) throw new Error("The requested target is not a safe observed element.");
  if (action.action === "click" && !CLICKABLE_TYPES.has(target.type)) {
    throw new Error("Only observed buttons can be clicked by the demo executor.");
  }
  if (action.action === "type") {
    if (!TYPEABLE_TYPES.has(target.type) || target.sensitive || typeof action.text !== "string" || action.text.length > 200) {
      throw new Error("Typing is limited to non-sensitive observed text fields.");
    }
  }
  return { action, target };
}

function findElementByStableId(documentRef: Document, stableId: string): HTMLElement | undefined {
  return Array.from(documentRef.querySelectorAll<HTMLElement>("[data-obscura-id]"))
    .find((element) => element.dataset.obscuraId === stableId);
}

function findElementForAction(validated: ValidatedAction, documentRef: Document): HTMLElement | undefined {
  const target = validated.target;
  if (!target) return undefined;
  if (validated.action.target?.type === "obscura_id" && target.obscuraId) {
    return findElementByStableId(documentRef, target.obscuraId);
  }
  const expected = target.label?.replace(/\s+/g, " ").trim().toLowerCase();
  if (!expected) return undefined;
  return Array.from(documentRef.querySelectorAll<HTMLElement>("[data-obscura-id]"))
    .find((element) => element.textContent?.replace(/\s+/g, " ").trim().toLowerCase() === expected);
}

/** Execute only a previously validated, bounded action on the controlled page. */
export function executeSafeAgentAction(
  action: AgentAction,
  context: ScreenContext,
  documentRef: Document = document,
): AgentActionExecutionResponse {
  let validated: ValidatedAction;
  try {
    validated = validateAgentAction(action, context);
  } catch (error) {
    return { ok: false, action: action?.action, message: error instanceof Error ? error.message : "Action validation failed." };
  }
  if (action.action === "none") return { ok: true, action: "none", message: "No browser action was requested." };
  if (action.action === "scroll") {
    documentRef.defaultView?.scrollBy({ top: action.amount ?? 0, behavior: "auto" });
    return { ok: true, action: "scroll", message: "Bounded scroll executed locally." };
  }

  const element = findElementForAction(validated, documentRef);
  if (!element) return { ok: false, action: action.action, message: "The target disappeared before execution." };
  if (action.action === "click") {
    element.click();
    return { ok: true, action: "click", targetId: validated.target?.obscuraId, message: "Click executed locally." };
  }
  const input = element as HTMLInputElement | HTMLTextAreaElement;
  input.value = action.text ?? "";
  input.dispatchEvent(new Event("input", { bubbles: true }));
  input.dispatchEvent(new Event("change", { bubbles: true }));
  return { ok: true, action: "type", targetId: validated.target?.obscuraId, message: "Text entered locally." };
}
