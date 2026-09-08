import type {
  AgentApiResponse,
  AgentRequestPayload,
  SafeUiContextItem,
  ScreenContext,
} from "../shared/types";
import { redactInstruction } from "../privacy/pii";

const agentUrl = "http://127.0.0.1:8000/api/agent";
const SAFE_CONTEXT_TYPES = new Set(["button", "interactive", "select", "text-input", "textarea"]);

/** Build a bounded, non-sensitive action-grounding context for the server. */
export function buildSafeUiContext(context: ScreenContext): SafeUiContextItem[] {
  return context.elements
    .filter((element) => element.enabled && !element.sensitive && SAFE_CONTEXT_TYPES.has(element.type))
    .slice(0, 80)
    .map((element) => ({
      id: element.obscuraId ?? element.id,
      type: element.type,
      role: element.role,
      label: (element.label ?? element.type).replace(/\s+/g, " ").trim().slice(0, 120),
      bbox: element.bbox,
      enabled: element.enabled,
    }));
}

function parseAgentResponse(value: unknown): AgentApiResponse | null {
  if (typeof value !== "object" || value === null) return null;
  const response = value as Partial<AgentApiResponse> & { reasoning_ms?: unknown };
  const reasoningMs = typeof response.reasoningMs === "number"
    ? response.reasoningMs
    : typeof response.reasoning_ms === "number"
      ? response.reasoning_ms
      : null;
  if (response.ok !== true || typeof response.action !== "object" || response.action === null || typeof response.model !== "string" || reasoningMs === null) return null;
  return {
    ok: true,
    action: response.action as AgentApiResponse["action"],
    model: response.model,
    reasoningMs,
  };
}

export async function requestAgent(
  instruction: string,
  sanitizedImage: string,
  context: ScreenContext,
): Promise<AgentApiResponse> {
  if (!/^data:image\/png;base64,[A-Za-z0-9+/=\s]+$/i.test(sanitizedImage)) {
    throw new Error("The local redaction step did not produce a valid sanitized image.");
  }
  const payload: AgentRequestPayload = {
    instruction: redactInstruction(instruction),
    sanitized_image: sanitizedImage,
    ui_context: buildSafeUiContext(context),
  };
  const response = await fetch(agentUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(payload),
  });
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    throw new Error(`Local agent backend returned HTTP ${response.status}.`);
  }
  if (!response.ok) {
    const message = typeof body === "object" && body !== null && typeof (body as { detail?: unknown }).detail === "string"
      ? (body as { detail: string }).detail
      : `Local agent backend returned HTTP ${response.status}.`;
    throw new Error(message.slice(0, 180));
  }
  const parsed = parseAgentResponse(body);
  if (!parsed) throw new Error("The local agent backend returned an invalid action response.");
  return parsed;
}
