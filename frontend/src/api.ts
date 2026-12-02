// Types mirror the backend models (backend/app/agent/schemas.py, backend/app/api/ops.py).
// Decimals arrive as JSON strings, so cost fields are strings here.

export type Citation = { doc_id: string; title: string; section: string; language: string };

export type ToolCall = {
  name: string;
  args: Record<string, unknown>;
  result: Record<string, unknown>;
  is_error: boolean;
  duration_ms: number;
};

export type GuardrailEvent = { type: string; detail: string };

export type AgentResult = {
  answer: string;
  citations: Citation[];
  tool_calls: ToolCall[];
  guardrail_events: GuardrailEvent[];
  usage: {
    input_tokens: number;
    output_tokens: number;
    cache_read_tokens: number;
    cache_write_tokens: number;
    llm_calls: number;
    cost_usd: string;
    cost_chf: string;
  };
  latency_ms: { total: number; llm: number; retrieval: number; tools: number };
  model: string;
  prompt_version: string;
  language: "de" | "en" | null;
  stop_reason: string;
  cached: boolean;
};

// A search hit as search_documents returns it to the model (backend/app/agent/tools.py).
export type SearchDocument = {
  doc_id: string;
  title: string;
  section: string;
  language: string;
  score: number;
  text: string;
};

export type ChatErrorKind = "rate_limited" | "budget_exhausted" | "too_long" | "unavailable";

export type ChatResponse =
  | { ok: true; result: AgentResult }
  | { ok: false; kind: ChatErrorKind; retryAfterS?: number };

// Same origin ("/api", proxied by Vite in dev and nginx in Docker) unless the build sets
// VITE_API_URL: in production the static site calls the API host directly (CORS allows it).
const API = import.meta.env.VITE_API_URL ?? "/api";

// The free API host sleeps after 15 idle minutes and needs about a minute to wake up. Pinging
// /health when the page opens starts that while the visitor is still reading or typing.
export function wakeApi(): void {
  fetch(`${API}/health`).catch(() => undefined);
}

export async function askChat(message: string): Promise<ChatResponse> {
  let response: Response;
  try {
    response = await fetch(`${API}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
  } catch {
    return { ok: false, kind: "unavailable" };
  }
  if (response.ok) return { ok: true, result: (await response.json()) as AgentResult };

  // The API sends a machine-readable `code` for the errors the UI explains (api/errors.py).
  const body = (await response.json().catch(() => ({}))) as { code?: string };
  if (body.code === "rate_limited" || response.status === 429) {
    const retry = Number(response.headers.get("Retry-After"));
    return { ok: false, kind: "rate_limited", retryAfterS: retry > 0 ? retry : undefined };
  }
  if (body.code === "budget_exhausted") return { ok: false, kind: "budget_exhausted" };
  if (response.status === 422) return { ok: false, kind: "too_long" };
  return { ok: false, kind: "unavailable" };
}

export type OpsSummary = {
  today: {
    timezone: string;
    requests: number;
    cache_hits: number;
    llm_errors: number;
    blocked: number;
    llm_requests: number;
    latency_p50_ms: number | null;
    latency_p95_ms: number | null;
    avg_cost_chf: string | null;
    spent_chf: string;
    budget_chf: string;
  };
  guardrail_events: { type: string; count: number }[];
  recent: {
    created_at: string;
    question_redacted: string;
    language: string | null;
    stop_reason: string;
    cache_hit: boolean;
    llm_calls: number;
    latency_total_ms: number;
    cost_chf: string;
    guardrail_events: string[];
    tools: string[];
  }[];
};

export type OpsResponse =
  | { ok: true; summary: OpsSummary }
  | { ok: false; kind: "unauthorized" | "disabled" | "unavailable" };

export async function fetchOps(token: string): Promise<OpsResponse> {
  let response: Response;
  try {
    // The token goes in a header, never in the URL (URLs end up in access logs).
    response = await fetch(`${API}/ops/summary`, {
      headers: { Authorization: `Bearer ${token}` },
    });
  } catch {
    return { ok: false, kind: "unavailable" };
  }
  if (response.ok) return { ok: true, summary: (await response.json()) as OpsSummary };
  if (response.status === 401) return { ok: false, kind: "unauthorized" };
  if (response.status === 404) return { ok: false, kind: "disabled" };
  return { ok: false, kind: "unavailable" };
}
