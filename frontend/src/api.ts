import { useEffect, useState } from "react";

export type Status = {
  ready: boolean; loading: boolean; error: string | null; llm: boolean; llm_model: string;
  embed_model: string; semantic_index: boolean; messages: number | null; threads: number | null;
};
export type Topic = { id: string; family: string; description: string; messages: number };
export type Overview = {
  stats: Record<string, number>;
  topics: Topic[];
  models: { name: string; f1: number; accuracy: number }[];
  lengths: { counts: number[]; edges: number[] } | null;
};
export type Thread = {
  thread_id: string; title: string; newsgroup: string; family: string; n_messages: number; score: number;
};
export type ThreadDetail = Thread & {
  keywords: string[]; messages: { msg_id: string; text: string }[]; similar: Thread[];
};
export type Guess = { topic: string; proba: number };
export type Classification = {
  naive_bayes: Guess[]; knn: Guess[]; keywords: string[]; description: string;
  cluster: { id: number; terms: string[] };
  llm?: { topic: string; seconds: number }; hybrid?: { topic: string; seconds: number };
};
export type Cluster = {
  id: number; size: number; majority: string; purity: number; terms: string[]; shares: number[];
};
export type Source = {
  msg_id: string; thread_id: string; newsgroup: string; subject: string; score?: number; snippet?: string;
};
export type RagAnswer = { answer: string; sources: Source[]; latency_s: number };
export type Step = {
  t: number; kind: string; name: string; args: Record<string, unknown>; output: string;
  duration_s: number; autonomous: boolean;
};
export type Run = {
  run_id: string; query: string; started_at: string; model: string; status: string; plan: string;
  theme: string; theme_family: string; answer: string; sources: Source[]; similar: Thread[];
  steps: Step[]; total_s: number;
};
export type RunSummary = Pick<Run, "run_id" | "query" | "started_at" | "status" | "theme" | "total_s">;
export type Dashboard = {
  range: [string, string] | null;
  kpis: Record<string, number | null> | null;
  topics: { topic: string; views: number }[];
  searches: { query_norm: string; count: number; zero_result: number }[];
  empty_searches: { query: string; count: number }[];
  popular: { thread_id: string; topic: string; title?: string | null; views: number }[];
  funnel: { step: string; sessions: number }[];
  days: { date: string; sessions: number; events: number }[];
  features: { page: string; views: number }[];
  ratings: number[];
  tools: { tool: string; calls: number }[];
};

const OFFLINE = "L'API ne répond pas. Lancez « uvicorn api.main:app --port 8000 », puis réessayez.";

async function check(r: Response) {
  if (r.ok) return r;
  const body = await r.json().catch(() => null);
  // Sans corps JSON, l'erreur vient du proxy : l'API est arrêtée.
  throw new Error(
    typeof body?.detail === "string" ? body.detail
      : r.status === 422 ? "La saisie n'est pas valide. Vérifiez sa longueur."
      : OFFLINE,
  );
}
const send = (path: string, init?: RequestInit) =>
  fetch(path, init).catch((e) => {
    throw (e as Error).name === "AbortError" ? e : new Error(OFFLINE);
  }).then(check);

const body = (data: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
});
export const get = <T,>(path: string, signal?: AbortSignal): Promise<T> =>
  send(path, { signal }).then((r) => r.json());
export const post = <T,>(path: string, data: unknown): Promise<T> => send(path, body(data)).then((r) => r.json());

/** Charge une ressource ; garde l'ancienne à l'écran pendant que la suivante arrive. */
export function useLoad<T>(path: string | null) {
  const [state, set] = useState<{ path?: string; data?: T; error?: string }>({});
  const [attempt, retry] = useState(0);
  useEffect(() => {
    if (!path) return set({});
    const stop = new AbortController();
    get<T>(path, stop.signal).then(
      (data) => set({ path, data }),
      (e: Error) => stop.signal.aborted || set({ path, error: e.message }),
    );
    return () => stop.abort();
  }, [path, attempt]);
  return { data: state.data, error: state.error, loading: !!path && state.path !== path,
    retry: () => { set({}); retry((n) => n + 1); } };
}

type AgentEvent = { type: "step"; step: Step } | { type: "done"; run: Run } | { type: "error"; message: string };
export async function runAgent(query: string, onStep: (s: Step) => void): Promise<Run> {
  const r = await send("/api/agent", body({ query }));
  const reader = r.body!.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) throw new Error("La connexion à l'agent a été coupée avant la fin. Relancez l'agent.");
    const lines = (rest + value).split("\n");
    rest = lines.pop()!;
    for (const line of lines.filter(Boolean)) {
      const e: AgentEvent = JSON.parse(line);
      if (e.type === "step") onStep(e.step);
      else if (e.type === "done") return e.run;
      else throw new Error(e.message);
    }
  }
}

/* ── événements anonymes : mêmes types que src/analytics.py ── */
type EventFields = {
  page?: string; topic?: string | null; thread_id?: string; query?: string; n_results?: number;
  value?: number; meta?: Record<string, unknown>;
};
let sid = sessionStorage.getItem("sid") ?? "";
const fresh = !sid;
if (fresh) {
  sid = Array.from(crypto.getRandomValues(new Uint8Array(6)), (b) => b.toString(16).padStart(2, "0")).join("");
  sessionStorage.setItem("sid", sid);
}
export const sessionId = sid;
export function track(event_type: string, fields: EventFields = {}) {
  // La mesure d'usage ne doit jamais gêner l'utilisateur.
  void fetch("/api/events", { ...body({ session_id: sid, event_type, ...fields }), keepalive: true }).catch(() => {});
}
if (fresh) track("session_start");
