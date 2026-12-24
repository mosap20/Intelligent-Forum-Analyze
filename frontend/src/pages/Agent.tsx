import {
  ArrowRight, CheckCircle, ClockCounterClockwise, Flag, FlowArrow, Graph, ListChecks, MagnifyingGlass, Notebook, Quotes,
  Robot, SealCheck, ShieldCheck, Tag, Timer, WarningCircle, type Icon,
} from "@phosphor-icons/react";
import { useEffect, useState, useSyncExternalStore } from "react";
import { get, runAgent, track, useLoad, type Run, type RunSummary, type Step } from "../api";
import { dec, go, plural, useApp, type Route } from "../app-context";
import { useSize } from "../charts";
import { Card, Empty, Loading, Notice, RichText, ThreadRow, TopicTag } from "../ui";

/* ── lecture des étapes ── */
type Node = Step & { title: string; kindLabel: string; hue: string; icon: Icon; failed: boolean; blocked: boolean };
const KINDS: Record<string, [string, string, Icon]> = {
  guardrail: ["Garde-fou", "pink", ShieldCheck], plan: ["Plan", "amber", ListChecks], tool_call: ["Outil", "cyan", FlowArrow],
  verification: ["Vérification", "violet", SealCheck], final: ["Réponse", "blue", Flag], error: ["Erreur", "red", WarningCircle],
};
const NAMES: Record<string, [string, Icon?]> = {
  scope_check: ["Périmètre"], planning: ["Plan de l'agent"], search_messages: ["Recherche", MagnifyingGlass],
  classify_topic: ["Thématique", Tag], summarize_messages: ["Résumé", Notebook], find_similar_discussions: ["Discussions voisines", Graph],
  get_topic_overview: ["Aperçu", Quotes], relevance: ["Pertinence"], completeness: ["Résultats complets"],
  completeness_after_retry: ["Seconde vérification"], answer: ["Synthèse"],
};
const nodes = (steps: Step[]): Node[] => steps.filter((s) => s.kind !== "llm").map((s) => {
  const [kindLabel, hue, icon] = KINDS[s.kind] ?? [s.kind, "slate", FlowArrow];
  const [title, own] = NAMES[s.name] ?? [s.name];
  return { ...s, title, kindLabel, hue, icon: own ?? icon, failed: s.kind === "error" || /^\s*\{"error"/.test(s.output),
    blocked: s.kind === "guardrail" && s.output !== "in scope" };
});
const secs = (n: number) => `${dec(n, n < 10 ? 1 : 0)} s`;
const pretty = (v: string) => { try { return JSON.stringify(JSON.parse(v), null, 2); } catch { return v; } };

/** Sépare la réponse du LLM en résumé et points clés, comme l'interface d'origine. */
function split(answer: string) {
  let summary = "", points = "";
  for (const part of answer.split(/^#+\s*/m)) {
    const cut = part.indexOf("\n");
    const head = part.slice(0, cut < 0 ? undefined : cut).toLowerCase(), rest = cut < 0 ? "" : part.slice(cut + 1).trim();
    if (head.startsWith("summary")) summary = rest;
    else if (head.startsWith("key")) points = rest.split("\n").filter((l) => l.trim()).map((l) => `- ${l.replace(/^\s*([-*•]|\d+[.)])\s+/, "")}`).join("\n");
  }
  return { summary: summary || (points ? "" : answer), points };
}

/* ── le graphe : les étapes sur une grille, reliées dans l'ordre ── */
const W = 196, H = 84, GX = 36, GY = 34, PAD = 20;
function StepGraph({ list, live, at, pick }: { list: Node[]; live: boolean; at: number; pick: (i: number) => void }) {
  const [box, { width }] = useSize<HTMLDivElement>();
  const total = list.length + (live ? 1 : 0);
  const cols = Math.max(1, Math.min(total, Math.floor((width - 2 * PAD + GX) / (W + GX))));
  const rows = Math.ceil(total / cols);
  const left = Math.max(PAD, (width - cols * W - (cols - 1) * GX) / 2);
  const pos = (i: number) => ({ x: left + (i % cols) * (W + GX), y: PAD + Math.floor(i / cols) * (H + GY) });
  const path = (i: number) => {
    const a = pos(i), b = pos(i + 1), ay = a.y + H / 2, by = b.y + H / 2, ax = a.x + W;
    if (a.y === b.y) return `M${ax} ${ay}H${b.x - 5}`;
    const mid = a.y + H + GY / 2, out = ax + 12, back = b.x - 14, r = 7;
    return `M${ax} ${ay}H${out - r}Q${out} ${ay} ${out} ${ay + r}V${mid - r}Q${out} ${mid} ${out - r} ${mid}H${back + r}Q${back} ${mid} ${back} ${mid + r}V${by - r}Q${back} ${by} ${back + r} ${by}H${b.x - 5}`;
  };
  return (
    <div className="graph" ref={box} style={{ height: rows * (H + GY) - GY + 2 * PAD }}>
      {width > 0 && <>
        <svg width="100%" height="100%" aria-hidden="true">
          <defs><marker id="arrow" viewBox="0 0 8 8" refX="4" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M1 1L7 4L1 7Z" fill="context-stroke" /></marker></defs>
          {Array.from({ length: total - 1 }, (_, i) => (
            <path key={i} d={path(i)} fill="none" strokeWidth="1.5" markerEnd="url(#arrow)" strokeDasharray={i === list.length - 1 ? "4 4" : undefined}
              stroke={i === list.length - 1 ? "var(--blue)" : list[i].failed ? "var(--red)" : "var(--green)"} />))}
        </svg>
        {list.map((n, i) => {
          const { x, y } = pos(i), I = n.icon;
          return (
            <button key={i} className="node blur-in" aria-pressed={i === at} style={{ left: x, top: y, width: W, height: H, "--tone": `var(--${n.hue})` } as object} onClick={() => pick(i)}>
              <span className="node-top"><span className="tile" style={{ color: `var(--${n.hue})` }}><I /></span><strong>{n.title}</strong>
                {n.failed || n.blocked ? <WarningCircle weight="fill" style={{ color: `var(--${n.blocked ? "amber" : "red"})` }} aria-label="Refusé" /> : <CheckCircle weight="fill" style={{ color: "var(--green)" }} aria-label="Réussi" />}</span>
              <span className="node-foot"><i className="dot" />{n.kindLabel}<span className="node-time"><Timer />{secs(n.duration_s)}</span></span>
            </button>);
        })}
        {live && <div className="node next" style={{ left: pos(list.length).x, top: pos(list.length).y, width: W, height: H }}><span className="shimmer">L'agent réfléchit…</span></div>}
      </>}
    </div>
  );
}

function Inspector({ n, plan }: { n: Node; plan?: string }) {
  const args = Object.keys(n.args).length > 0;
  return (
    <Card icon={n.icon} hue={n.hue} title={n.title} aside={<code>{n.name}</code>}>
      <div className="meta-row"><span className={`tag ${n.blocked ? "amber" : n.failed ? "red" : "green"}`}>{n.blocked ? "Demande arrêtée" : n.failed ? "Refusé" : "Réussi"}</span><span>{secs(n.duration_s)}</span>
        {!n.autonomous && <span className="tag amber">Forcé par la vérification</span>}</div>
      {n.failed && <p className="foot">L'outil a refusé des arguments qui ne correspondent à rien dans le corpus. L'agent a continué autrement.</p>}
      {args && <><span className="eyebrow">Entrée</span><pre>{JSON.stringify(n.args, null, 2)}</pre></>}
      <span className="eyebrow">Sortie</span><pre>{pretty(n.kind === "plan" ? plan || n.output : n.output) || "Rien d'enregistré"}</pre>
    </Card>
  );
}

const IDEAS = ["space shuttle launch delays", "clipper chip encryption", "migraine treatment"];
/* L'exécution vit hors de la page : on peut la quitter et y revenir sans rien perdre. */
type Session = { shown?: { run: Run; replay: boolean }; live?: { query: string; steps: Step[] }; error?: string };
let session: Session = {};
const listeners = new Set<() => void>();
const update = (next: Partial<Session>) => { session = { ...session, ...next }; listeners.forEach((f) => f()); };
const subscribe = (f: () => void) => { listeners.add(f); return () => { listeners.delete(f); }; };

export default function Agent({ route }: { route: Route }) {
  const { status, toast } = useApp();
  const asked = route.params.get("q") ?? "";
  const [q, setQ] = useState(asked || (session.live?.query ?? session.shown?.run.query ?? ""));
  const { shown, live, error } = useSyncExternalStore(subscribe, () => session);
  const [picked, setAt] = useState<number>();
  const [rated, setRated] = useState<string>();
  const runs = useLoad<RunSummary[]>("/api/agent/runs");
  useEffect(() => { if (asked) setQ(asked); }, [asked]);

  useEffect(() => setAt(undefined), [shown]); // la dernière étape est ouverte par défaut
  const launch = async () => {
    const query = q.trim();
    update({ error: undefined, shown: undefined, live: { query, steps: [] } });
    try {
      let started = false;
      const run = await runAgent(query, (s) => {
        // Compté à la première étape : un refus de l'API n'est pas un lancement.
        if (!started) { started = true; track("agent_launch", { page: "Agent", query }); }
        if (session.live) update({ live: { ...session.live, steps: [...session.live.steps, s] } });
        if (s.kind === "tool_call") track("tool_call", { page: "Agent", query: s.name, meta: { autonomous: s.autonomous } });
      });
      if (run.theme) track("topic_view", { page: "Agent", topic: run.theme });
      update({ shown: { run, replay: false } });
      runs.retry();
    } catch (e) { update({ error: (e as Error).message }); } finally { update({ live: undefined }); }
  };
  // Une exécution enregistrée n'est pas un usage de l'agent : rien n'est compté.
  const replay = (id: string) => get<Run>(`/api/agent/runs/${id}`).then((r) => { setQ(r.query); update({ error: undefined, shown: { run: r, replay: true } }); }, (e: Error) => update({ error: e.message }));

  const run = shown?.run;
  const list = nodes(live?.steps ?? run?.steps ?? []);
  const { summary, points } = split(run?.answer ?? "");
  const ok = run?.status === "success";
  const answered = !!run && run.status !== "refused" && run.status !== "no_result";
  const at = Math.min(picked ?? Infinity, list.length - 1);
  const current = list[at];
  const saved = runs.data?.filter((r, i, all) => all.findIndex((x) => x.query === r.query) === i) ?? [];
  return (
    <div className="column wide">
      <Card className="searchbar">
        <form onSubmit={(e) => { e.preventDefault(); void launch(); }}>
          <input className="input large" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Sujet, en anglais" placeholder="Un sujet, en anglais" />
          <button className="button primary" disabled={!!live || !q.trim() || !status?.llm}>{live ? <span className="shimmer">En cours…</span> : <>Lancer l'agent<ArrowRight /></>}</button>
        </form>
        {status && !status.llm && <p className="foot warn">Ollama est arrêté : lancez-le pour traiter un nouveau sujet. Les exécutions enregistrées restent consultables.</p>}
      </Card>
      {error && <Notice kind="bad">{error}</Notice>}

      {(live || run) && (
        <Card className="graph-card" icon={FlowArrow} hue="green" title={live?.query ?? run!.query}
          aside={live ? <span className="tag blue"><span className="shimmer">En cours</span></span> : <>
            {shown!.replay && <span className="tag slate"><ClockCounterClockwise />Enregistrée le {new Date(run!.started_at).toLocaleDateString("fr-FR")}</span>}
            <span className={`tag ${ok ? "green" : "amber"}`}>{ok ? "Terminé" : run!.status === "refused" ? "Demande refusée" : run!.status === "no_result" ? "Rien de pertinent" : "Échec"}</span>
            <small>{plural(list.length, "étape")}, {secs(run!.total_s)}</small></>}>
          <StepGraph list={list} live={!!live} at={live ? -1 : at} pick={setAt} />
        </Card>
      )}

      {run && !live && (
        <div className="split answer blur-in" key={run.run_id}>
          <div className="stack">
            {answered ? <>
              <Card icon={Notebook} hue="coral" title="Résumé" aside={run.theme && <TopicTag id={run.theme} />}>
                <RichText text={summary} sources={run.sources} />
                {points && <><h3>Points clés</h3><RichText text={points} sources={run.sources} /></>}
              </Card>
              <Card icon={Quotes} hue="blue" title="Messages utilisés" aside={<span className="count">{run.sources.length}</span>}>
                <ul className="rows">{run.sources.map((s) => (
                  <li key={s.msg_id}><button className="cite" onClick={() => go("explorer", s.thread_id)}>{s.msg_id}</button><span className="grow clip">{s.subject}</span><TopicTag id={s.newsgroup} /></li>))}</ul>
              </Card>
            </> : <Notice kind="warn">{run.answer}</Notice>}
            {!shown!.replay && answered && (
              <Card title="Cette synthèse vous est-elle utile ?" aside={rated === run.run_id ? <small>Note enregistrée</small> : (
                <div className="rating">{[1, 2, 3, 4, 5].map((n) => (
                  <button key={n} className="button key" aria-label={`Donner ${n} sur 5`} onClick={() => {
                    track("agent_rating", { page: "Agent", value: n, query: run.query, topic: run.theme }); setRated(run.run_id); toast("Votre note est enregistrée");
                  }}>{n}</button>))}</div>)} />
            )}
          </div>
          <div className="stack">
            {current && <Inspector n={current} plan={run.plan} />}
            {run.similar.length > 0 && <Card icon={Graph} hue="violet" title="Discussions voisines">{run.similar.map((t) => <ThreadRow key={t.thread_id} t={t} source="click_suggestion" page="Agent" />)}</Card>}
          </div>
        </div>
      )}

      {!run && !live && (
        <Empty icon={Robot} title="Un sujet, une synthèse vérifiée">
          L'agent cherche les messages, identifie la thématique, résume et propose des discussions voisines. Chaque étape s'affiche ici.
          {status?.llm && <span className="terms">{IDEAS.map((i) => <button key={i} className="chip" onClick={() => setQ(i)}>{i}</button>)}</span>}
        </Empty>
      )}
      {!live && saved.length > 0 && (
        <Card icon={ClockCounterClockwise} hue="slate" title="Exécutions enregistrées" aside={<span className="count">{saved.length}</span>}>
          <ul className="runs">{saved.map((r) => (
            <li key={r.run_id}><button disabled={!!live} onClick={() => replay(r.run_id)} aria-current={r.run_id === run?.run_id ? "true" : undefined}>
              {r.status === "success" ? <CheckCircle weight="fill" style={{ color: "var(--green)" }} /> : <ShieldCheck weight="fill" style={{ color: "var(--amber)" }} />}
              <span className="grow clip">{r.query}</span><small>{r.status === "success" ? r.theme : "refusée"}</small><small className="time">{secs(r.total_s)}</small></button></li>))}</ul>
        </Card>
      )}
      {runs.loading && !run && <Loading>Lecture du journal…</Loading>}
    </div>
  );
}
