import { ChartLine, ChatsCircle, DownloadSimple, Funnel, MagnifyingGlass, Robot, SquaresFour, Star, Tag, Users } from "@phosphor-icons/react";
import { useState } from "react";
import { useLoad, type Dashboard } from "../api";
import { dec, go, num, pct, tone, useApp } from "../app-context";
import { Bars, Halftone } from "../charts";
import { Card, Empty, Loading, Notice, Segmented } from "../ui";

type Src = "all" | "real" | "simulated";
const day = (d: string, o: Intl.DateTimeFormatOptions = { day: "numeric", month: "short" }) => new Date(`${d}T12:00`).toLocaleDateString("fr-FR", o);
const back30 = (d: string) => { const x = new Date(`${d}T12:00Z`); x.setUTCDate(x.getUTCDate() - 30); return x.toISOString().slice(0, 10); };
const TOOLS: Record<string, string> = {
  search_messages: "Recherche", classify_topic: "Thématique", summarize_messages: "Résumé",
  find_similar_discussions: "Discussions voisines", get_topic_overview: "Aperçu",
};

export default function Tableau() {
  const { overview } = useApp();
  const [source, setSource] = useState<Src>("all");
  const [period, setPeriod] = useState<{ start: string; end: string }>();
  const all = useLoad<Dashboard>(`/api/dashboard?source=${source}`);
  const range = all.data?.range;
  const first = range && (back30(range[1]) > range[0] ? back30(range[1]) : range[0]);
  const start = period?.start ?? first ?? "", end = period?.end ?? range?.[1] ?? "";
  const query = `source=${source}&start=${start}&end=${end}`;
  const { data: d, error, retry } = useLoad<Dashboard>(range ? `/api/dashboard?${query}` : null);
  if (all.error || error) return <Notice kind="bad" onRetry={() => { all.retry(); retry(); }}>{all.error ?? error}</Notice>;
  if (all.data && !range) return <Empty icon={ChartLine} title="Aucun événement">Utilisez l'application, ou lancez « python -m scripts.simulate_traffic » pour créer des sessions de test.</Empty>;
  if (!d) return <Loading>Calcul des indicateurs…</Loading>;
  const k = d.kpis;
  const family = (t: string) => overview?.topics.find((x) => x.id === t)?.family;
  const small = (label: string, value: string) => <li key={label}><span className="grow">{label}</span><strong>{value}</strong></li>;
  return (
    <>
      <div className="tools filters">
        <Segmented<Src> label="Données" value={source} onChange={setSource} options={[{ value: "all", label: "Toutes" }, { value: "real", label: "Réelles" }, { value: "simulated", label: "Simulées" }]} />
        <span className="foot grow">{source === "real" ? "Uniquement les visites de vraies personnes." : "Les sessions simulées servent à valider les calculs, pas à mesurer un usage réel."}</span>
        <input className="input auto" type="date" aria-label="Du" value={start} min={range![0]} max={end} onChange={(e) => e.target.value && setPeriod({ start: e.target.value, end })} />
        <input className="input auto" type="date" aria-label="Au" value={end} min={start} max={range![1]} onChange={(e) => e.target.value && setPeriod({ start, end: e.target.value })} />
        <a className="button" href={`/api/dashboard/events.csv?${query}`} download><DownloadSimple />Exporter en CSV</a>
      </div>
      {!k ? <Empty icon={ChartLine} title="Rien sur cette période">Élargissez les dates, ou affichez toutes les données.</Empty> : (
        <div className="board dash">
          <Card className="c8 r4 bleed" icon={ChartLine} hue="coral" title="Sessions" i={0}>
            <div className="headline"><span className="metric">{num(k.sessions)}</span><span>sessions, dont {pct(k.interaction_rate)} avec une interaction</span></div>
            <Halftone name="Sessions par jour" values={d.days.map((x) => x.sessions)} labels={d.days.map((x) => day(x.date, { weekday: "long", day: "numeric", month: "long" }))}
              ticks={[...new Set([d.days[0].date, d.days[d.days.length >> 1].date, d.days.at(-1)!.date])].map((x) => day(x))} format={(v) => `${num(v)} session${v > 1 ? "s" : ""}`} />
          </Card>
          <Card className="c4 r4" icon={Users} hue="blue" title="En bref" i={1}>
            <ul className="rows figures">
              {small("Recherches", num(k.searches))}{small("Discussions lues", num(k.thread_views))}{small("Lancements de l'agent", num(k.agent_launches))}
              {small("Clics par recherche", pct(k.search_ctr))}{small("Clics sur les voisines", pct(k.suggestion_ctr))}{small("Recherches sans résultat", pct(k.zero_result_rate))}
              {small("Taux de rebond", pct(k.bounce_rate))}{small("Pages par session", dec(k.pages_per_session ?? 0))}
            </ul>
          </Card>
          <Card className="c6 auto" icon={Tag} hue="violet" title="Thématiques consultées" i={2}>
            <Bars rows={d.topics.map((t) => ({ key: t.topic, label: t.topic, value: t.views, tone: tone(family(t.topic)), onClick: () => go("explorer", undefined, { theme: t.topic }) }))} />
          </Card>
          <Card className="c6 auto" icon={MagnifyingGlass} hue="blue" title="Recherches fréquentes" i={3}>
            <Bars rows={d.searches.map((s) => ({ key: s.query_norm, label: s.query_norm, value: s.count, onClick: () => go("recherche", undefined, { q: s.query_norm }) }))} />
            {d.empty_searches.length > 0 && <p className="foot">Sans résultat : {d.empty_searches.map((s) => `${s.query} (${s.count})`).join(", ")}.</p>}
          </Card>
          <Card className="c7 auto" icon={ChatsCircle} hue="blue" title="Discussions populaires" i={4}>
            <ul className="runs">{d.popular.map((t, i) => (
              <li key={t.thread_id}><button onClick={() => go("explorer", t.thread_id)}><span className="count">{i + 1}</span><span className="grow clip">{t.title ?? t.thread_id}</span><small>{t.topic}</small><small className="time">{num(t.views)} vues</small></button></li>))}</ul>
          </Card>
          <Card className="c5 auto" icon={Funnel} hue="green" title="Parcours d'une session" i={5}>
            <Bars rows={d.funnel.map((f) => ({ key: f.step, label: f.step, value: f.sessions, tone: "green", note: pct(f.sessions / d.funnel[0].sessions, 0) }))} />
          </Card>
          <Card className="c4 auto" icon={SquaresFour} hue="blue" title="Pages vues" i={6}><Bars rows={d.features.map((f) => ({ key: f.page, label: f.page, value: f.views }))} /></Card>
          <Card className="c4 auto" icon={Robot} hue="cyan" title="Outils appelés par l'agent" i={7}>
            {d.tools.length ? <Bars rows={d.tools.map((t) => ({ key: t.tool, label: TOOLS[t.tool] ?? t.tool, value: t.calls, tone: "cyan" }))} /> : <p className="foot">Aucun appel sur cette période.</p>}
          </Card>
          <Card className="c4 auto" icon={Star} hue="amber" title="Notes données à l'agent" i={8}>
            {k.agent_avg_rating ? <><div className="headline small"><span className="metric">{dec(k.agent_avg_rating)}</span><span>sur 5 en moyenne</span></div>
              <Bars rows={d.ratings.map((v, i) => ({ key: String(i), label: `${i + 1} sur 5`, value: v, tone: "amber" })).reverse()} /></> : <p className="foot">Aucune note sur cette période.</p>}
          </Card>
        </div>
      )}
    </>
  );
}
