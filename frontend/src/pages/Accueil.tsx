import { ArrowRight, ChartBar, Cpu, Robot, SquaresFour, TextAlignLeft } from "@phosphor-icons/react";
import { useState } from "react";
import { dec, go, num, pct, tone, useApp } from "../app-context";
import { Bars, Halftone, Segments } from "../charts";
import { Card, Loading, Notice } from "../ui";

const IDEAS = ["space shuttle launch", "clipper chip encryption", "motorcycle helmet"];

export default function Accueil() {
  const { status, overview } = useApp();
  const [q, setQ] = useState("");
  if (!overview) return <Loading>Chargement de l'archive…</Loading>;
  const { stats, topics, models, lengths } = overview;
  const families = Object.entries(Object.groupBy(topics, (t) => t.family))
    .map(([name, list]) => ({ name, list: list!, total: list!.reduce((s, t) => s + t.messages, 0) }))
    .sort((a, b) => b.total - a.total);
  const services: [string, string, string][] = status ? [
    ["Modèles", status.ready ? "green" : status.loading ? "blue" : "red", status.ready ? "chargés" : status.loading ? "chargement" : "absents"],
    ["Index sémantique", status.semantic_index ? "green" : "amber", status.semantic_index ? "prêt" : "absent"],
    [status.llm_model, status.llm ? "green" : "amber", status.llm ? "disponible" : "arrêté"],
  ] : [["API", "red", "ne répond pas"]];
  // Sans les modèles, la trame montre la taille des thématiques, publiée dans results/.
  const ranked = topics.toSorted((a, b) => b.messages - a.messages);
  return (
    <>
      {status?.error && <Notice kind="warn">{status.error}</Notice>}
      <div className="board home">
        <Card className="c8 r4 bleed" icon={TextAlignLeft} hue="coral" title="L'archive" i={0}>
          <div className="headline">
            <span className="metric">{num(stats.messages_retenus)}</span>
            <span>messages dans {num(stats.discussions)} discussions, {num(stats.longueur_mediane_caracteres)} caractères en médiane</span>
          </div>
          {lengths ? (
            <Halftone name="Répartition des messages selon leur longueur" values={lengths.counts}
              labels={lengths.counts.map((_, i) => `${num(lengths.edges[i])} à ${num(lengths.edges[i + 1])} caractères`)}
              ticks={[0, lengths.counts.length >> 1, lengths.counts.length].map((i) => `${num(lengths.edges[i])} caractères`)}
              format={(v) => `${num(v)} messages`} />
          ) : (
            <Halftone name="Messages par thématique" values={ranked.map((t) => t.messages)} labels={ranked.map((t) => t.id)}
              ticks={[ranked[0].id, "messages par thématique", ranked.at(-1)!.id]} format={(v) => `${num(v)} messages`} />
          )}
        </Card>
        <Card className="c4 r2 cta" icon={Robot} hue="coral" title="Confier un sujet à l'agent" i={1}>
          <form onSubmit={(e) => { e.preventDefault(); if (q.trim()) go("agent", undefined, { q: q.trim() }); }}>
            <input className="input" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Sujet, en anglais" placeholder="Un sujet, en anglais" />
            <button className="button primary key" aria-label="Ouvrir l'agent avec ce sujet"><ArrowRight /></button>
          </form>
          <div className="terms">{IDEAS.map((i) => <button key={i} className="chip" onClick={() => go("agent", undefined, { q: i })}>{i}</button>)}</div>
        </Card>
        <Card className="c4 r2" icon={Cpu} hue="green" title="Services" i={2}>
          <ul className="rows">
            {services.map(([name, hue, word]) => <li key={name}><i className="dot" style={{ background: `var(--${hue})` }} /><span className="grow">{name}</span><small>{word}</small></li>)}
          </ul>
        </Card>
        <Card className="c7 auto" icon={SquaresFour} hue="blue" title="Familles et thématiques" i={3}>
          <Segments count={72} parts={families.map((f) => ({ key: f.name, value: f.total, tone: tone(f.name) }))} />
          <ul className="families">
            {families.map((f) => (
              <li key={f.name}>
                <div><i className="dot" style={{ background: `var(--${tone(f.name)})` }} /><strong>{f.name}</strong><small>{num(f.total)}</small></div>
                <div className="terms">{f.list.map((t) => (
                  <button key={t.id} className={`tag ${tone(f.name)}`} title={`${t.description}, ${num(t.messages)} messages`}
                    onClick={() => go("explorer", undefined, { theme: t.id })}>{t.id}</button>))}</div>
              </li>
            ))}
          </ul>
        </Card>
        <Card className="c5 auto" icon={ChartBar} hue="blue" title="Classifieurs comparés" i={4}>
          <div className="headline small">
            <span className="metric">{pct(models[0].accuracy)}</span><span>d'exactitude pour le meilleur, {models[0].name}</span>
          </div>
          <Bars wide max={1} format={(n) => dec(n, 3)} rows={models.map((m, i) => ({ key: m.name, label: m.name, value: m.f1, tone: i ? "blue-soft" : "blue" }))} />
          <p className="foot">F1 macro sur le jeu de test, {num(stats.test)} messages.</p>
        </Card>
      </div>
    </>
  );
}
