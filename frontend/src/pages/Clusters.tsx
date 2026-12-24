import { GridFour, X } from "@phosphor-icons/react";
import { useEffect, useRef } from "react";
import { useLoad, type Cluster, type Thread } from "../api";
import { go, num, pct, plural, type Route } from "../app-context";
import { Card, Loading, Notice, Terms, ThreadRow, TopicTag } from "../ui";

function Sheet({ c }: { c: Cluster }) {
  const box = useRef<HTMLDialogElement>(null);
  const { data, error, retry } = useLoad<Thread[]>(`/api/clusters/${c.id}/threads`);
  useEffect(() => { box.current?.showModal(); }, []);
  const close = () => { if (location.hash.startsWith("#/clusters/")) go("clusters"); };
  return (
    <dialog className="sheet" ref={box} onClose={close} onClick={(e) => e.target === e.currentTarget && close()} aria-labelledby="sheet-title">
      <div className="sheet-in">
        <header className="card-head"><h2 id="sheet-title">Cluster {c.id}</h2><TopicTag id={c.majority} />
          <div className="aside"><button className="button key quiet" onClick={close} aria-label="Fermer"><X /></button></div></header>
        <p className="foot">{plural(c.size, "message")}, dont {pct(c.purity, 0)} de la thématique majoritaire.</p>
        <Terms list={c.terms} />
        <h3>Discussions les plus représentées</h3>
        {error ? <Notice kind="bad" onRetry={retry}>{error}</Notice> : !data ? <Loading>Chargement des discussions…</Loading>
          : data.map((t) => <ThreadRow key={t.thread_id} t={t} source="click_result" page="Clusters" score={false} />)}
      </div>
    </dialog>
  );
}

export default function Clusters({ route }: { route: Route }) {
  const { data, error, retry } = useLoad<{ topics: string[]; clusters: Cluster[] }>("/api/clusters");
  if (error) return <Notice kind="bad" onRetry={retry}>{error}</Notice>;
  if (!data) return <Loading>Lecture des clusters…</Loading>;
  const open = data.clusters.find((c) => String(c.id) === route.id);
  return (
    <>
      <p className="lead">K-means regroupe les messages sans connaître leur thématique. La pureté est la part de la thématique majoritaire dans chaque groupe.</p>
      <div className="clusters">
        {data.clusters.map((c, i) => {
          const hue = c.purity >= 0.8 ? "green" : c.purity >= 0.5 ? "amber" : "slate";
          return (
            <button key={c.id} className="card cluster" style={{ "--i": Math.min(i, 8) } as object} onClick={() => go("clusters", String(c.id))}>
              <span className="cluster-top"><strong>Cluster {c.id}</strong><small>{num(c.size)} messages</small></span>
              <span className="cluster-purity"><span className="metric">{pct(c.purity, 0)}</span><TopicTag id={c.majority} /></span>
              <span className="ticks-bar" aria-hidden="true">{Array.from({ length: 30 }, (_, j) => <i key={j} style={{ background: `var(--${(j + 0.5) / 30 <= c.purity ? hue : "neutral-faint"})` }} />)}</span>
              <span className="cluster-terms">{c.terms.slice(0, 6).join(", ")}</span>
            </button>
          );
        })}
      </div>
      <Card icon={GridFour} hue="blue" title="Composition des clusters" className="heat-card">
        <div className="heat-scroll" tabIndex={0} role="region" aria-label="Composition des clusters">
          <table className="heat">
            <thead><tr><th />{data.topics.map((t) => <th key={t} scope="col"><span>{t}</span></th>)}</tr></thead>
            <tbody>{data.clusters.map((c) => (
              <tr key={c.id}><th scope="row">{c.id}</th>{c.shares.map((v, i) => (
                <td key={i} title={`Cluster ${c.id}, ${data.topics[i]} : ${pct(v)}`}>
                  <i style={{ background: v < 0.005 ? "var(--bg-2)" : `color-mix(in srgb, var(--blue) ${Math.round(12 + 88 * v)}%, var(--bg-2))` }} /><span className="sr">{pct(v, 0)}</span></td>))}</tr>))}</tbody>
          </table>
        </div>
        <p className="foot">Une ligne par cluster, une colonne par thématique. Plus la case est bleue, plus la part est grande.</p>
      </Card>
      {open && <Sheet key={open.id} c={open} />}
    </>
  );
}
