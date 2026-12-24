import { ArrowRight, ChatsCircle, Quotes, TreeStructure } from "@phosphor-icons/react";
import { useState } from "react";
import { post, track, type RagAnswer } from "../api";
import { dec, go, useApp } from "../app-context";
import { Card, Empty, Loading, Notice, RichText, Score, TopicTag } from "../ui";

const IDEAS = ["What problems did users report with the Clipper chip?", "How do people treat migraines?", "Is SCSI faster than IDE?"];
let kept: { q: string; r: RagAnswer } | undefined; // la réponse survit à un changement de page

export default function Assistant() {
  const { status } = useApp();
  const [q, setQ] = useState(kept?.q ?? "");
  const [temperature, setTemperature] = useState(0.2);
  const [last, setLast] = useState(kept);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const ask = async () => {
    setBusy(true); setError(undefined);
    try {
      const r = await post<RagAnswer>("/api/rag", { question: q.trim(), temperature });
      setLast(kept = { q: q.trim(), r });
      track("search", { page: "Assistant RAG", query: q.trim(), n_results: r.sources.length, topic: r.sources[0]?.newsgroup, meta: { mode: "rag" } });
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  return (
    <div className="column">
      <Card className="searchbar">
        <form onSubmit={(e) => { e.preventDefault(); void ask(); }}>
          <input className="input large" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Votre question, en anglais" placeholder="Votre question, en anglais" />
          <button className="button primary" disabled={busy || !q.trim()}>{busy ? <span className="shimmer">Recherche…</span> : <>Demander<ArrowRight /></>}</button>
        </form>
        <div className="tools">
          <label className="range"><span>Température <b>{dec(temperature)}</b></span>
            <input type="range" min={0} max={1.5} step={0.1} value={temperature} onChange={(e) => setTemperature(+e.target.value)} /></label>
          <span className="foot grow">{temperature <= 0.3 ? "Réponse stable, proche des messages." : temperature <= 0.8 ? "Réponse un peu plus variée." : "Réponse variée, moins fidèle aux messages."}</span>
        </div>
      </Card>
      {status && !status.llm && !error && <Notice kind="warn">Ollama est arrêté. Lancez l'application Ollama pour poser une question.</Notice>}
      {error && <Notice kind="bad">{error}</Notice>}
      {busy ? <Loading>Lecture des messages et rédaction de la réponse…</Loading> : last ? (
        <div className="split answer blur-in" key={last.q}>
          <Card icon={Quotes} hue="coral" title={last.q}><RichText text={last.r.answer} sources={last.r.sources} />
            <p className="foot">{dec(last.r.latency_s)} s avec {status?.llm_model}. Seuls les messages cités à droite ont été fournis au modèle.</p></Card>
          <Card icon={ChatsCircle} hue="blue" title="Sources" aside={<span className="count">{last.r.sources.length}</span>}>
            {last.r.sources.map((s) => (
              <button className="source" key={s.msg_id} onClick={() => { track("click_result", { page: "Assistant RAG", thread_id: s.thread_id, topic: s.newsgroup, query: last.q }); go("explorer", s.thread_id); }}>
                <span className="meta-row"><span className="cite">{s.msg_id}</span><strong>{s.subject}</strong></span>
                <span className="snippet">{s.snippet}</span>
                <span className="meta-row"><TopicTag id={s.newsgroup} />{s.score != null && <Score value={s.score} />}</span>
              </button>))}
          </Card>
        </div>
      ) : (
        <Empty icon={TreeStructure} title="Une réponse fondée sur les messages">
          L'assistant retrouve les 5 messages les plus proches, puis répond uniquement à partir d'eux.
          <span className="terms">{IDEAS.map((i) => <button key={i} className="chip" onClick={() => setQ(i)}>{i}</button>)}</span>
        </Empty>
      )}
    </div>
  );
}
