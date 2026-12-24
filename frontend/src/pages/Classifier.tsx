import { Check, Cube, Shuffle, Tag, TextAlignLeft, X } from "@phosphor-icons/react";
import { useState } from "react";
import { get, post, track, type Classification, type Guess } from "../api";
import { go, pct, tone, useApp } from "../app-context";
import { Bars } from "../charts";
import { Card, Empty, Loading, Notice, Terms, TopicTag } from "../ui";

export default function Classifier() {
  const { overview, status, toast } = useApp();
  const [text, setText] = useState("");
  const [llm, setLlm] = useState(false);
  const [truth, setTruth] = useState<{ text: string; topic: string }>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [res, setRes] = useState<Classification & { text: string; voted?: boolean }>();
  const family = (id: string) => overview?.topics.find((t) => t.id === id)?.family;
  const bars = (list: Guess[]) => list.map((g) => ({ key: g.topic, label: g.topic, value: g.proba, tone: tone(family(g.topic)) }));

  const example = () => get<{ text: string; topic: string }>("/api/example")
    .then((e) => { setText(e.text); setTruth(e); setError(undefined); }, (e: Error) => setError(e.message));
  const submit = async () => {
    setBusy(true); setError(undefined);
    try {
      const r = await post<Classification>("/api/classify", { text, llm: llm && !!status?.llm });
      setRes({ ...r, text });
      track("classify", { page: "Classifier", topic: r.naive_bayes[0].topic });
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  const vote = (value: number) => {
    track("feedback", { page: "Classifier", topic: res!.naive_bayes[0].topic, value });
    setRes({ ...res!, voted: true });
    toast("Votre avis est enregistré");
  };
  const top = res?.naive_bayes[0];
  return (
    <div className="split">
      <Card icon={TextAlignLeft} hue="blue" title="Le message" aside={<button className="button small" onClick={example}><Shuffle />Tirer un exemple</button>}>
        <form onSubmit={(e) => { e.preventDefault(); void submit(); }}>
          <textarea className="input" rows={13} value={text} maxLength={20000} onChange={(e) => setText(e.target.value)}
            aria-label="Message à classer, en anglais" placeholder="Collez un message de forum, en anglais" />
          <label className="switch"><input type="checkbox" checked={llm && !!status?.llm} disabled={!status?.llm} onChange={(e) => setLlm(e.target.checked)} /><i />
            <span>Comparer avec {status?.llm_model ?? "le LLM"} et l'approche hybride{status && !status.llm && " (Ollama est arrêté)"}</span></label>
          <button className="button primary" disabled={busy || !text.trim()}>{busy ? <span className="shimmer">Classement…</span> : "Classer le message"}</button>
        </form>
      </Card>
      <div className="stack">
        {error && <Notice kind="bad">{error}</Notice>}
        {busy && llm && <Loading>Le LLM lit le message, cela peut prendre une minute…</Loading>}
        {!res || !top ? !error && !busy && (
          <Empty icon={Tag} title="Pas encore de prédiction">Collez un message ou tirez-en un du jeu de test, puis classez-le.</Empty>
        ) : (
          <div className="stack blur-in" key={res.text}>
            <Card>
              <span className="eyebrow">Thématique prédite par Naïve Bayes</span>
              <div className="verdict"><strong>{top.topic}</strong><span className={`tag ${tone(family(top.topic))}`}>{family(top.topic)}</span><span className="grow" /><span className="metric">{pct(top.proba, 0)}</span></div>
              <p className="foot">{res.description}</p>
              {truth?.text === res.text && (
                <p className="truth">{truth.topic === top.topic ? <Check style={{ color: "var(--ok)" }} weight="bold" /> : <X style={{ color: "var(--err)" }} weight="bold" />} Vraie thématique <TopicTag id={truth.topic} /></p>
              )}
              <div className="vote"><span>{res.voted ? "Merci pour votre avis." : "Cette prédiction est-elle juste ?"}</span>
                {!res.voted && <><button className="button small" onClick={() => vote(1)}>Oui</button><button className="button small" onClick={() => vote(0)}>Non</button></>}</div>
            </Card>
            <div className="pair">
              <Card title="Naïve Bayes"><Bars max={1} format={(n) => pct(n, 0)} rows={bars(res.naive_bayes)} /></Card>
              <Card title="KNN"><Bars max={1} format={(n) => pct(n, 0)} rows={bars(res.knn)} /></Card>
            </div>
            {res.llm && res.hybrid && (
              <Card title="Avec le LLM"><ul className="rows">
                <li><span className="grow">LLM seul</span><TopicTag id={res.llm.topic} /><small>{res.llm.seconds} s</small></li>
                <li><span className="grow">Hybride : 3 choix de Naïve Bayes, puis LLM</span><TopicTag id={res.hybrid.topic} /><small>{res.hybrid.seconds} s</small></li>
              </ul></Card>
            )}
            <Card icon={Cube} hue="violet" title="Ce que le modèle a lu">
              <span className="eyebrow">Mots-clés du message</span><Terms list={res.keywords} />
              <button className="eyebrow link" onClick={() => go("clusters", String(res.cluster.id))}>Cluster {res.cluster.id}, le plus proche</button><Terms list={res.cluster.terms} />
            </Card>
          </div>
        )}
      </div>
    </div>
  );
}
