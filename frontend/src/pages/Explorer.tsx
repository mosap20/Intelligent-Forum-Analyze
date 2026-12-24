import { ChatsCircle, FadersHorizontal, Graph } from "@phosphor-icons/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { track, useLoad, type ThreadDetail } from "../api";
import { go, plural, useApp, type Route } from "../app-context";
import { Card, Loading, Notice, Segmented, Terms, ThreadRow, TopicTag } from "../ui";

type List = { keywords: string[]; threads: { thread_id: string; title: string; n_messages: number }[] };
const FIRST = 12;
let lastTopic = "", lastThread = ""; // une vue par consultation, pas par retour sur la page

export default function Explorer({ route }: { route: Route }) {
  const { overview } = useApp();
  const detail = useLoad<ThreadDetail>(route.id ? `/api/threads/${route.id}` : null);
  const chosen = route.params.get("theme");
  // Le thème vient de l'adresse, sinon de la discussion ouverte (arrivée depuis une recherche).
  const [last, setLast] = useState("sci.space");
  const topic = chosen ?? (route.id ? detail.data?.newsgroup : undefined) ?? (route.id ? undefined : last);
  const [sort, setSort] = useState<"messages" | "title">("messages");
  const [filter, setFilter] = useState("");
  const [all, setAll] = useState(false);
  const list = useLoad<List>(topic ? `/api/threads?newsgroup=${topic}&sort=${sort}` : null);
  const reader = useRef<HTMLDivElement>(null);
  const t = detail.data;

  useEffect(() => { if (topic) setLast(topic); }, [topic]);
  useEffect(() => { if (topic && topic !== lastTopic) track("topic_view", { page: "Explorer", topic: lastTopic = topic }); }, [topic]);
  useEffect(() => {
    setAll(false);
    if (!t) return;
    if (lastThread !== t.thread_id) track("thread_view", { page: "Explorer", thread_id: t.thread_id, topic: t.newsgroup, meta: { suggestions: t.similar.map((s) => s.thread_id) } });
    lastThread = t.thread_id;
    reader.current?.closest(".page")?.scrollTo(0, 0);
  }, [t]);
  // Une thématique ouverte sans discussion montre la première de la liste.
  useEffect(() => {
    const first = list.data?.threads[0];
    if (!route.id && first && !list.loading) location.replace(`#/explorer/${first.thread_id}?theme=${topic}`);
  }, [route.id, list.data, list.loading, topic]);

  const shown = useMemo(() => {
    const s = filter.trim().toLowerCase();
    return list.data?.threads.filter((x) => !s || x.title.toLowerCase().includes(s)) ?? [];
  }, [list.data, filter]);
  const families = Object.entries(Object.groupBy(overview?.topics ?? [], (x) => x.family));
  const info = overview?.topics.find((x) => x.id === topic);
  const error = detail.error ?? list.error;
  return (
    <div className="explorer">
      <Card className="browser" icon={FadersHorizontal} hue="blue" title="Discussions"
        aside={list.data && <span className="count">{shown.length}</span>}>
        <label className="field">Thématique
          <select className="input" value={topic ?? ""} onChange={(e) => { setFilter(""); go("explorer", undefined, { theme: e.target.value }); }}>
            {!topic && <option value="" />}
            {families.map(([f, topics]) => <optgroup key={f} label={f}>{topics!.map((x) => <option key={x.id}>{x.id}</option>)}</optgroup>)}
          </select>
        </label>
        <div className="tools">
          <input className="input" type="search" placeholder="Filtrer les titres" aria-label="Filtrer les titres" value={filter} onChange={(e) => setFilter(e.target.value)} />
          <Segmented label="Trier par" value={sort} onChange={setSort} options={[{ value: "messages", label: "Taille" }, { value: "title", label: "A–Z" }]} />
        </div>
        {list.loading && !list.data && <Loading>Chargement des discussions…</Loading>}
        <ul className="picker" aria-busy={list.loading}>
          {shown.map((x) => (
            <li key={x.thread_id}>
              <a href={`#/explorer/${x.thread_id}?theme=${topic}`} aria-current={x.thread_id === route.id ? "true" : undefined}>
                <span>{x.title || "(sans titre)"}</span><small>{x.n_messages}</small>
              </a>
            </li>
          ))}
          {list.data && !shown.length && <li className="foot">Aucun titre ne contient « {filter} ».</li>}
        </ul>
      </Card>
      <div className="reader" ref={reader}>
        {error ? <Notice kind="bad" onRetry={() => { detail.retry(); list.retry(); }}>{error}</Notice>
          : !t ? <Loading>Ouverture de la discussion…</Loading> : (
          <article className="blur-in" key={t.thread_id}>
            <Card className="thread-head">
              <h2 className="thread-name">{t.title || "(sans titre)"}</h2>
              <div className="meta-row"><TopicTag id={t.newsgroup} /><span>{plural(t.n_messages, "message")}</span><code>{t.thread_id}</code></div>
              <Terms list={t.keywords} />
              {info && <p className="foot">Thématique : {info.description}.</p>}
            </Card>
            {t.messages.slice(0, all ? undefined : FIRST).map((m, i) => (
              <Card key={m.msg_id} className="message">
                <header><span className="count">{i + 1}</span><code>{m.msg_id}</code></header>
                <p>{m.text}</p>
              </Card>
            ))}
            {!all && t.messages.length > FIRST && (
              <button className="button" onClick={() => setAll(true)}>Afficher les {t.messages.length - FIRST} autres messages</button>
            )}
          </article>
        )}
      </div>
      <Card className="neighbours" icon={Graph} hue="violet" title="Discussions voisines">
        {t ? t.similar.map((s) => <ThreadRow key={s.thread_id} t={s} source="click_suggestion" page="Explorer" />)
          : <p className="foot"><ChatsCircle /> Ouvrez une discussion pour voir les plus proches.</p>}
      </Card>
    </div>
  );
}
