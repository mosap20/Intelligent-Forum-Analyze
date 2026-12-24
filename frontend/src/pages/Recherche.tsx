import { MagnifyingGlass } from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { track, useLoad, type Thread } from "../api";
import { go, plural, useApp, type Route } from "../app-context";
import { Card, Empty, Loading, Notice, Segmented, ThreadRow, TopicTag } from "../ui";

const IDEAS = ["space shuttle launch", "gun control", "jpeg image format", "motorcycle helmet"];
let logged = ""; // revenir sur la page ne compte pas une nouvelle recherche
type Mode = "lexical" | "semantic";

export default function Recherche({ route }: { route: Route }) {
  const { overview } = useApp();
  const q = route.params.get("q") ?? "";
  const mode: Mode = route.params.get("mode") === "semantic" ? "semantic" : "lexical";
  const theme = route.params.get("theme") ?? "";
  const [text, setText] = useState(q);
  useEffect(() => setText(q), [q]);
  const search = (next: { q?: string; mode?: Mode; theme?: string }) => {
    const p = { q: text.trim(), mode, theme, ...next };
    go("recherche", undefined, { q: p.q, mode: p.mode === "semantic" ? p.mode : "", theme: p.theme });
  };
  const url = q ? `/api/search?${new URLSearchParams({ q, mode, ...(theme && { newsgroup: theme }) })}` : null;
  const { data, error, loading, retry } = useLoad<Thread[]>(url);
  useEffect(() => {
    if (!data || !url || loading || logged === url) return;
    logged = url;
    track("search", { page: "Recherche", query: q, n_results: data.length, topic: data[0]?.newsgroup,
      meta: { mode: mode === "lexical" ? "Lexicale (TF-IDF)" : "Sémantique (embeddings)", filter: theme || "Toutes" } });
    // Une recherche par réponse reçue, pas par rendu.
  }, [data]); // eslint-disable-line react-hooks/exhaustive-deps
  const topics = [...new Set(data?.map((t) => t.newsgroup))].slice(0, 4);
  return (
    <div className="column">
      <Card className="searchbar">
        <form onSubmit={(e) => { e.preventDefault(); search({}); }}>
          <input className="input large" type="search" value={text} autoFocus onChange={(e) => setText(e.target.value)}
            placeholder="Votre recherche, en anglais" aria-label="Votre recherche, en anglais" />
          <button className="button primary" disabled={!text.trim()}><MagnifyingGlass />Rechercher</button>
        </form>
        <div className="tools">
          <Segmented<Mode> label="Méthode" value={mode} onChange={(m) => search({ mode: m })}
            options={[{ value: "lexical", label: "Mots exacts" }, { value: "semantic", label: "Sens" }]} />
          <span className="foot grow">{mode === "lexical" ? "TF-IDF : retrouve les mots de la requête." : "Embeddings : retrouve les discussions de même sens."}</span>
          <select className="input auto" aria-label="Thématique" value={theme} onChange={(e) => search({ theme: e.target.value })}>
            <option value="">Toutes les thématiques</option>{overview?.topics.map((t) => <option key={t.id}>{t.id}</option>)}
          </select>
        </div>
      </Card>
      {!q ? (
        <Empty icon={MagnifyingGlass} title="Que cherchez-vous ?">
          Les discussions datent des années 1990 et sont en anglais. Essayez :
          <span className="terms">{IDEAS.map((i) => <button key={i} className="chip" onClick={() => search({ q: i })}>{i}</button>)}</span>
        </Empty>
      ) : error && !loading ? <Notice kind="bad" onRetry={retry}>{error}</Notice>
        : loading ? <Loading>Recherche de « {q} »…</Loading>
        : data?.length ? (
          <div className="blur-in" key={url}>
            <div className="meta-row result-head"><span>{plural(data.length, "discussion")}, surtout dans</span>{topics.map((t) => <TopicTag key={t} id={t} />)}</div>
            <Card className="results">{data.map((t, i) => <ThreadRow key={t.thread_id} t={t} rank={i + 1} source="click_result" page="Recherche" query={q} />)}</Card>
          </div>
        ) : (
          <Empty icon={MagnifyingGlass} title="Aucune discussion trouvée">
            {mode === "lexical" ? "Vérifiez l'orthographe, essayez d'autres mots en anglais, ou passez à la recherche par sens." : "Essayez une autre formulation, ou retirez le filtre de thématique."}
          </Empty>
        )}
    </div>
  );
}
