import {
  ChartLine, ChatsCircle, CirclesThreePlus, Desktop, MagnifyingGlass, Moon, Robot, SidebarSimple,
  SquaresFour, Sun, Tag, TreeStructure, type Icon,
} from "@phosphor-icons/react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentType } from "react";
import { flushSync } from "react-dom";
import { get, track, useLoad, type Overview, type Status } from "./api";
import { AppContext, go, href, useRoute, type Route } from "./app-context";
import { Segmented } from "./ui";
import Accueil from "./pages/Accueil";
import Agent from "./pages/Agent";
import Assistant from "./pages/Assistant";
import Classifier from "./pages/Classifier";
import Clusters from "./pages/Clusters";
import Explorer from "./pages/Explorer";
import Recherche from "./pages/Recherche";
import Tableau from "./pages/Tableau";

/* `event` : nom de page enregistré par src/analytics.py, identique à celui de l'ancienne interface. */
type Page = { id: string; label: string; event: string; sub: string; icon: Icon; view: ComponentType<{ route: Route }> };
const MAIN: Page[] = [
  { id: "accueil", label: "Accueil", event: "Accueil", sub: "Une archive de forums, explorée en local", icon: SquaresFour, view: Accueil },
  { id: "explorer", label: "Explorer", event: "Explorer", sub: "Parcourir les thématiques et lire les discussions", icon: ChatsCircle, view: Explorer },
  { id: "recherche", label: "Recherche", event: "Recherche", sub: "Par mots exacts ou par sens", icon: MagnifyingGlass, view: Recherche },
  { id: "agent", label: "Agent", event: "Agent", sub: "La synthèse d'un sujet, étape par étape", icon: Robot, view: Agent },
  { id: "assistant", label: "Assistant RAG", event: "Assistant RAG", sub: "Une question, une réponse sourcée", icon: TreeStructure, view: Assistant },
];
const MORE: Page[] = [
  { id: "classifier", label: "Classifier", event: "Classifier", sub: "Prédire la thématique d'un message", icon: Tag, view: Classifier },
  { id: "clusters", label: "Clusters", event: "Clusters", sub: "Les sujets découverts sans étiquettes", icon: CirclesThreePlus, view: Clusters },
  { id: "tableau", label: "Tableau de bord", event: "Tableau de bord", sub: "L'usage de la plateforme", icon: ChartLine, view: Tableau },
];
const PAGES = [...MAIN, ...MORE];

type Theme = "system" | "light" | "dark";
const darkMedia = matchMedia("(prefers-color-scheme: dark)");
function useTheme() {
  const [theme, set] = useState<Theme>(() => (localStorage.getItem("theme") as Theme) || "system");
  useEffect(() => {
    const apply = () => {
      document.documentElement.dataset.theme = theme === "dark" || (theme === "system" && darkMedia.matches) ? "dark" : "light";
    };
    apply();
    darkMedia.addEventListener("change", apply);
    return () => darkMedia.removeEventListener("change", apply);
  }, [theme]);
  const change = (next: Theme) => {
    localStorage.setItem("theme", next);
    const paint = () => flushSync(() => set(next));
    if (document.startViewTransition && !matchMedia("(prefers-reduced-motion: reduce)").matches)
      document.startViewTransition(paint);
    else paint();
  };
  return [theme, change] as const;
}

function Rail({ current, mini, status, openSearch }: {
  current: string; mini: boolean; status?: Status; openSearch: () => void;
}) {
  const rail = useRef<HTMLElement>(null);
  const thumb = useRef<HTMLSpanElement>(null);
  const [theme, setTheme] = useTheme();
  // La touche sélectionnée est un seul élément qui glisse d'une entrée à l'autre.
  const place = useCallback((glide: boolean) => {
    const a = rail.current?.querySelector<HTMLElement>("nav a.on");
    const t = thumb.current;
    if (!a || !t) return;
    if (glide) t.setAttribute("data-settled", ""); else t.removeAttribute("data-settled");
    t.style.transform = `translateY(${a.offsetTop + a.closest("nav")!.offsetTop}px)`;
  }, []);
  const first = useRef(true);
  useLayoutEffect(() => { place(!first.current); first.current = false; }, [current, place]);
  useEffect(() => {
    const watch = new ResizeObserver(() => place(false));
    watch.observe(rail.current!);
    return () => watch.disconnect();
  }, [place]);

  const links = (pages: Page[], label: string) => (
    <nav aria-label={label}>
      {pages.map(({ id, label: text, icon: I }) => (
        <a key={id} href={href(id)} className={id === current ? "on" : ""} title={mini ? text : undefined}
          aria-label={text} aria-current={id === current ? "page" : undefined}>
          <I weight={id === current ? "fill" : "regular"} /><span className="label">{text}</span>
        </a>
      ))}
    </nav>
  );
  const [state, word] = !status ? ["slate", "Connexion à l'API…"]
    : status.error ? ["red", "Données absentes"]
    : status.loading ? ["blue", "Chargement des modèles…"]
    : status.llm ? ["green", "Tout est prêt"] : ["amber", "Ollama est arrêté"];
  return (
    <aside className="rail" ref={rail}>
      <a className="brand" href={href("accueil")} aria-label="Forum Analyzer, accueil">
        <img className="logo" src="/favicon.svg" alt="" /><span className="brand-name">forum analyzer</span>
      </a>
      <button className="search-well" onClick={openSearch} aria-label="Rechercher" title={mini ? "Rechercher" : undefined}>
        <MagnifyingGlass /><span className="label">Rechercher</span><kbd>⌘K</kbd>
      </button>
      <span className="rail-thumb" ref={thumb} />
      {links(MAIN, "Navigation principale")}
      <div className="spacer" />
      <div className="more"><div className="rail-label">Analyse</div>{links(MORE, "Analyse")}</div>
      <div className="railfoot">
        <div className="footrow">
          <Segmented<Theme> icons label="Thème" value={theme} onChange={setTheme} options={[
            { value: "system", label: "Système", icon: Desktop }, { value: "light", label: "Clair", icon: Sun },
            { value: "dark", label: "Sombre", icon: Moon }]} />
        </div>
        <div className="footrow state" title={word}><i className="dot" style={{ background: `var(--${state})` }} /><span className="label">{word}</span></div>
      </div>
    </aside>
  );
}

/** ⌘K : pages, thématiques, ou recherche dans les discussions. Ouverture sans animation. */
function Palette({ close, overview }: { close: () => void; overview?: Overview }) {
  const [q, setQ] = useState("");
  const [at, setAt] = useState(0);
  const box = useRef<HTMLDialogElement>(null);
  useEffect(() => { box.current?.showModal(); }, []);
  const items = useMemo(() => {
    const s = q.trim().toLowerCase();
    const has = (t: string) => t.toLowerCase().includes(s);
    return [
      ...(s ? [
        { key: "q", icon: MagnifyingGlass, text: `Rechercher « ${q.trim()} »`, note: "Discussions", run: () => go("recherche", undefined, { q: q.trim() }) },
        { key: "a", icon: Robot, text: `Demander à l'agent « ${q.trim()} »`, note: "Agent", run: () => go("agent", undefined, { q: q.trim() }) },
      ] : []),
      ...PAGES.filter((p) => has(p.label) || has(p.sub)).map((p) => ({ key: p.id, icon: p.icon, text: p.label, note: "Page", run: () => go(p.id) })),
      ...(s ? overview?.topics ?? [] : []).filter((t) => has(t.id) || has(t.description) || has(t.family)).slice(0, 6)
        .map((t) => ({ key: t.id, icon: Tag, text: t.id, note: t.family, run: () => go("explorer", undefined, { theme: t.id }) })),
    ];
  }, [q, overview]);
  const run = (i: number) => { items[i]?.run(); close(); };
  useEffect(() => { box.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" }); }, [at]);
  return (
    <dialog ref={box} className="palette" aria-label="Rechercher" onClose={close}
      onClick={(e) => e.target === e.currentTarget && close()}>
      <div className="palette-in">
        <MagnifyingGlass />
        <input autoFocus value={q} placeholder="Une page, une thématique, un sujet" role="combobox" aria-expanded="true"
          aria-controls="palette-list" aria-activedescendant={`item-${at}`} aria-label="Rechercher"
          onChange={(e) => { setQ(e.target.value); setAt(0); }}
          onKeyDown={(e) => {
            if (e.key === "Enter") { e.preventDefault(); run(at); }
            if (e.key === "ArrowDown") { e.preventDefault(); setAt((at + 1) % items.length); }
            if (e.key === "ArrowUp") { e.preventDefault(); setAt((at - 1 + items.length) % items.length); }
          }} />
      </div>
      <ul id="palette-list" role="listbox">
        {items.map(({ key, icon: I, text, note }, i) => (
          <li key={key} id={`item-${i}`} role="option" aria-selected={i === at} onPointerMove={() => setAt(i)} onClick={() => run(i)}>
            <I /><span>{text}</span><small>{note}</small>
          </li>
        ))}
      </ul>
    </dialog>
  );
}

export default function App() {
  const route = useRoute();
  const page = PAGES.find((p) => p.id === route.page) ?? PAGES[0];
  const [status, setStatus] = useState<Status>();
  const [toastText, setToast] = useState<{ text: string; n: number }>();
  const [palette, setPalette] = useState(false);
  const [small, setSmall] = useState(() => innerWidth < 1100);
  const [folded, setFolded] = useState(() => localStorage.getItem("rail") === "mini");
  const [intro, setIntro] = useState(() => !sessionStorage.getItem("arrived"));
  // Rechargé quand les modèles sont prêts : la distribution des longueurs en dépend.
  const { data: overview } = useLoad<Overview>(`/api/overview${status?.ready ? "?ready" : ""}`);

  useEffect(() => {
    let timer = 0, stopped = false;
    const poll = async () => {
      const s = await get<Status>("/api/status").catch(() => undefined);
      if (stopped) return;
      setStatus(s);
      timer = window.setTimeout(poll, s?.ready ? 30_000 : 2_500);
    };
    void poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, []);
  useEffect(() => {
    track("page_view", { page: page.event });
    document.title = `${page.label} · Forum Analyzer`;
    document.querySelector(".page")?.scrollTo(0, 0);
  }, [page]);
  useEffect(() => {
    sessionStorage.setItem("arrived", "1");
    const t = setTimeout(() => setIntro(false), 1200);
    const media = matchMedia("(max-width: 1099px)");
    const resize = () => setSmall(media.matches);
    const key = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setPalette((p) => !p); }
    };
    media.addEventListener("change", resize);
    addEventListener("keydown", key);
    return () => { clearTimeout(t); media.removeEventListener("change", resize); removeEventListener("keydown", key); };
  }, []);
  useEffect(() => {
    if (!toastText) return;
    const t = setTimeout(() => setToast(undefined), 2800);
    return () => clearTimeout(t);
  }, [toastText]);

  const toast = useCallback((text: string) => setToast((t) => ({ text, n: (t?.n ?? 0) + 1 })), []);
  const context = useMemo(() => ({ status, overview, toast }), [status, overview, toast]);
  const mini = small || folded;
  const View = page.view, Glyph = page.icon;
  return (
    <AppContext.Provider value={context}>
      <div className={`shell ${mini ? "mini" : ""} ${intro ? "intro" : ""}`}>
        <Rail current={page.id} mini={mini} status={status} openSearch={() => setPalette(true)} />
        <main className="main">
          <header className="topbar">
            {!small && (
              <button className="button quiet key" aria-label={folded ? "Déplier la barre latérale" : "Replier la barre latérale"}
                onClick={() => setFolded((f) => { localStorage.setItem("rail", f ? "full" : "mini"); return !f; })}>
                <SidebarSimple />
              </button>
            )}
            <span className="topbar-glyph"><Glyph weight="fill" /></span>
            <h1>{page.label}</h1><span className="sub">{page.sub}</span>
          </header>
          <div className="page" key={page.id}><View route={route} /></div>
        </main>
      </div>
      {palette && <Palette close={() => setPalette(false)} overview={overview} />}
      {toastText && <div className="toast" role="status" key={toastText.n}>{toastText.text}</div>}
    </AppContext.Provider>
  );
}
