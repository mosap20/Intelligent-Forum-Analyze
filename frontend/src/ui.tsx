import {
  ArrowRight, CheckCircle, Info, WarningCircle, type Icon,
} from "@phosphor-icons/react";
import { Fragment, useLayoutEffect, useRef, type CSSProperties, type ReactNode } from "react";
import { track, type Source, type Thread } from "./api";
import { go, href, plural, tone, useTopic } from "./app-context";

export function Card({ icon: I, title, aside, children, className = "", i = 0, hue, style }: {
  icon?: Icon; title?: ReactNode; aside?: ReactNode; children?: ReactNode; className?: string;
  i?: number; hue?: string; style?: CSSProperties;
}) {
  return (
    <section className={`card ${className}`} style={{ "--i": i, ...style } as CSSProperties}>
      {title && (
        <header className="card-head">
          {I && <span className="tile" style={hue ? { color: `var(--${hue})` } : undefined}><I weight="bold" /></span>}
          <h2>{title}</h2>
          {aside && <div className="aside">{aside}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export function Segmented<T extends string>({ value, options, onChange, label, icons }: {
  value: T; options: { value: T; label: string; icon?: Icon }[]; onChange: (v: T) => void;
  label: string; icons?: boolean;
}) {
  const root = useRef<HTMLDivElement>(null);
  const thumb = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const put = () => {
      const b = root.current?.querySelector<HTMLElement>('[aria-checked="true"]');
      if (!b || !thumb.current) return;
      thumb.current.style.width = `${b.offsetWidth}px`;
      thumb.current.style.transform = `translate(${b.offsetLeft}px, ${b.offsetTop}px)`;
    };
    put();
    const watch = new ResizeObserver(put); // la police arrive après le premier rendu
    watch.observe(root.current!);
    return () => watch.disconnect();
  }, [value]);
  const move = (step: number) => {
    const at = options.findIndex((o) => o.value === value);
    const next = (at + step + options.length) % options.length;
    onChange(options[next].value);
    root.current?.querySelectorAll("button")[next].focus();
  };
  return (
    <div ref={root} className={`seg slides ${icons ? "icons" : ""}`} role="radiogroup" aria-label={label}
      onKeyDown={(e) => {
        const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
        if (step) { e.preventDefault(); move(step); }
      }}>
      <span ref={thumb} className="seg-thumb" />
      {options.map(({ value: v, label: l, icon: I }) => (
        <button key={v} type="button" role="radio" aria-checked={v === value} tabIndex={v === value ? 0 : -1}
          aria-label={icons ? l : undefined} title={icons ? l : undefined} onClick={() => onChange(v)}>
          {icons && I ? <I /> : l}
        </button>
      ))}
    </div>
  );
}

export function TopicTag({ id }: { id: string }) {
  const topic = useTopic(id);
  return <span className={`tag ${tone(topic?.family)}`} title={topic?.family}>{id}</span>;
}
export const Terms = ({ list }: { list: string[] }) => (
  <div className="terms">{list.map((t) => <span className="chip" key={t}>{t}</span>)}</div>
);
export const Loading = ({ children }: { children: ReactNode }) => (
  <p className="loading" role="status"><span className="shimmer">{children}</span></p>
);
export function Notice({ kind = "info", children, onRetry }: {
  kind?: "info" | "warn" | "bad"; children: ReactNode; onRetry?: () => void;
}) {
  const I = kind === "info" ? Info : WarningCircle;
  return (
    <div className={`notice ${kind} blur-in`} role={kind === "bad" ? "alert" : "status"}>
      <I weight="fill" /><div>{children}</div>
      {onRetry && <button className="button small" onClick={onRetry}>Réessayer</button>}
    </div>
  );
}
export const Empty = ({ icon: I, title, children }: { icon: Icon; title: string; children: ReactNode }) => (
  <div className="empty"><span className="tile big"><I /></span><strong>{title}</strong><p>{children}</p></div>
);
export const Reveal = ({ open, children }: { open: boolean; children: ReactNode }) => (
  <div className={`reveal ${open ? "open" : ""}`} inert={!open}><div>{children}</div></div>
);

/** Une discussion cliquable ; `source` alimente les taux de clic du tableau de bord. */
export function ThreadRow({ t, source, page, query, rank, score = true }: {
  t: Thread; source: "click_result" | "click_suggestion"; page: string; query?: string; rank?: number; score?: boolean;
}) {
  return (
    <a className="thread-row" href={href("explorer", t.thread_id)}
      onClick={() => track(source, { page, thread_id: t.thread_id, topic: t.newsgroup, query })}>
      {rank && <span className="count">{rank}</span>}
      <span className="grow">
        <span className="thread-title">{t.title || "(sans titre)"}</span>
        <span className="meta-row">
          <TopicTag id={t.newsgroup} /><span>{plural(t.n_messages, "message")}</span>
          {score && t.score > 0 && <Score value={t.score} />}
        </span>
      </span>
      <ArrowRight className="go" />
    </a>
  );
}
export const Score = ({ value }: { value: number }) => (
  <span className="score" title="Similarité cosinus">
    <i><b style={{ width: `${Math.min(100, value * 100)}%` }} /></i>{value.toFixed(2).replace(".", ",")}
  </span>
);

/** Texte produit par le LLM : paragraphes, listes, gras et citations [M01234] cliquables. */
export function RichText({ text, sources = [] }: { text: string; sources?: Source[] }) {
  const inline = (s: string) =>
    s.split(/(\*\*[^*]+\*\*|\[?M\d{5}\]?)/g).map((part, i) => {
      const id = part.match(/^\[?(M\d{5})\]?$/)?.[1];
      if (id) {
        const src = sources.find((x) => x.msg_id === id);
        return src
          ? <button key={i} className="cite" title={src.subject} onClick={() => go("explorer", src.thread_id)}>{id}</button>
          : <span key={i} className="cite">{id}</span>;
      }
      return part.startsWith("**") ? <strong key={i}>{part.slice(2, -2)}</strong> : <Fragment key={i}>{part}</Fragment>;
    });
  const blocks: { list: boolean; lines: string[] }[] = [];
  for (const raw of text.split("\n")) {
    const line = raw.trim().replace(/^#+\s*/, "");
    if (!line) { blocks.push({ list: false, lines: [] }); continue; }
    const list = /^([-*•]|\d+[.)])\s+/.test(line);
    const last = blocks.at(-1);
    const clean = line.replace(/^([-*•]|\d+[.)])\s+/, "");
    if (last?.lines.length && last.list === list) last.lines.push(clean);
    else blocks.push({ list, lines: [clean] });
  }
  return (
    <div className="prose">
      {blocks.filter((b) => b.lines.length).map((b, i) => b.list
        ? <ul key={i}>{b.lines.map((l, j) => <li key={j}>{inline(l)}</li>)}</ul>
        : <p key={i}>{inline(b.lines.join(" "))}</p>)}
    </div>
  );
}
export const Done = () => <CheckCircle weight="fill" style={{ color: "var(--green)" }} />;
