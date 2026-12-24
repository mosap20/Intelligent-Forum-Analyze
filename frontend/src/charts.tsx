import { useEffect, useRef, useState, type ReactNode } from "react";
import { num } from "./app-context";

export function useSize<E extends HTMLElement>() {
  const ref = useRef<E>(null);
  const [size, set] = useState({ width: 0, height: 0 });
  useEffect(() => {
    const watch = new ResizeObserver(([e]) =>
      set({ width: Math.round(e.contentRect.width), height: Math.round(e.contentRect.height) }));
    watch.observe(ref.current!);
    return () => watch.disconnect();
  }, []);
  return [ref, size] as const;
}

export type Bar = { key: string; label: ReactNode; value: number; note?: ReactNode; tone?: string; onClick?: () => void };
/** Barres horizontales : libellé, barre, valeur. */
export function Bars({ rows, max, format = num, wide }: {
  rows: Bar[]; max?: number; format?: (n: number) => string; wide?: boolean;
}) {
  const top = max ?? Math.max(1, ...rows.map((r) => r.value));
  return (
    <ul className={`bars ${wide ? "wide" : ""}`}>
      {rows.map((r) => {
        const inner = <>
          <span className="bar-label">{r.label}</span>
          <span className="bar-track">
            <span style={{ width: `${(100 * r.value) / top}%`, minWidth: r.value ? 3 : 0, "--tone": `var(--${r.tone ?? "blue"})` } as object} />
          </span>
          <span className="bar-value">{format(r.value)}{r.note && <small>{r.note}</small>}</span>
        </>;
        return <li key={r.key}>{r.onClick ? <button onClick={r.onClick}>{inner}</button> : <div>{inner}</div>}</li>;
      })}
    </ul>
  );
}

/** Barre segmentée en petites touches : chaque segment vaut une part du total. */
export function Segments({ parts, count = 56 }: { parts: { key: string; value: number; tone: string }[]; count?: number }) {
  const total = parts.reduce((s, p) => s + p.value, 0) || 1;
  let sum = 0;
  const ends = parts.map((p) => (sum += p.value) / total);
  return (
    <div className="segments" aria-hidden="true">
      {Array.from({ length: count }, (_, i) => {
        const at = ends.findIndex((e) => (i + 0.5) / count <= e);
        return <i key={i} style={{ background: `var(--${parts[at < 0 ? parts.length - 1 : at].tone})` }} />;
      })}
    </div>
  );
}

const noise = (x: number, y: number) => {
  const n = Math.sin(x * 91.7 + y * 253.3) * 24634.6345;
  return n - Math.floor(n);
};
/** Courbe en trame de points : la texture est la donnée. */
export function Halftone({ values, labels, ticks, name, format }: {
  values: number[]; labels: string[]; ticks: string[]; name: string; format: (v: number, i: number) => string;
}) {
  const [box, { width, height }] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<number>();
  const [theme, setTheme] = useState(0);
  useEffect(() => {
    const watch = new MutationObserver(() => setTheme((n) => n + 1));
    watch.observe(document.documentElement, { attributeFilter: ["data-theme"] });
    return () => watch.disconnect();
  }, []);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx || !width || !height || !values.length) return;
    const ratio = devicePixelRatio || 1;
    ctx.canvas.width = width * ratio;
    ctx.canvas.height = height * ratio;
    ctx.scale(ratio, ratio);
    const css = getComputedStyle(document.documentElement);
    const ink = css.getPropertyValue("--coral").trim();
    const bed = css.getPropertyValue("--neutral-faint").trim();
    const step = 4, dot = 2.6, n = values.length, max = Math.max(1, ...values);
    const cols = Math.floor(width / step), rows = Math.floor(height / step);
    for (let c = 0; c < cols; c++) {
      const x = ((c + 0.5) / cols) * n - 0.5;
      const i = Math.max(0, Math.min(n - 1, Math.floor(x))), j = Math.min(n - 1, i + 1);
      const k = (1 - Math.cos(Math.max(0, Math.min(1, x - i)) * Math.PI)) / 2;
      const value = values[i] * (1 - k) + values[j] * k;
      const level = (value / max) * rows * 0.9;
      const lit = hover === undefined || Math.floor((c / cols) * n) === hover;
      for (let r = 0; r < rows; r++) {
        const inside = r < level && noise(c, r) < Math.min(0.97, 0.45 + (level - r) * 0.14);
        if (!inside && r > rows * 0.34) continue;
        ctx.fillStyle = inside ? ink : bed;
        ctx.globalAlpha = inside
          ? (0.2 + 0.8 * Math.min(1, r / (rows * 0.5))) * (lit ? 1 : 0.4)
          : 0.55 * (1 - r / (rows * 0.34));
        ctx.fillRect(c * step, height - (r + 1) * step, dot, dot);
      }
    }
  }, [values, width, height, hover, theme]);
  return (
    <div className="halftone">
      <div ref={box} className="halftone-plot" onPointerLeave={() => setHover(undefined)}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          setHover(Math.max(0, Math.min(values.length - 1, Math.floor(((e.clientX - r.left) / r.width) * values.length))));
        }}>
        <canvas ref={canvas} role="img" aria-label={name} />
        {hover !== undefined && values[hover] !== undefined && (
          <div className="tip" style={{ left: `clamp(80px, ${((hover + 0.5) / values.length) * 100}%, calc(100% - 80px))` }}>
            <strong>{format(values[hover], hover)}</strong><span>{labels[hover]}</span>
          </div>
        )}
      </div>
      <div className="ticks" aria-hidden="true">{ticks.map((t, i) => <span key={i}>{t}</span>)}</div>
    </div>
  );
}
