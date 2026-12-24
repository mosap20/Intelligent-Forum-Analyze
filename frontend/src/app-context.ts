import { createContext, useContext, useEffect, useState } from "react";
import type { Overview, Status, Topic } from "./api";

export type Route = { page: string; id?: string; params: URLSearchParams };
export function parseRoute(): Route {
  const [path, query] = location.hash.replace(/^#\/?/, "").split("?");
  const [page, id] = path.split("/").map(decodeURIComponent);
  return { page: page || "accueil", id: id || undefined, params: new URLSearchParams(query) };
}
export function href(page: string, id?: string, params?: Record<string, string>) {
  const q = params && new URLSearchParams(Object.entries(params).filter(([, v]) => v)).toString();
  return `#/${page}${id ? `/${encodeURIComponent(id)}` : ""}${q ? `?${q}` : ""}`;
}
export const go = (page: string, id?: string, params?: Record<string, string>) => {
  location.hash = href(page, id, params);
};
export function useRoute() {
  const [route, set] = useState(parseRoute);
  useEffect(() => {
    const on = () => set(parseRoute());
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);
  return route;
}

type App = { status?: Status; overview?: Overview; toast: (text: string) => void };
export const AppContext = createContext<App>({ toast: () => {} });
export const useApp = () => useContext(AppContext);

/** Une teinte par famille. Le rouge reste réservé aux erreurs. */
const TONES: Record<string, string> = {
  Informatique: "blue", Sciences: "violet", Sport: "cyan", Loisirs: "amber",
  Politique: "slate", Religion: "pink", "Petites annonces": "green",
};
export const tone = (family?: string) => TONES[family ?? ""] ?? "slate";
export function useTopic(id?: string): Topic | undefined {
  return useApp().overview?.topics.find((t) => t.id === id);
}

const nf = new Intl.NumberFormat("fr-FR");
export const num = (n?: number | null) => (n == null ? "–" : nf.format(n));
export const dec = (n: number, digits = 1) =>
  n.toLocaleString("fr-FR", { minimumFractionDigits: digits, maximumFractionDigits: digits });
export const pct = (n?: number | null, digits = 1) => (n == null ? "–" : `${dec(n * 100, digits)} %`);
export const plural = (n: number, one: string, many = `${one}s`) => `${num(n)} ${n < 2 ? one : many}`;
