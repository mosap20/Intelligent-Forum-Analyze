"""API HTTP de l'Intelligent Forum Analyzer, utilisée par l'interface React (frontend/).

Lancement :  uvicorn api.main:app --port 8000
Toute la logique métier reste dans src/ ; ce module ne fait que l'exposer.
Si frontend/dist existe (npm run build), l'interface est servie à la même adresse.
"""
from __future__ import annotations

import json
import queue
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import date
from typing import Literal

import numpy as np
import ollama
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import analytics, llm
from src.config import (AGENT_LOG_DIR, CORPUS_PATH, EMBED_MODEL, FAMILIES, MODELS_DIR, NEWSGROUPS,
                        OLLAMA_MODEL, ROOT, TABLES_DIR, THREADS_PATH, TOPIC_DESCRIPTIONS)

DIST = ROOT / "frontend" / "dist"
MISSING_DATA = ("Données absentes : téléchargez data_models.zip depuis la page Releases du dépôt "
                "et décompressez-le à la racine du projet, puis relancez l'API.")
MISSING_LLM = "Ollama ne répond pas. Lancez l'application Ollama (ou « ollama serve »), puis réessayez."


# ------------------------------------------------------------------ ressources
class Resources:
    """Modèles chargés une seule fois, en arrière-plan, au démarrage."""

    def __init__(self):
        self.service = None
        self.agent = None
        self.error: str | None = None
        self.loading = False
        self.lock = threading.Lock()        # chargement
        self.agent_lock = threading.Lock()  # l'agent garde un contexte : une exécution à la fois

    def data_present(self) -> bool:
        return all(p.exists() for p in (CORPUS_PATH, THREADS_PATH, MODELS_DIR / "meta.json"))

    def load(self):
        with self.lock:
            if self.service or not self.data_present():
                return
            self.loading = True
            try:
                from src.search import ForumService
                self.service, self.error = ForumService(), None
            except Exception as e:  # affiché dans l'interface plutôt que perdu dans un thread
                self.error = f"Chargement des modèles impossible : {e}"
            finally:
                self.loading = False

    def get(self):
        if not self.service:
            self.load()
        if not self.service:
            raise HTTPException(503, self.error or MISSING_DATA)
        return self.service

    def get_agent(self):
        svc = self.get()
        if not self.agent:
            from src.agent import ForumAgent
            self.agent = ForumAgent(svc)
        return self.agent


res = Resources()


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=res.load, daemon=True).start()
    yield


app = FastAPI(title="Intelligent Forum Analyzer", lifespan=lifespan)


def need_llm():
    if not llm.is_available():
        raise HTTPException(503, MISSING_LLM)


@app.exception_handler(FileNotFoundError)
def missing_file(_: Request, e: FileNotFoundError):
    return JSONResponse({"detail": str(e)}, 503)


@app.exception_handler(ollama.ResponseError)
def ollama_failed(_: Request, e: ollama.ResponseError):
    return JSONResponse({"detail": f"Ollama a refusé la demande : {e.error}. Vérifiez que les modèles sont installés "
                                   f"(ollama pull {OLLAMA_MODEL}, ollama pull {EMBED_MODEL})."}, 503)


@app.exception_handler(Exception)
def unexpected(_: Request, e: Exception):
    return JSONResponse({"detail": f"Erreur du serveur : {type(e).__name__}. Le détail est dans le terminal de l'API."}, 500)


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON valide (NaN devient null, dates en ISO)."""
    return json.loads(df.to_json(orient="records", date_format="iso", force_ascii=False))


# ------------------------------------------------------------------ état et référentiel
@app.get("/api/status")
def status():
    svc = res.service
    return {
        "ready": svc is not None,
        "loading": res.loading,
        "error": None if svc or res.loading else (res.error or (None if res.data_present() else MISSING_DATA)),
        "llm": llm.is_available(),
        "llm_model": OLLAMA_MODEL,
        "embed_model": EMBED_MODEL,
        "semantic_index": (MODELS_DIR / "embeddings.npy").exists(),
        "messages": len(svc.a.df) if svc else None,
        "threads": len(svc.a.threads) if svc else None,
    }


@app.get("/api/overview")
def overview():
    """Chiffres publiés dans results/tables : disponibles même sans les modèles."""
    stats = json.loads((TABLES_DIR / "corpus_stats.json").read_text(encoding="utf-8"))
    counts = pd.read_csv(TABLES_DIR / "corpus_per_class.csv")
    group_col = next(c for c in counts.columns if counts[c].isin(NEWSGROUPS).all())
    if "total" in counts:
        size = counts["total"]
    else:
        size = counts[[c for c in ("train", "test") if c in counts]].sum(axis=1)
    sizes = dict(zip(counts[group_col], size.astype(int)))
    models = pd.read_csv(TABLES_DIR / "model_comparison.csv").sort_values("F1 (macro)", ascending=False)
    lengths = None
    if res.service:
        chars = res.service.a.df["text"].str.len().clip(lower=10)
        hist, edges = np.histogram(np.log10(chars), bins=72, range=(1.3, 4.5))
        lengths = {"counts": hist.tolist(), "edges": [round(float(10 ** e)) for e in edges]}
    return {
        "stats": stats,
        "topics": [{"id": g, "family": FAMILIES[g], "description": TOPIC_DESCRIPTIONS[g],
                    "messages": int(sizes.get(g, 0))} for g in NEWSGROUPS],
        "models": [{"name": r["modèle"], "f1": r["F1 (macro)"], "accuracy": r["accuracy"]}
                   for r in records(models)],
        "lengths": lengths,
    }


# ------------------------------------------------------------------ explorer
@app.get("/api/threads")
def list_threads(newsgroup: str, sort: Literal["messages", "title"] = "messages"):
    if newsgroup not in FAMILIES:
        raise HTTPException(404, "Thématique inconnue.")
    a = res.get().a
    th = a.threads[a.threads.newsgroup == newsgroup]
    th = th.sort_values("n_messages", ascending=False, kind="stable") if sort == "messages" \
        else th.sort_values("title")
    return {"keywords": a.meta["class_terms"][newsgroup][:10],
            "threads": records(th[["thread_id", "title", "n_messages"]])}


@app.get("/api/threads/{thread_id}")
def thread(thread_id: str):
    svc = res.get()
    if thread_id not in svc.a.row_of_thread:
        raise HTTPException(404, "Discussion introuvable.")
    info = svc._thread_dict(svc.a.row_of_thread[thread_id], 0)
    return {**info, "keywords": svc.thread_keywords(thread_id, 10),
            "messages": [{"msg_id": m["msg_id"], "text": m["text"]}
                         for m in svc.thread_messages(thread_id)],
            "similar": svc.similar_threads(thread_id, k=5)}


# ------------------------------------------------------------------ recherche
@app.get("/api/search")
def search(q: str = Query(min_length=1, max_length=500), mode: Literal["lexical", "semantic"] = "lexical",
           newsgroup: str | None = None):
    svc = res.get()
    if newsgroup and newsgroup not in FAMILIES:
        raise HTTPException(404, "Thématique inconnue.")
    if mode == "lexical":
        return svc.search_threads(q, k=10, newsgroup=newsgroup)
    need_llm()
    from src.rag import semantic_search
    out: dict[str, dict] = {}
    for h in semantic_search(q, k=25, newsgroup=newsgroup):
        out.setdefault(h["thread_id"], svc._thread_dict(svc.a.row_of_thread[h["thread_id"]], h["score"]))
    return list(out.values())[:10]


# ------------------------------------------------------------------ classifier
class ClassifyIn(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    llm: bool = False


@app.get("/api/example")
def example():
    df = res.get().a.df
    r = df[df.split == "test"].sample(1).iloc[0]
    return {"text": r.text[:1500], "topic": r.newsgroup}


@app.post("/api/classify")
def classify(body: ClassifyIn):
    svc = res.get()
    out = svc.classify(body.text)
    if "error" in out:
        raise HTTPException(422, "Aucun mot exploitable dans ce message. Collez un texte plus long, en anglais.")
    cluster = svc.cluster_of_text(body.text)
    out["cluster"] = {"id": cluster, "terms": svc.a.meta["cluster_terms"][str(cluster)][:8]}
    if body.llm and llm.is_available():  # sinon, les classifieurs répondent seuls
        a, dt = llm.ask(llm.classify_prompt(body.text, "desc"), num_predict=20)
        cands = [r["topic"] for r in out["naive_bayes"]]
        h, dt2 = llm.ask(llm.hybrid_prompt(body.text, cands), num_predict=20)
        out["llm"] = {"topic": llm.parse_label(a) or a, "seconds": round(dt, 1)}
        out["hybrid"] = {"topic": llm.parse_label(h, cands) or h, "seconds": round(dt2, 1)}
    return out


# ------------------------------------------------------------------ clusters
@app.get("/api/clusters")
def clusters():
    a = res.get().a
    ct = pd.crosstab(a.df.cluster, a.df.newsgroup).reindex(columns=NEWSGROUPS, fill_value=0)
    out = []
    for cid, row in ct.iterrows():
        size = int(row.sum())
        out.append({"id": int(cid), "size": size, "majority": row.idxmax(),
                    "purity": round(float(row.max() / size), 4),
                    "terms": a.meta["cluster_terms"][str(cid)][:10],
                    "shares": [round(float(v / size), 4) for v in row]})
    return {"topics": NEWSGROUPS, "clusters": sorted(out, key=lambda c: -c["purity"])}


@app.get("/api/clusters/{cid}/threads")
def cluster_threads(cid: int):
    svc = res.get()
    ids = svc.a.df[svc.a.df.cluster == cid].thread_id.value_counts().head(8).index
    if not len(ids):
        raise HTTPException(404, "Cluster inconnu.")
    return [svc._thread_dict(svc.a.row_of_thread[t], 0) for t in ids]


# ------------------------------------------------------------------ RAG
class RagIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    temperature: float = Field(0.2, ge=0, le=1.5)


@app.post("/api/rag")
def rag(body: RagIn):
    res.get()
    need_llm()
    from src.rag import rag_answer
    return rag_answer(body.question, k=5, temperature=body.temperature)


# ------------------------------------------------------------------ agent
class AgentIn(BaseModel):
    query: str = Field(min_length=1, max_length=500)


@app.post("/api/agent")
def agent(body: AgentIn):
    """Une ligne JSON par étape, puis le résultat : l'interface suit l'agent en direct."""
    ag = res.get_agent() if llm.is_available() else need_llm()
    if not res.agent_lock.acquire(blocking=False):
        raise HTTPException(409, "L'agent traite déjà un sujet. Attendez la fin de l'exécution en cours.")
    q: queue.Queue = queue.Queue()

    def work():
        try:
            run = ag.run(body.query, on_step=lambda s: q.put({"type": "step", "step": asdict(s)}))
            q.put({"type": "done", "run": run.to_dict()})
        except Exception as e:
            q.put({"type": "error", "message": f"L'agent s'est arrêté : {e}"})
        finally:
            res.agent_lock.release()
            q.put(None)

    threading.Thread(target=work, daemon=True).start()

    def lines():
        while (item := q.get()) is not None:
            yield json.dumps(item, ensure_ascii=False, default=str) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


def _logs() -> dict[str, dict]:
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in AGENT_LOG_DIR.glob("*.json")]
    return {r["run_id"]: r for r in sorted(runs, key=lambda r: r["started_at"], reverse=True)}


@app.get("/api/agent/runs")
def agent_runs():
    """Exécutions journalisées dans results/agent_logs (consultables sans Ollama)."""
    return [{k: r.get(k) for k in ("run_id", "query", "started_at", "status", "theme", "total_s")}
            for r in _logs().values()]


@app.get("/api/agent/runs/{run_id}")
def agent_run(run_id: str):
    run = _logs().get(run_id)
    if not run:
        raise HTTPException(404, "Exécution introuvable.")
    return run


# ------------------------------------------------------------------ web analytics
class EventIn(BaseModel):
    session_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    event_type: Literal["session_start", "page_view", "topic_view", "thread_view", "search", "click_result",
                        "click_suggestion", "classify", "agent_launch", "tool_call", "agent_rating", "feedback"]
    page: str | None = Field(None, max_length=60)
    topic: str | None = Field(None, max_length=60)
    thread_id: str | None = Field(None, max_length=20)
    query: str | None = Field(None, max_length=1000)
    n_results: int | None = None
    value: float | None = None
    meta: dict | None = None


@app.post("/api/events", status_code=204)
def add_event(e: EventIn):
    analytics.log_event(**e.model_dump())


def _events(source: str, start: date | None, end: date | None) -> pd.DataFrame:
    ev = analytics.load_events()
    if source != "all":
        ev = ev[ev.simulated == (1 if source == "simulated" else 0)]
    if start:
        ev = ev[ev.date >= start]
    if end:
        ev = ev[ev.date <= end]
    return ev


Source = Literal["all", "real", "simulated"]


@app.get("/api/dashboard")
def dashboard(source: Source = "all", start: date | None = None, end: date | None = None):
    every = analytics.load_events()
    if every.empty:
        return {"range": None, "kpis": None}
    out = {"range": [str(every.date.min()), str(every.date.max())], "kpis": None}
    ev = _events(source, start, end)
    if ev.empty:
        return out
    popular = analytics.popular_threads(ev, 8)
    if res.service:
        popular["title"] = popular.thread_id.map(res.service.a.threads.set_index("thread_id")["title"])
    empty = ev[(ev.event_type == "search") & (ev.n_results == 0)]["query"].str.lower().value_counts().head(8)
    ratings = ev[ev.event_type == "agent_rating"].value.astype(int).value_counts()
    days = analytics.daily_activity(ev)
    days["date"] = days["date"].astype(str)
    return {**out, "kpis": analytics.compute_kpis(ev),
            "topics": records(analytics.top_topics(ev, 12)),
            "searches": records(analytics.frequent_searches(ev, 10)),
            "empty_searches": [{"query": q, "count": int(n)} for q, n in empty.items()],
            "popular": records(popular), "funnel": records(analytics.funnel(ev)), "days": records(days),
            "features": records(analytics.feature_usage(ev)),
            "ratings": [int(ratings.get(i, 0)) for i in range(1, 6)],
            "tools": records(analytics.agent_tool_usage(ev))}


@app.get("/api/dashboard/events.csv")
def events_csv(source: Source = "all", start: date | None = None, end: date | None = None):
    csv = _events(source, start, end).to_csv(index=False)
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=events.csv"})


# ------------------------------------------------------------------ interface compilée
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")
    app.mount("/fonts", StaticFiles(directory=DIST / "fonts"), name="fonts")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Route inconnue.")
        return FileResponse(DIST / ("favicon.svg" if path == "favicon.svg" else "index.html"))
