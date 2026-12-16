"""Web Analytics (chapitre 04) : collecte des événements de navigation (SQLite)
et calcul des indicateurs (KPI).

Événements collectés (tous anonymes : identifiant de session aléatoire, aucun compte) :
  session_start, page_view, topic_view, thread_view, search, click_result,
  click_suggestion, classify, agent_launch, tool_call, agent_rating, feedback
Indicateurs demandés par l'énoncé : thématiques consultées, recherches fréquentes,
discussions populaires, taux d'interaction (+ indicateurs complémentaires).
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime

import pandas as pd

from .config import ANALYTICS_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    page        TEXT,
    topic       TEXT,
    thread_id   TEXT,
    query       TEXT,
    n_results   INTEGER,
    value       REAL,
    meta        TEXT,
    simulated   INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
"""

INTERACTION_EVENTS = ("search", "click_result", "click_suggestion", "classify",
                      "agent_launch", "agent_rating", "feedback")


def connect(path=ANALYTICS_DB) -> sqlite3.Connection:
    con = sqlite3.connect(path, check_same_thread=False)
    con.executescript(SCHEMA)
    return con


def log_event(session_id: str, event_type: str, page: str | None = None,
              topic: str | None = None, thread_id: str | None = None,
              query: str | None = None, n_results: int | None = None,
              value: float | None = None, meta: dict | None = None,
              ts: str | None = None, simulated: bool = False, con=None) -> None:
    def _scalar(v):
        return v if v is None or isinstance(v, (str, int, float)) else str(v)
    topic, thread_id, query = _scalar(topic), _scalar(thread_id), _scalar(query)
    own = con is None
    con = con or connect()
    con.execute(
        "INSERT INTO events (ts, session_id, event_type, page, topic, thread_id, query, "
        "n_results, value, meta, simulated) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (ts or datetime.now().isoformat(timespec="seconds"), session_id, event_type, page,
         topic, thread_id, query, n_results, value,
         json.dumps(meta, ensure_ascii=False) if meta else None, int(simulated)))
    con.commit()
    if own:
        con.close()


def load_events(include_simulated: bool = True, path=ANALYTICS_DB) -> pd.DataFrame:
    with closing(connect(path)) as con:
        q = "SELECT * FROM events" + ("" if include_simulated else " WHERE simulated = 0")
        df = pd.read_sql_query(q, con)
    df["ts"] = pd.to_datetime(df["ts"])
    df["date"] = df["ts"].dt.date
    return df


def reset(simulated_only: bool = True, path=ANALYTICS_DB) -> None:
    with closing(connect(path)) as con:
        con.execute("DELETE FROM events" + (" WHERE simulated = 1" if simulated_only else ""))
        con.commit()


# ------------------------------------------------------------------ KPI
def compute_kpis(ev: pd.DataFrame) -> dict:
    """Indicateurs synthétiques (valeurs scalaires) pour le tableau de bord et l'article."""
    if ev.empty:
        return {}
    sessions = ev["session_id"].nunique()
    by_type = ev["event_type"].value_counts()
    inter_sessions = ev[ev.event_type.isin(INTERACTION_EVENTS)]["session_id"].nunique()
    searches = ev[ev.event_type == "search"]
    thread_views = by_type.get("thread_view", 0)
    sugg_shown = ev[ev.event_type == "thread_view"]["meta"].notna().sum()
    ratings = ev[ev.event_type == "agent_rating"]["value"]
    sess_dur = ev.groupby("session_id")["ts"].agg(lambda s: (s.max() - s.min()).total_seconds())
    pages_per_session = ev[ev.event_type == "page_view"].groupby("session_id").size()
    bounce = (ev.groupby("session_id").size() <= 2).mean()
    return {
        "sessions": int(sessions),
        "events": int(len(ev)),
        "page_views": int(by_type.get("page_view", 0)),
        "thread_views": int(thread_views),
        "searches": int(len(searches)),
        # taux d'interaction = sessions avec ≥ 1 interaction active / sessions
        "interaction_rate": round(inter_sessions / sessions, 3),
        # interactions actives par session
        "interactions_per_session": round(
            ev.event_type.isin(INTERACTION_EVENTS).sum() / sessions, 2),
        "zero_result_rate": round((searches["n_results"] == 0).mean(), 3) if len(searches) else 0.0,
        "search_ctr": round(by_type.get("click_result", 0) / max(len(searches), 1), 3),
        "suggestion_ctr": round(by_type.get("click_suggestion", 0) / max(sugg_shown, 1), 3),
        "agent_launches": int(by_type.get("agent_launch", 0)),
        "agent_avg_rating": round(float(ratings.mean()), 2) if len(ratings) else None,
        "avg_session_duration_s": round(float(sess_dur.mean()), 1),
        "pages_per_session": round(float(pages_per_session.mean()), 2) if len(pages_per_session) else 0,
        "bounce_rate": round(float(bounce), 3),
    }


def top_topics(ev: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Thématiques consultées (vues de thématiques + vues de discussions)."""
    t = ev[ev.event_type.isin(["topic_view", "thread_view"]) & ev.topic.notna()]
    return (t.groupby("topic").agg(views=("id", "count"), sessions=("session_id", "nunique"))
            .sort_values("views", ascending=False).head(n).reset_index())


def frequent_searches(ev: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    s = ev[ev.event_type == "search"].copy()
    s["query_norm"] = s["query"].str.lower().str.strip()
    return (s.groupby("query_norm").agg(count=("id", "count"),
                                        avg_results=("n_results", "mean"),
                                        zero_result=("n_results", lambda x: int((x == 0).sum())))
            .sort_values("count", ascending=False).head(n).reset_index())


def popular_threads(ev: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    t = ev[ev.event_type.isin(["thread_view", "click_result", "click_suggestion"])
           & ev.thread_id.notna()]
    return (t.groupby(["thread_id", "topic"]).agg(views=("id", "count"),
                                                  sessions=("session_id", "nunique"))
            .sort_values("views", ascending=False).head(n).reset_index())


def daily_activity(ev: pd.DataFrame) -> pd.DataFrame:
    return (ev.groupby("date").agg(sessions=("session_id", "nunique"), events=("id", "count"))
            .reset_index())


def feature_usage(ev: pd.DataFrame) -> pd.DataFrame:
    return ev[ev.event_type == "page_view"].groupby("page").size() \
        .rename("views").sort_values(ascending=False).reset_index()


def funnel(ev: pd.DataFrame) -> pd.DataFrame:
    """Entonnoir : session -> recherche -> clic sur un résultat -> discussion lue -> agent."""
    s = ev.groupby("session_id")["event_type"].apply(set)
    steps = [("Sessions", lambda x: True),
             ("Recherche", lambda x: "search" in x),
             ("Clic résultat", lambda x: "click_result" in x),
             ("Discussion lue", lambda x: "thread_view" in x),
             ("Agent lancé", lambda x: "agent_launch" in x)]
    return pd.DataFrame({"step": [n for n, _ in steps],
                         "sessions": [int(s.map(f).sum()) for _, f in steps]})


def agent_tool_usage(ev: pd.DataFrame) -> pd.DataFrame:
    t = ev[ev.event_type == "tool_call"]
    return t.groupby("query").size().rename("calls").sort_values(ascending=False).reset_index() \
        .rename(columns={"query": "tool"})
