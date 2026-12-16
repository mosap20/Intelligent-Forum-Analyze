"""Génère des sessions de navigation SIMULÉES (colonne simulated = 1) pour alimenter
le tableau de bord Web Analytics, comme l'autorise l'énoncé (« événements de test
anonymes ou simulés »).

Le simulateur utilise le vrai moteur de recherche de l'application : le nombre de
résultats, les discussions cliquées et les suggestions affichées sont donc réels ;
seul le comportement des visiteurs (choix, probabilités de clic) est simulé.

Usage : python -m scripts.simulate_traffic --sessions 400 --days 30
"""
from __future__ import annotations

import argparse
import random
import uuid
from datetime import datetime, timedelta

import numpy as np

from src import analytics
from src.config import NEWSGROUPS
from src.search import ForumService

# requêtes « humaines » (dont quelques-unes sans résultat : fautes, hors corpus)
EXTRA_QUERIES = ["clipper chip", "space shuttle", "gun control", "nhl playoffs", "windows 3.1 driver",
                 "scsi vs ide", "god existence", "motif widget", "migraine", "car engine",
                 "bike helmet", "israel", "baseball stats", "jpeg format", "for sale monitor",
                 "encryption key escrow", "hubble telescope", "bible", "printer driver", "x11 server",
                 "covid vaccine", "iphone 15", "bitcoin price", "tiktok", "chatgpt",
                 "spaec shutle", "hokey"]


def simulate(n_sessions: int = 400, days: int = 30, seed: int = 7, reset: bool = True):
    rng = np.random.RandomState(seed)
    random.seed(seed)
    svc = ForumService()
    con = analytics.connect()
    if reset:
        analytics.reset(simulated_only=True)
    # popularité des thématiques : loi de type Zipf sur un ordre aléatoire
    order = rng.permutation(NEWSGROUPS)
    pop = 1 / np.arange(1, 21) ** 0.8
    pop /= pop.sum()
    class_terms = svc.a.meta["class_terms"]
    start = datetime.now() - timedelta(days=days)

    for _ in range(n_sessions):
        sid = "sim-" + uuid.uuid4().hex[:10]
        # plus de trafic en semaine et en journée
        day = rng.randint(days)
        t = start + timedelta(days=int(day), hours=int(rng.choice(range(8, 23))),
                              minutes=int(rng.randint(60)))
        if t.weekday() >= 5 and rng.rand() < 0.4:
            t += timedelta(days=2)

        def log(ev, **kw):
            nonlocal t
            t += timedelta(seconds=int(rng.randint(5, 90)))
            analytics.log_event(sid, ev, ts=t.isoformat(timespec="seconds"), simulated=True,
                                con=con, **kw)

        log("session_start", page="Accueil")
        log("page_view", page="Accueil")
        if rng.rand() < 0.18:      # rebond
            continue
        topic = rng.choice(order, p=pop)
        n_actions = rng.randint(1, 6)
        for _a in range(n_actions):
            r = rng.rand()
            if r < 0.40:           # recherche
                log("page_view", page="Recherche")
                if rng.rand() < 0.75:
                    q = " ".join(rng.choice(class_terms[topic][:8], size=rng.randint(1, 3), replace=False))
                else:
                    q = random.choice(EXTRA_QUERIES)
                res = svc.search_threads(q, k=10)
                log("search", page="Recherche", query=q, n_results=len(res),
                    topic=res[0]["newsgroup"] if res else None)
                if res and rng.rand() < 0.65:
                    pick = res[min(int(rng.exponential(1.5)), len(res) - 1)]
                    log("click_result", page="Recherche", thread_id=pick["thread_id"],
                        topic=pick["newsgroup"], query=q)
                    _view_thread(log, svc, pick["thread_id"], pick["newsgroup"], rng)
            elif r < 0.70:         # navigation par thématique
                log("page_view", page="Explorer")
                log("topic_view", page="Explorer", topic=topic)
                th = svc.a.threads[svc.a.threads.newsgroup == topic]
                weights = th.n_messages.to_numpy() ** 1.2
                tid = th.thread_id.to_numpy()[rng.choice(len(th), p=weights / weights.sum())]
                _view_thread(log, svc, tid, topic, rng)
            elif r < 0.85:         # agent
                log("page_view", page="Agent")
                q = " ".join(class_terms[topic][:3])
                log("agent_launch", page="Agent", query=q, topic=topic)
                for tool in ["search_messages", "classify_topic", "summarize_messages",
                             "find_similar_discussions"]:
                    log("tool_call", page="Agent", query=tool, topic=topic)
                if rng.rand() < 0.6:
                    log("agent_rating", page="Agent", value=float(rng.choice([2, 3, 4, 4, 5, 5])),
                        topic=topic)
            elif r < 0.95:         # classification d'un texte
                log("page_view", page="Classifier")
                log("classify", page="Classifier", topic=topic)
                if rng.rand() < 0.3:
                    log("feedback", page="Classifier", topic=topic,
                        value=float(rng.rand() < 0.8))  # 1 = prédiction jugée correcte
            else:
                log("page_view", page="Clusters")
            if rng.rand() < 0.25:  # changement d'intérêt en cours de session
                topic = rng.choice(order, p=pop)
    con.close()


def _view_thread(log, svc, tid, topic, rng):
    sims = svc.similar_threads(tid, k=5)
    log("thread_view", page="Discussion", thread_id=tid, topic=topic,
        meta={"suggestions": [s["thread_id"] for s in sims]})
    if rng.rand() < 0.22:
        s = sims[rng.randint(len(sims))]
        log("click_suggestion", page="Discussion", thread_id=s["thread_id"], topic=s["newsgroup"])
        log("thread_view", page="Discussion", thread_id=s["thread_id"], topic=s["newsgroup"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=400)
    ap.add_argument("--days", type=int, default=30)
    args = ap.parse_args()
    simulate(args.sessions, args.days)
    ev = analytics.load_events()
    print(f"{len(ev)} événements, {ev.session_id.nunique()} sessions")
    print(analytics.compute_kpis(ev))
