"""Services « métier » réutilisés par l'application et par l'agent :
recherche par similarité, discussions voisines, classification, mots-clés."""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import normalize

from .artifacts import Artifacts
from .config import NEWSGROUPS, TOPIC_DESCRIPTIONS
from .features import top_terms_for_doc
from .preprocessing import preprocess_to_string


class ForumService:
    def __init__(self, art: Artifacts | None = None):
        self.a = art or Artifacts()

    # ---------- vectorisation ----------
    def vectorize(self, text: str):
        return self.a.tfidf.transform([preprocess_to_string(text)])

    # ---------- recherche ----------
    def search_messages(self, query: str, k: int = 10, newsgroup: str | None = None,
                        min_score: float = 0.05) -> list[dict]:
        q = self.vectorize(query)
        if q.nnz == 0:
            return []
        scores = (self.a.X @ q.T).toarray().ravel()
        if newsgroup:
            scores = np.where(self.a.df["newsgroup"].to_numpy() == newsgroup, scores, 0)
        top = np.argsort(scores)[::-1][:k]
        out = []
        for i in top:
            if scores[i] < min_score:
                break
            r = self.a.df.iloc[i]
            out.append({"msg_id": r.msg_id, "thread_id": r.thread_id, "newsgroup": r.newsgroup,
                        "subject": r.subject_norm, "score": round(float(scores[i]), 4),
                        "snippet": r.text[:300]})
        return out

    def search_threads(self, query: str, k: int = 10, newsgroup: str | None = None,
                       min_score: float = 0.05) -> list[dict]:
        q = self.vectorize(query)
        if q.nnz == 0:
            return []
        scores = (self.a.T @ q.T).toarray().ravel()
        if newsgroup:
            scores = np.where(self.a.threads["newsgroup"].to_numpy() == newsgroup, scores, 0)
        top = np.argsort(scores)[::-1][:k]
        return [self._thread_dict(i, scores[i]) for i in top if scores[i] >= min_score]

    def similar_threads(self, thread_id: str, k: int = 5) -> list[dict]:
        i = self.a.row_of_thread[thread_id]
        scores = (self.a.T @ self.a.T[i].T).toarray().ravel()
        scores[i] = -1
        top = np.argsort(scores)[::-1][:k]
        return [self._thread_dict(j, scores[j]) for j in top]

    def similar_messages(self, msg_id: str, k: int = 5) -> list[dict]:
        i = self.a.row_of_msg[msg_id]
        scores = (self.a.X @ self.a.X[i].T).toarray().ravel()
        scores[i] = -1
        top = np.argsort(scores)[::-1][:k]
        return [{"msg_id": self.a.df.msg_id.iloc[j], "thread_id": self.a.df.thread_id.iloc[j],
                 "subject": self.a.df.subject_norm.iloc[j], "score": round(float(scores[j]), 4)}
                for j in top]

    def _thread_dict(self, i: int, score: float) -> dict:
        t = self.a.threads.iloc[i]
        return {"thread_id": t.thread_id, "title": t.title, "newsgroup": t.newsgroup,
                "family": t.family, "n_messages": int(t.n_messages),
                "score": round(float(score), 4)}

    # ---------- discussions ----------
    def thread_messages(self, thread_id: str) -> list[dict]:
        ids = self.a.threads.iloc[self.a.row_of_thread[thread_id]].msg_ids
        rows = self.a.df.iloc[[self.a.row_of_msg[m] for m in ids]]
        return rows[["msg_id", "newsgroup", "subject_norm", "text"]].to_dict("records")

    def thread_keywords(self, thread_id: str, n: int = 10) -> list[str]:
        return top_terms_for_doc(self.a.T[self.a.row_of_thread[thread_id]],
                                 self.a.feature_names, n)

    # ---------- classification ----------
    def classify(self, text: str, top: int = 3) -> dict:
        x = self.vectorize(text)
        if x.nnz == 0:
            return {"error": "texte vide après prétraitement"}
        p_nb = self.a.nb.predict_proba(x)[0]
        p_knn = self.a.knn.predict_proba(x)[0]
        nb_top = np.argsort(p_nb)[::-1][:top]
        knn_top = np.argsort(p_knn)[::-1][:top]
        return {
            "naive_bayes": [{"topic": NEWSGROUPS[c], "proba": round(float(p_nb[c]), 3)}
                            for c in nb_top],
            "knn": [{"topic": NEWSGROUPS[c], "proba": round(float(p_knn[c]), 3)}
                    for c in knn_top],
            "keywords": top_terms_for_doc(x[0], self.a.feature_names, 8),
            "description": TOPIC_DESCRIPTIONS[NEWSGROUPS[nb_top[0]]],
        }

    def cluster_of_text(self, text: str) -> int:
        z = normalize(self.a.svd.transform(self.vectorize(text)))
        # le K-means est entraîné sur des vecteurs float32 : même type à la prédiction
        z = z.astype(self.a.kmeans.cluster_centers_.dtype)
        return int(self.a.kmeans.predict(z)[0])
