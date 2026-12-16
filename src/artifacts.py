"""Construction et chargement des artefacts utilisés par l'application et l'agent.

Les hyperparamètres retenus proviennent des notebooks (results/tables/best_params.json).
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

from .config import MODELS_DIR, NEWSGROUPS, RANDOM_STATE, TABLES_DIR
from .data_loader import load_threads
from .features import make_tfidf, top_terms_per_class, train_word2vec
from .pipeline import load_preprocessed, split_train_test

DEFAULT_PARAMS = {"nb_alpha": 0.01, "knn_k": 10, "kmeans_k": 20, "svd_components": 100,
                  "tfidf_min_df": 3, "tfidf_max_df": 0.5}


def best_params() -> dict:
    p = dict(DEFAULT_PARAMS)
    f = TABLES_DIR / "best_params.json"
    if f.exists():
        p.update(json.loads(f.read_text()))
    return p


def build_all(verbose: bool = True) -> None:
    t0 = time.time()
    p = best_params()
    df = load_preprocessed()
    train, _ = split_train_test(df)

    tfidf = make_tfidf(min_df=p["tfidf_min_df"], max_df=p["tfidf_max_df"])
    tfidf.fit(train["tokens"])
    X_all = tfidf.transform(df["tokens"]).astype(np.float32)
    is_train = (df["split"] == "train").to_numpy()

    nb = MultinomialNB(alpha=p["nb_alpha"]).fit(X_all[is_train], df.loc[is_train, "label"])
    knn = KNeighborsClassifier(n_neighbors=p["knn_k"], metric="cosine", weights="distance",
                               algorithm="brute").fit(X_all[is_train], df.loc[is_train, "label"])

    # Clustering (LSA + K-means) sur tout le corpus
    svd = TruncatedSVD(n_components=p["svd_components"], random_state=RANDOM_STATE)
    Z = normalize(svd.fit_transform(X_all))
    km = KMeans(n_clusters=p["kmeans_k"], n_init=10, random_state=RANDOM_STATE).fit(Z)
    centroids_terms = svd.inverse_transform(km.cluster_centers_)
    fn = tfidf.get_feature_names_out()
    cluster_terms = {int(c): [fn[i] for i in centroids_terms[c].argsort()[::-1][:12]]
                     for c in range(p["kmeans_k"])}
    df_clusters = pd.DataFrame({"msg_id": df["msg_id"], "cluster": km.labels_})
    cluster_majority = (
        pd.crosstab(km.labels_, df["newsgroup"]).idxmax(axis=1).to_dict()
    )

    # Discussions : vecteur = moyenne normalisée des messages
    threads = load_threads()
    row_of = {m: i for i, m in enumerate(df["msg_id"])}
    rows, cols = [], []
    for ti, ids in enumerate(threads["msg_ids"]):
        for m in ids:
            rows.append(ti)
            cols.append(row_of[m])
    A = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(threads), len(df)))
    T = normalize(A @ X_all)

    # Word2Vec (exploration sémantique des mots dans l'app)
    w2v = train_word2vec([t.split() for t in df["tokens"]], epochs=10)

    class_terms = top_terms_per_class(X_all[is_train], df.loc[is_train, "label"].to_numpy(),
                                      fn, NEWSGROUPS, n=15)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(tfidf, MODELS_DIR / "tfidf.joblib")
    joblib.dump(nb, MODELS_DIR / "naive_bayes.joblib")
    joblib.dump(knn, MODELS_DIR / "knn.joblib")
    joblib.dump(svd, MODELS_DIR / "svd.joblib")
    joblib.dump(km, MODELS_DIR / "kmeans.joblib")
    sparse.save_npz(MODELS_DIR / "X_all.npz", X_all.tocsr())
    sparse.save_npz(MODELS_DIR / "thread_matrix.npz", T.tocsr())
    df_clusters.to_parquet(MODELS_DIR / "clusters.parquet", index=False)
    w2v.save(str(MODELS_DIR / "word2vec.model"))
    (MODELS_DIR / "meta.json").write_text(json.dumps({
        "params": p, "cluster_terms": cluster_terms,
        "cluster_majority": {int(k): v for k, v in cluster_majority.items()},
        "class_terms": class_terms, "built_in_s": round(time.time() - t0, 1),
    }, indent=2))
    if verbose:
        print(f"Artefacts construits en {time.time() - t0:.0f}s -> {MODELS_DIR}")


class Artifacts:
    """Chargement paresseux de tous les artefacts (un seul objet partagé)."""

    def __init__(self):
        if not (MODELS_DIR / "meta.json").exists():
            build_all()
        self.df = load_preprocessed()
        self.threads = load_threads()
        self.tfidf = joblib.load(MODELS_DIR / "tfidf.joblib")
        self.nb = joblib.load(MODELS_DIR / "naive_bayes.joblib")
        self.knn = joblib.load(MODELS_DIR / "knn.joblib")
        self.svd = joblib.load(MODELS_DIR / "svd.joblib")
        self.kmeans = joblib.load(MODELS_DIR / "kmeans.joblib")
        self.X = sparse.load_npz(MODELS_DIR / "X_all.npz")
        self.T = sparse.load_npz(MODELS_DIR / "thread_matrix.npz")
        self.clusters = pd.read_parquet(MODELS_DIR / "clusters.parquet")
        self.meta = json.loads((MODELS_DIR / "meta.json").read_text())
        self.feature_names = self.tfidf.get_feature_names_out()
        self.row_of_msg = {m: i for i, m in enumerate(self.df["msg_id"])}
        self.row_of_thread = {t: i for i, t in enumerate(self.threads["thread_id"])}
        self.df["cluster"] = self.clusters["cluster"].to_numpy()
        self._w2v = None

    @property
    def w2v(self):
        if self._w2v is None:
            from gensim.models import Word2Vec
            self._w2v = Word2Vec.load(str(MODELS_DIR / "word2vec.model"))
        return self._w2v
