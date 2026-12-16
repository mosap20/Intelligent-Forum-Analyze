"""Représentations vectorielles (BoW, TF-IDF, Word2Vec) et extraction de mots-clés."""
from __future__ import annotations

import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

TOKEN_PATTERN = r"(?u)\S+"  # le texte est déjà tokenisé/lemmatisé (séparé par des espaces)


def make_bow(min_df: int = 3, max_df: float = 0.5, max_features: int | None = 40_000):
    return CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=min_df, max_df=max_df,
                           max_features=max_features)


def make_tfidf(min_df: int = 3, max_df: float = 0.5, max_features: int | None = 40_000,
               ngram_range=(1, 1)):
    return TfidfVectorizer(token_pattern=TOKEN_PATTERN, min_df=min_df, max_df=max_df,
                           max_features=max_features, sublinear_tf=True,
                           ngram_range=ngram_range)


def train_word2vec(token_lists, vector_size: int = 200, window: int = 5, min_count: int = 3,
                   sg: int = 1, epochs: int = 15, seed: int = 42) -> Word2Vec:
    return Word2Vec(sentences=token_lists, vector_size=vector_size, window=window,
                    min_count=min_count, sg=sg, epochs=epochs, workers=4, seed=seed)


def doc_vectors_w2v(token_lists, w2v: Word2Vec, idf: dict | None = None) -> np.ndarray:
    """Vecteur document = moyenne (éventuellement pondérée par l'IDF) des vecteurs de mots."""
    kv = w2v.wv
    out = np.zeros((len(token_lists), kv.vector_size), dtype=np.float32)
    for i, toks in enumerate(token_lists):
        vecs, weights = [], []
        for t in toks:
            if t in kv.key_to_index:
                vecs.append(kv[t])
                weights.append(idf.get(t, 1.0) if idf else 1.0)
        if vecs:
            out[i] = np.average(np.vstack(vecs), axis=0, weights=weights)
    return normalize(out)


def top_terms_for_doc(row, feature_names: np.ndarray, n: int = 8) -> list[str]:
    """Mots-clés d'un document = termes de plus fort poids TF-IDF."""
    row = row.tocoo() if hasattr(row, "tocoo") else row
    if row.nnz == 0:
        return []
    order = np.argsort(row.data)[::-1][:n]
    return [feature_names[row.col[i]] for i in order]


def top_terms_per_class(X, labels, feature_names, class_names, n: int = 15) -> dict:
    """Mots-clés d'une thématique = termes de plus fort TF-IDF moyen dans la classe."""
    labels = np.asarray(labels)
    out = {}
    for c, name in enumerate(class_names):
        mask = labels == c
        if mask.sum() == 0:
            continue
        mean = np.asarray(X[mask].mean(axis=0)).ravel()
        out[name] = [feature_names[i] for i in mean.argsort()[::-1][:n]]
    return out
