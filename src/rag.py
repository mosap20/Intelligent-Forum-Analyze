"""RAG : index sémantique (embeddings nomic-embed-text servis par Ollama)
et génération de réponses fondées sur les messages retrouvés.

Note d'implémentation : ChromaDB 1.5 (backend Rust) s'est arrêté brutalement
(segmentation fault) pendant l'indexation du corpus complet sous Windows.
Pour ~18 500 vecteurs de dimension 768, un index « plat » NumPy (recherche
cosinus exacte, ~5 ms par requête) est équivalent et plus fiable : c'est ce
qui est utilisé ici. Les vecteurs sont stockés dans models/embeddings.npy.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import llm
from .config import MODELS_DIR

EMB_PATH = MODELS_DIR / "embeddings.npy"
EMB_IDS_PATH = MODELS_DIR / "embeddings_ids.json"
MAX_DOC_CHARS = 1200

_cache: dict = {}


def doc_text(subject: str, text: str) -> str:
    return f"Subject: {subject}\n{text[:MAX_DOC_CHARS]}"


def build_index(df: pd.DataFrame, batch: int = 64, verbose: bool = True) -> None:
    docs = [doc_text(s, t) for s, t in zip(df["subject_norm"], df["text"])]
    vecs = []
    t0 = time.time()
    for s in range(0, len(docs), batch):
        vecs.extend(llm.embed(["search_document: " + d for d in docs[s:s + batch]]))
        if verbose and (s // batch) % 25 == 0:
            print(f"  indexés : {min(s + batch, len(docs))}/{len(docs)} ({time.time()-t0:.0f}s)")
    E = np.asarray(vecs, dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    np.save(EMB_PATH, E)
    EMB_IDS_PATH.write_text(json.dumps(df["msg_id"].tolist()))
    _cache.clear()


def _load():
    if "E" not in _cache:
        if not EMB_PATH.exists():
            raise FileNotFoundError("Index sémantique absent : lancer `python -m scripts.build_index`")
        from .data_loader import load_corpus
        ids = json.loads(EMB_IDS_PATH.read_text())
        meta = load_corpus().set_index("msg_id").loc[ids, ["thread_id", "newsgroup",
                                                             "subject_norm", "text"]]
        _cache.update(E=np.load(EMB_PATH), ids=np.array(ids), meta=meta.reset_index())
    return _cache["E"], _cache["ids"], _cache["meta"]


def index_size() -> int:
    try:
        return len(_load()[1])
    except FileNotFoundError:
        return 0


def embed_query(query: str) -> np.ndarray:
    q = np.asarray(llm.embed(["search_query: " + query])[0], dtype=np.float32)
    return q / (np.linalg.norm(q) + 1e-12)


def semantic_search(query: str, k: int = 5, newsgroup: str | None = None) -> list[dict]:
    E, ids, meta = _load()
    scores = E @ embed_query(query)
    if newsgroup:
        scores = np.where(meta["newsgroup"].to_numpy() == newsgroup, scores, -1)
    top = np.argsort(scores)[::-1][:k]
    out = []
    for i in top:
        r = meta.iloc[i]
        out.append({"msg_id": r.msg_id, "thread_id": r.thread_id, "newsgroup": r.newsgroup,
                    "subject": r.subject_norm, "score": round(float(scores[i]), 4),
                    "snippet": r.text[:400]})
    return out


RAG_PROMPT = (
    "Answer the question using ONLY the forum messages below. Cite the messages you use "
    "with their id in brackets, e.g. [M01234]. If the messages do not contain the "
    "answer, say so.\n\n{context}\n\nQuestion: {question}\nAnswer:"
)


def rag_answer(question: str, k: int = 5, temperature: float = 0.2) -> dict:
    hits = semantic_search(question, k=k)
    context = "\n\n".join(f"[{h['msg_id']}] ({h['newsgroup']}, subject: {h['subject']}) "
                          f"{h['snippet']}" for h in hits)
    answer, dt = llm.ask(RAG_PROMPT.format(context=context, question=question),
                         system=llm.SYSTEM_ASSISTANT, temperature=temperature)
    return {"answer": answer, "sources": hits, "latency_s": round(dt, 2)}
