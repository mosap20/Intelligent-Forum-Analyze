"""Chargement du corpus 20 Newsgroups, nettoyage structurel, anonymisation
et reconstitution des discussions (fils) à partir du champ « Subject ».

Choix méthodologiques :
* on charge les messages bruts (avec en-têtes) pour récupérer le sujet,
  puis on retire nous-mêmes en-têtes, citations (« > ») et signatures afin
  d'éviter la fuite d'information vers le classifieur ;
* les adresses e-mail, URL et numéros de téléphone sont masqués
  (exigence « données anonymes » de l'énoncé) ; le champ From n'est pas conservé ;
* une discussion = (newsgroup, sujet normalisé sans « Re: »).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.datasets._twenty_newsgroups import (
    strip_newsgroup_footer,
    strip_newsgroup_header,
    strip_newsgroup_quoting,
)

from .config import CORPUS_PATH, FAMILIES, THREADS_PATH

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
URL_RE = re.compile(r"(https?://|ftp://|www\.)\S+", re.I)
PHONE_RE = re.compile(r"(\+?\d[\d\-\s().]{7,}\d)")
RE_PREFIX = re.compile(r"^\s*((re|fwd?|fw)\s*(\[\d+\])?\s*:\s*)+", re.I)
MIN_CHARS = 30  # messages vides ou quasi vides après nettoyage écartés


def anonymize(text: str) -> str:
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = URL_RE.sub("[URL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text


def extract_subject(raw: str) -> str:
    header, _, _ = raw.partition("\n\n")
    for line in header.splitlines():
        if line.lower().startswith("subject:"):
            return line.split(":", 1)[1].strip()
    return ""


def normalize_subject(subject: str) -> str:
    s = RE_PREFIX.sub("", subject)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s or "(no subject)"


def drop_binary_lines(text: str) -> str:
    """Supprime les lignes uuencodées / binaires (longues chaînes sans espace)."""
    keep = []
    for line in text.splitlines():
        stripped = line.strip()
        if len(stripped) > 40 and " " not in stripped:
            continue
        keep.append(line)
    return "\n".join(keep)


def clean_message(raw: str) -> str:
    body = strip_newsgroup_header(raw)
    body = strip_newsgroup_quoting(body)
    body = strip_newsgroup_footer(body)
    body = drop_binary_lines(body)
    body = anonymize(body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def build_corpus(save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Construit le corpus nettoyé et la table des discussions.

    Retourne (messages, threads, stats) où stats documente le filtrage.
    """
    rows = []
    for split in ("train", "test"):
        ds = fetch_20newsgroups(subset=split, remove=(), shuffle=False)
        for raw, target in zip(ds.data, ds.target):
            rows.append(
                {
                    "split": split,
                    "newsgroup": ds.target_names[target],
                    "label": int(target),
                    "raw_chars": len(raw),
                    "subject": anonymize(extract_subject(raw)),
                    "text": clean_message(raw),
                }
            )
    df = pd.DataFrame(rows)
    n_total = len(df)
    df["n_chars"] = df["text"].str.len()
    df = df[df["n_chars"] >= MIN_CHARS].reset_index(drop=True)
    stats = {"n_raw": n_total, "n_kept": len(df), "n_dropped": n_total - len(df)}

    df["family"] = df["newsgroup"].map(FAMILIES)
    df["subject_norm"] = df["subject"].map(normalize_subject)
    df["msg_id"] = [f"M{i:05d}" for i in range(len(df))]

    # --- reconstitution des discussions ---
    keys = df["newsgroup"] + "||" + df["subject_norm"]
    codes, uniques = pd.factorize(keys)
    df["thread_id"] = [f"T{c:05d}" for c in codes]

    threads = (
        df.groupby("thread_id")
        .agg(
            newsgroup=("newsgroup", "first"),
            family=("family", "first"),
            subject=("subject_norm", "first"),
            n_messages=("msg_id", "count"),
            msg_ids=("msg_id", list),
            total_chars=("n_chars", "sum"),
        )
        .reset_index()
    )
    threads["title"] = threads["subject"].str.slice(0, 120)
    stats["n_threads"] = len(threads)
    stats["n_threads_multi"] = int((threads["n_messages"] > 1).sum())

    if save:
        df.to_parquet(CORPUS_PATH, index=False)
        threads.to_parquet(THREADS_PATH, index=False)
    return df, threads, stats


def load_corpus() -> pd.DataFrame:
    if not CORPUS_PATH.exists():
        build_corpus()
    return pd.read_parquet(CORPUS_PATH)


def load_threads() -> pd.DataFrame:
    if not THREADS_PATH.exists():
        build_corpus()
    t = pd.read_parquet(THREADS_PATH)
    t["msg_ids"] = t["msg_ids"].map(list)
    return t


def stratified_sample(df: pd.DataFrame, n_per_class: int, seed: int = 42) -> pd.DataFrame:
    """Échantillon équilibré (utilisé pour la CAH et les expériences LLM)."""
    rng = np.random.RandomState(seed)
    parts = []
    for _, g in df.groupby("newsgroup"):
        idx = rng.choice(len(g), size=min(n_per_class, len(g)), replace=False)
        parts.append(g.iloc[idx])
    return pd.concat(parts).sample(frac=1, random_state=seed)
