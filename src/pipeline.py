"""Corpus prétraité mis en cache (évite de relancer la lemmatisation à chaque fois)."""
from __future__ import annotations

import pandas as pd

from .config import DATA_DIR
from .data_loader import load_corpus
from .preprocessing import preprocess_to_string

PREPROCESSED_PATH = DATA_DIR / "corpus_preprocessed.parquet"


def load_preprocessed(force: bool = False) -> pd.DataFrame:
    """Corpus + colonne `tokens` (lemmes séparés par des espaces)."""
    if PREPROCESSED_PATH.exists() and not force:
        return pd.read_parquet(PREPROCESSED_PATH)
    df = load_corpus()
    # le sujet du fil fait partie de la discussion : on l'ajoute au texte
    full = (df["subject_norm"].fillna("") + ". " + df["text"]).tolist()
    df["tokens"] = [preprocess_to_string(t) for t in full]
    df["n_tokens"] = df["tokens"].str.split().str.len()
    df.to_parquet(PREPROCESSED_PATH, index=False)
    return df


def split_train_test(df: pd.DataFrame):
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    return train, test
