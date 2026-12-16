"""Prétraitement linguistique (chapitre 01 — NLP).

Chaîne : minuscules -> suppression des marqueurs d'anonymisation, chiffres et
ponctuation -> tokenisation -> mots vides -> lemmatisation (WordNet, nom puis verbe).
"""
from __future__ import annotations

import re
from functools import lru_cache

import nltk


def _ensure_nltk() -> None:
    for pkg, path in (("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet"),
                      ("omw-1.4", "corpora/omw-1.4")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


_ensure_nltk()
from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402

# Mots vides anglais + mots « de forum » sans valeur thématique
FORUM_STOPWORDS = {
    "would", "could", "should", "also", "one", "get", "got", "like", "know", "think",
    "say", "said", "go", "going", "make", "well", "even", "much", "may", "might",
    "really", "thing", "things", "way", "see", "want", "need", "us", "im", "dont",
    "doesnt", "didnt", "cant", "ive", "youre", "thats", "isnt", "wont", "anyone",
    "someone", "something", "anything", "please", "thanks", "thank", "hi", "hello",
    "use", "used", "using", "just", "will", "many", "two", "first", "new", "good",
    "back", "still", "take", "come", "look", "let", "must", "though", "yes", "ok",
    "email", "url", "phone", "article", "write", "wrote", "writes", "post", "posted",
}
STOPWORDS = set(stopwords.words("english")) | FORUM_STOPWORDS

TOKEN_RE = re.compile(r"[a-z]+")
MARKER_RE = re.compile(r"\[(email|url|phone)\]")
_lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Nettoyage de surface : minuscules, marqueurs, chiffres, ponctuation."""
    text = text.lower()
    text = MARKER_RE.sub(" ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


@lru_cache(maxsize=200_000)
def lemmatize(token: str) -> str:
    lemma = _lemmatizer.lemmatize(token, "n")
    return _lemmatizer.lemmatize(lemma, "v")


def preprocess(text: str, lemma: bool = True) -> list[str]:
    tokens = tokenize(clean_text(text))
    out = []
    for t in tokens:
        if len(t) < 3 or len(t) > 25 or t in STOPWORDS:
            continue
        if lemma:
            t = lemmatize(t)
            if t in STOPWORDS or len(t) < 3:
                continue
        out.append(t)
    return out


def preprocess_to_string(text: str, lemma: bool = True) -> str:
    return " ".join(preprocess(text, lemma=lemma))
