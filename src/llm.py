"""Accès au LLM local (Ollama) : génération, prompts du projet, embeddings."""
from __future__ import annotations

import difflib
import re
import time

import ollama

from .config import EMBED_MODEL, NEWSGROUPS, OLLAMA_MODEL, OLLAMA_URL, TOPIC_DESCRIPTIONS

_client = ollama.Client(host=OLLAMA_URL)


def is_available() -> bool:
    try:
        names = [m.model for m in _client.list().models]
        return any(n.startswith(OLLAMA_MODEL.split(":")[0]) for n in names)
    except Exception:
        return False


def chat(messages: list[dict], temperature: float = 0.0, num_predict: int = 512,
         model: str = OLLAMA_MODEL, seed: int | None = None) -> tuple[str, float]:
    """Retourne (texte, durée en secondes)."""
    opts = {"temperature": temperature, "num_predict": num_predict, "num_ctx": 4096}
    if seed is not None:
        opts["seed"] = seed
    t0 = time.time()
    r = _client.chat(model=model, messages=messages, options=opts)
    return r.message.content.strip(), time.time() - t0


def ask(prompt: str, system: str | None = None, **kw) -> tuple[str, float]:
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": prompt}]
    return chat(msgs, **kw)


def embed(texts: list[str], model: str = EMBED_MODEL) -> list[list[float]]:
    return _client.embed(model=model, input=texts).embeddings


# ---------------------------------------------------------------------------
# Prompts du projet (versionnés ici pour être cités dans l'article)
# ---------------------------------------------------------------------------
SYSTEM_ASSISTANT = (
    "You are ForumBot, an assistant specialised in exploring an archive of online "
    "discussion forums (Usenet newsgroups, 1990s). You help users find discussions, "
    "understand topics and summarise threads. Answer concisely and factually. "
    "If a request is unrelated to exploring forum discussions, politely decline."
)

_LABEL_LIST = "\n".join(f"- {g}" for g in NEWSGROUPS)
_LABEL_DESC = "\n".join(f"- {g}: {TOPIC_DESCRIPTIONS[g]}" for g in NEWSGROUPS)

PROMPT_CLASSIF_ZERO = (
    "Classify the following forum message into exactly one of these newsgroups:\n"
    "{labels}\n\nMessage:\n\"\"\"{text}\"\"\"\n\n"
    "Answer with the newsgroup name only."
)
PROMPT_CLASSIF_DESC = (
    "You are an expert in Usenet newsgroups. Read the message and choose the single "
    "most appropriate newsgroup. Newsgroups and their topics:\n{labels_desc}\n\n"
    "Message:\n\"\"\"{text}\"\"\"\n\n"
    "Think about the main subject of the message, then answer with the newsgroup "
    "name only, exactly as written in the list."
)
PROMPT_CLASSIF_FEWSHOT_HEADER = (
    "Classify forum messages into one newsgroup among:\n{labels}\n\n"
    "Examples:\n{examples}\n"
)
PROMPT_CLASSIF_HYBRID = (
    "A statistical classifier proposes these candidate newsgroups for the message "
    "below (most likely first):\n{candidates}\n\nTopic descriptions:\n{cand_desc}\n\n"
    "Message:\n\"\"\"{text}\"\"\"\n\nChoose the correct newsgroup among the candidates. "
    "Answer with the newsgroup name only."
)

PROMPT_SUMMARY = (
    "Here are messages from one forum discussion (subject: \"{subject}\").\n\n{messages}\n\n"
    "Write a concise summary (3 to 5 sentences) of this discussion: the question or "
    "issue raised, the main positions or answers, and any conclusion. Do not invent "
    "facts that are not in the messages."
)


def parse_label(answer: str, candidates: list[str] = NEWSGROUPS) -> str | None:
    """Associe la réponse libre du LLM à un label valide (sinon None)."""
    a = answer.strip().lower()
    for c in sorted(candidates, key=len, reverse=True):
        if c in a:
            return c
    token = re.sub(r"[^a-z.\-]", " ", a).split()
    token = token[0] if token else a
    match = difflib.get_close_matches(token, candidates, n=1, cutoff=0.75)
    if match:
        return match[0]
    # mot isolé (ex. « space », « hockey ») -> newsgroup qui contient ce segment
    parts = [c for c in candidates if token in c.split(".")]
    return parts[0] if len(parts) == 1 else None


def truncate(text: str, max_chars: int = 1500) -> str:
    return text if len(text) <= max_chars else text[:max_chars] + " [...]"


def classify_prompt(text: str, variant: str = "desc", examples: str = "") -> str:
    text = truncate(text)
    if variant == "zero":
        return PROMPT_CLASSIF_ZERO.format(labels=_LABEL_LIST, text=text)
    if variant == "desc":
        return PROMPT_CLASSIF_DESC.format(labels_desc=_LABEL_DESC, text=text)
    if variant == "fewshot":
        return (PROMPT_CLASSIF_FEWSHOT_HEADER.format(labels=_LABEL_LIST, examples=examples)
                + f"\nMessage:\n\"\"\"{text}\"\"\"\nNewsgroup:")
    raise ValueError(variant)


def hybrid_prompt(text: str, candidates: list[str]) -> str:
    return PROMPT_CLASSIF_HYBRID.format(
        candidates="\n".join(f"{i+1}. {c}" for i, c in enumerate(candidates)),
        cand_desc="\n".join(f"- {c}: {TOPIC_DESCRIPTIONS[c]}" for c in candidates),
        text=truncate(text))


def summary_prompt(subject: str, messages: list[str], max_chars: int = 3500) -> str:
    parts, total = [], 0
    for i, m in enumerate(messages, 1):
        m = truncate(m, 900)
        if total + len(m) > max_chars:
            break
        parts.append(f"[Message {i}]\n{m}")
        total += len(m)
    return PROMPT_SUMMARY.format(subject=subject, messages="\n\n".join(parts))
