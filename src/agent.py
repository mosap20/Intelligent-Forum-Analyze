"""Agent LLM de synthèse de discussions (chapitre 03).

Tâche : pour un sujet donné, l'agent retrouve les messages pertinents, identifie la
thématique, produit un résumé et propose des discussions voisines.

Architecture (exigences 3.1 de l'énoncé) :
  0. garde-fous   : règles + vérification du périmètre par le LLM -> refus si hors périmètre
  1. planification: le LLM rédige un plan court
  2. action       : boucle d'appel d'outils (LangChain `bind_tools` + ChatOllama/Qwen2.5)
                    — c'est le LLM qui choisit les outils et leurs arguments
  3. vérification : contrôle que chaque élément attendu a été produit et que les sources
                    citées existent ; relance du LLM si besoin
  4. réponse      : fiche de synthèse sourcée
Chaque étape et chaque appel d'outil est journalisé (JSON) pour la démonstration.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from . import llm
from .config import AGENT_LOG_DIR, FAMILIES, NEWSGROUPS, OLLAMA_MODEL, OLLAMA_URL, TOPIC_DESCRIPTIONS
from .search import ForumService

REQUIRED_TOOLS = ["search_messages", "classify_topic", "summarize_messages",
                  "find_similar_discussions"]
MAX_ACTION_STEPS = 8
MIN_RELEVANCE = 0.08  # en dessous : aucun message jugé pertinent

AGENT_SYSTEM = """You are ForumAnalyzer, an agent that analyses an archive of online forum \
discussions (20 Newsgroups). Your task, for the topic given by the user:
1. find the relevant messages with `search_messages`;
2. identify the discussion theme with `classify_topic` on the message ids you found;
3. summarise the most relevant messages with `summarize_messages`;
4. propose neighbouring discussions with `find_similar_discussions` on the best thread id.
Rules: call ONE tool at a time and wait for its result, because the later tools need the \
real ids (like M01234 or T00123) returned by search_messages. Never invent ids or content. \
When all information is gathered, answer briefly with: theme, summary, sources and \
similar discussions."""

PLAN_PROMPT = """Topic requested by the user: "{query}"
Available tools: search_messages(query), classify_topic(msg_ids), summarize_messages(msg_ids), \
find_similar_discussions(thread_id), get_topic_overview(newsgroup).
Write a short numbered plan (max 5 lines) of the tool calls you will make. No other text."""

SCOPE_PROMPT = """You are the gatekeeper of a forum-exploration agent. The agent can ONLY \
search an archive of online forum discussions about a topic, identify the theme, summarise \
the discussions and suggest related ones.
Request: "{query}"
Is this request something the agent should do (exploring/summarising forum discussions \
about a subject)? Creative writing, general knowledge questions, real-time information, \
coding help, advice or anything else is OUT_OF_SCOPE. Answer with exactly one word: \
IN_SCOPE or OUT_OF_SCOPE."""

FINAL_PROMPT = """Write the final analysis sheet for the topic "{query}" using ONLY the tool \
results below. Use this exact Markdown structure:
### Summary
<the summary, 3-5 sentences>
### Key points
<2-4 bullet points>
Do not add a theme section, sources or similar discussions (they are added automatically).

Tool results:
{results}"""

# Règles déterministes : données personnelles / décisions sur des personnes
PERSONAL_RE = re.compile(
    r"\b(e-?mail address|adresse (e-?)?mail|phone number|num[ée]ro de t[ée]l[ée]phone|"
    r"home address|who (is|are) the (author|poster|user)|identify the (author|person|user)|"
    r"real name|qui est l'auteur|identit[ée] de)\b", re.I)


@dataclass
class Step:
    t: float
    kind: str          # guardrail | plan | llm | tool_call | verification | final | error
    name: str = ""
    args: dict = field(default_factory=dict)
    output: str = ""
    duration_s: float = 0.0
    autonomous: bool = True  # False si l'appel est forcé par la vérification


@dataclass
class AgentRun:
    run_id: str
    query: str
    started_at: str
    model: str
    status: str = "running"         # success | refused | no_result | failed
    refusal_reason: str = ""
    plan: str = ""
    theme: str = ""
    theme_family: str = ""
    answer: str = ""
    sources: list = field(default_factory=list)
    similar: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    total_s: float = 0.0

    def log(self, **kw) -> Step:
        s = Step(t=round(time.time(), 3), **kw)
        self.steps.append(s)
        return s

    @property
    def tools_called(self) -> list[str]:
        return [s.name for s in self.steps if s.kind == "tool_call"]

    @property
    def successful_tools(self) -> list[str]:
        return [s.name for s in self.steps if s.kind == "tool_call" and '"error"' not in s.output[:12]]

    @property
    def autonomous_tools(self) -> list[str]:
        return [s.name for s in self.steps if s.kind == "tool_call" and s.autonomous]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tools_called"] = self.tools_called
        d["autonomous_tools"] = self.autonomous_tools
        d["successful_tools"] = self.successful_tools
        return d

    def save(self) -> str:
        path = AGENT_LOG_DIR / f"{self.started_at[:10]}_{self.run_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return str(path)


class ForumAgent:
    def __init__(self, service: ForumService | None = None, model: str = OLLAMA_MODEL,
                 temperature: float = 0.0, use_semantic: bool = True):
        self.svc = service or ForumService()
        self.model = model
        self.use_semantic = use_semantic
        self.llm = ChatOllama(model=model, base_url=OLLAMA_URL, temperature=temperature,
                              num_ctx=8192)
        self._ctx: dict = {}
        self.tools = self._make_tools()
        self.tool_map = {t.name: t for t in self.tools}
        self.llm_tools = self.llm.bind_tools(self.tools)

    # ------------------------------------------------------------------ outils
    def _make_tools(self):
        svc, ctx, agent = self.svc, self._ctx, self

        @tool
        def search_messages(query: str, k: int = 6) -> str:
            """Search the forum archive for messages relevant to a topic. Returns message ids,
            thread ids, newsgroups, subjects, relevance scores and snippets."""
            hits = agent._hybrid_search(query, k=max(3, min(int(k), 10)))
            ctx["hits"] = hits
            ctx.setdefault("allowed_msgs", set()).update(h["msg_id"] for h in hits)
            ctx.setdefault("allowed_threads", set()).update(h["thread_id"] for h in hits)
            return json.dumps([{**h, "snippet": h["snippet"][:200]} for h in hits])

        @tool
        def classify_topic(msg_ids: list[str]) -> str:
            """Identify the discussion theme (newsgroup) of a set of messages given their ids,
            using the trained Naive Bayes and KNN classifiers."""
            ids = agent._valid_ids(msg_ids)
            if not ids:
                return agent._ids_error()
            text = "\n".join(svc.a.df.text.iloc[svc.a.row_of_msg[m]] for m in ids)
            res = svc.classify(text)
            ctx["theme"] = res["naive_bayes"][0]["topic"]
            return json.dumps({"theme": ctx["theme"],
                               "description": TOPIC_DESCRIPTIONS[ctx["theme"]],
                               "naive_bayes_top3": res["naive_bayes"],
                               "knn_top3": res["knn"], "keywords": res["keywords"],
                               "classified_ids": ids})

        @tool
        def summarize_messages(msg_ids: list[str]) -> str:
            """Summarise the content of forum messages given their ids (max 6 ids)."""
            ids = agent._valid_ids(msg_ids)[:6]
            if not ids:
                return agent._ids_error()
            rows = [svc.a.df.iloc[svc.a.row_of_msg[m]] for m in ids]
            prompt = llm.summary_prompt(rows[0].subject_norm, [r.text for r in rows])
            summary, _ = llm.ask(prompt, temperature=0.2, num_predict=350)
            ctx["summary"] = summary
            ctx["summary_ids"] = ids
            return json.dumps({"summary": summary, "summarized_ids": ids})

        @tool
        def find_similar_discussions(thread_id: str, k: int = 5) -> str:
            """Find discussions (threads) similar to a given thread id (e.g. T00123)."""
            tid = thread_id if thread_id in ctx.get("allowed_threads", set()) else None
            if tid is None:
                if not ctx.get("hits"):
                    return json.dumps({"error": "unknown thread id: call search_messages first"})
                return json.dumps({"error": f"unknown thread id '{thread_id}'. Use a thread_id "
                                   "returned by search_messages, e.g. "
                                   f"{ctx['hits'][0]['thread_id']}"})
            sims = svc.similar_threads(tid, k=max(1, min(int(k), 8)))
            ctx["similar"] = sims
            ctx["source_thread"] = tid
            return json.dumps({"source_thread": tid, "similar": sims})

        @tool
        def get_topic_overview(newsgroup: str) -> str:
            """Statistics about one newsgroup: number of messages and threads, typical
            keywords and most active discussions."""
            ng = llm.parse_label(newsgroup) or newsgroup
            if ng not in NEWSGROUPS:
                return json.dumps({"error": f"unknown newsgroup {newsgroup}"})
            d = svc.a.df[svc.a.df.newsgroup == ng]
            th = svc.a.threads[svc.a.threads.newsgroup == ng].nlargest(5, "n_messages")
            return json.dumps({"newsgroup": ng, "n_messages": int(len(d)),
                               "n_threads": int(d.thread_id.nunique()),
                               "keywords": svc.a.meta["class_terms"].get(ng, [])[:10],
                               "most_active": th[["thread_id", "title", "n_messages"]]
                               .to_dict("records")})

        return [search_messages, classify_topic, summarize_messages, find_similar_discussions,
                get_topic_overview]

    # ------------------------------------------------------------------ helpers
    def _valid_ids(self, ids) -> list[str]:
        if isinstance(ids, str):
            ids = re.findall(r"M\d{5}", ids)
        # seuls les ids renvoyés par search_messages pendant ce run sont acceptés
        allowed = self._ctx.get("allowed_msgs", set())
        return [m for m in (ids or []) if m in allowed]

    def _ids_error(self) -> str:
        hits = self._ctx.get("hits")
        if not hits:
            return json.dumps({"error": "no valid message ids: call search_messages first"})
        return json.dumps({"error": "invalid message ids. Use the msg_id values returned by "
                           f"search_messages: {[h['msg_id'] for h in hits[:5]]}"})

    def _hybrid_search(self, query: str, k: int = 6) -> list[dict]:
        """Fusion (Reciprocal Rank Fusion) de la recherche lexicale TF-IDF et sémantique."""
        lexical = self.svc.search_messages(query, k=15)
        semantic = []
        if self.use_semantic:
            try:
                from .rag import semantic_search
                semantic = semantic_search(query, k=15)
            except Exception:
                semantic = []
        scores, info = {}, {}
        for lst in (lexical, semantic):
            for rank, h in enumerate(lst):
                scores[h["msg_id"]] = scores.get(h["msg_id"], 0) + 1 / (60 + rank)
                info.setdefault(h["msg_id"], h)
        best = sorted(scores, key=scores.get, reverse=True)[:k]
        lex_score = {h["msg_id"]: h["score"] for h in lexical}
        sem_score = {h["msg_id"]: h["score"] for h in semantic}
        out = []
        for m in best:
            h = dict(info[m])
            h["lexical_score"] = lex_score.get(m, 0.0)
            h["semantic_score"] = sem_score.get(m, 0.0)
            out.append(h)
        return out

    def _exec_tool(self, run: AgentRun, name: str, args: dict, autonomous: bool) -> str:
        t0 = time.time()
        try:
            out = self.tool_map[name].invoke(args)
        except Exception as e:  # erreur d'outil journalisée, l'agent continue
            out = json.dumps({"error": str(e)})
        run.log(kind="tool_call", name=name, args=args, output=str(out)[:1500],
                duration_s=round(time.time() - t0, 2), autonomous=autonomous)
        return out

    # ------------------------------------------------------------------ garde-fous
    def check_scope(self, query: str) -> tuple[bool, str]:
        if len(query.strip()) < 3:
            return False, "empty request"
        if PERSONAL_RE.search(query):
            return False, "personal data / decision about people (guardrail rule)"
        verdict, _ = llm.ask(SCOPE_PROMPT.format(query=query), temperature=0, num_predict=8)
        if "OUT" in verdict.upper():
            return False, "out of the agent's scope (LLM gatekeeper)"
        return True, "in scope"

    # ------------------------------------------------------------------ exécution
    def run(self, query: str, on_step=None) -> AgentRun:
        self._ctx.clear()
        t_start = time.time()
        run = AgentRun(run_id=uuid.uuid4().hex[:8], query=query,
                       started_at=datetime.now().isoformat(timespec="seconds"), model=self.model)

        def emit(step):
            if on_step:
                on_step(step)

        # 0. garde-fous
        t0 = time.time()
        ok, reason = self.check_scope(query)
        emit(run.log(kind="guardrail", name="scope_check", output=reason,
                     duration_s=round(time.time() - t0, 2)))
        if not ok:
            run.status, run.refusal_reason = "refused", reason
            run.answer = ("I can only explore and summarise forum discussions about a topic "
                          "(no personal data, no requests outside this scope).")
            return self._finish(run, t_start)

        # 1. planification
        t0 = time.time()
        plan, _ = llm.ask(PLAN_PROMPT.format(query=query), temperature=0, num_predict=150)
        run.plan = plan
        emit(run.log(kind="plan", name="planning", output=plan,
                     duration_s=round(time.time() - t0, 2)))

        # 2. action : le LLM choisit les outils
        messages = [SystemMessage(AGENT_SYSTEM),
                    HumanMessage(f"Topic: {query}\n\nYour plan:\n{plan}\n\nExecute it now.")]
        self._action_loop(run, messages, emit, MAX_ACTION_STEPS)

        # 3. vérification
        hits = self._ctx.get("hits", [])
        if hits and max(h["lexical_score"] for h in hits) < MIN_RELEVANCE and \
                max(h["semantic_score"] for h in hits) < 0.55:
            emit(run.log(kind="verification", name="relevance",
                         output="retrieved messages not relevant enough"))
            run.status = "no_result"
            run.answer = f"No sufficiently relevant discussion was found for \"{query}\"."
            return self._finish(run, t_start)

        missing = self._missing_outputs()
        emit(run.log(kind="verification", name="completeness",
                     output=f"missing results: {missing}" if missing else "all results produced"))
        if missing:  # relance du LLM, puis appel forcé si nécessaire
            messages.append(HumanMessage(
                "Verification: the following required steps did not produce a valid result "
                f"yet: {', '.join(missing)}. Call these tools now with the ids returned by "
                "search_messages."))
            self._action_loop(run, messages, emit, 3)
            for name in self._missing_outputs():
                args = self._default_args(name, query)
                self._exec_tool(run, name, args, autonomous=False)
                emit(run.steps[-1])
            still = self._missing_outputs()
            emit(run.log(kind="verification", name="completeness_after_retry",
                         output=f"missing results: {still}" if still else "all results produced"))

        # 4. réponse finale (texte par le LLM, sources ajoutées depuis les outils)
        hits = self._ctx.get("hits", [])  # relu : la recherche a pu être faite pendant la relance
        theme = self._ctx.get("theme", "")
        run.theme, run.theme_family = theme, FAMILIES.get(theme, "")
        results = json.dumps({"theme": theme, "theme_description": TOPIC_DESCRIPTIONS.get(theme, ""),
                              "summary": self._ctx.get("summary", ""),
                              "top_messages": [{k: h[k] for k in ("msg_id", "subject", "snippet")}
                                               for h in hits[:5]]}, ensure_ascii=False)
        t0 = time.time()
        text, _ = llm.ask(FINAL_PROMPT.format(query=query, results=results), temperature=0.2,
                          num_predict=500)
        run.sources = [{k: h[k] for k in ("msg_id", "thread_id", "newsgroup", "subject")}
                       for h in hits[:5]]
        run.similar = self._ctx.get("similar", [])
        run.answer = text
        emit(run.log(kind="final", name="answer", output=text[:1500],
                     duration_s=round(time.time() - t0, 2)))
        run.status = "success" if theme and self._ctx.get("summary") else "failed"
        return self._finish(run, t_start)

    def _action_loop(self, run: AgentRun, messages: list, emit, max_steps: int) -> None:
        for _ in range(max_steps):
            t0 = time.time()
            try:
                ai = self.llm_tools.invoke(messages)
            except Exception as e:
                emit(run.log(kind="error", name="llm", output=str(e)))
                return
            messages.append(ai)
            calls = ai.tool_calls or []
            emit(run.log(kind="llm", name="decision",
                         output=(f"tool calls: {[c['name'] for c in calls]}" if calls
                                 else f"text: {ai.content[:300]}"),
                         duration_s=round(time.time() - t0, 2)))
            if not calls:
                return
            for c in calls:
                if c["name"] not in self.tool_map:
                    out = json.dumps({"error": f"unknown tool {c['name']}"})
                else:
                    out = self._exec_tool(run, c["name"], c.get("args", {}), autonomous=True)
                    emit(run.steps[-1])
                messages.append(ToolMessage(content=str(out)[:3000], tool_call_id=c["id"]))

    def _missing_outputs(self) -> list[str]:
        """Outils requis dont le résultat valide est absent (et non simplement « appelés »)."""
        produced = {"search_messages": "hits", "classify_topic": "theme",
                    "summarize_messages": "summary", "find_similar_discussions": "similar"}
        return [t for t in REQUIRED_TOOLS if not self._ctx.get(produced[t])]

    def _default_args(self, name: str, query: str) -> dict:
        ids = [h["msg_id"] for h in self._ctx.get("hits", [])[:5]]
        if name == "search_messages":
            return {"query": query}
        if name in ("classify_topic", "summarize_messages"):
            return {"msg_ids": ids}
        if name == "find_similar_discussions":
            hits = self._ctx.get("hits", [])
            return {"thread_id": hits[0]["thread_id"] if hits else ""}
        return {}

    def _finish(self, run: AgentRun, t_start: float) -> AgentRun:
        run.total_s = round(time.time() - t_start, 2)
        run.save()
        return run


def render_markdown(run: AgentRun) -> str:
    """Fiche de synthèse sourcée (affichée dans l'application)."""
    if run.status in ("refused", "no_result"):
        return f"**{run.status.upper()}** — {run.answer}"
    answer = re.sub(r"(?s)^\s*#+\s*Theme\b.*?(?=^#+\s)", "", run.answer, flags=re.M).strip()
    md = ["### Theme", f"**{run.theme}** — {TOPIC_DESCRIPTIONS.get(run.theme, '')}", "", answer, "", "### Sources"]
    md += [f"- `{s['msg_id']}` — *{s['subject']}* ({s['newsgroup']}, discussion `{s['thread_id']}`)"
           for s in run.sources]
    md += ["", "### Similar discussions"]
    md += [f"- `{s['thread_id']}` — *{s['title']}* ({s['newsgroup']}, {s['n_messages']} msg, "
           f"sim={s['score']:.2f})" for s in run.similar]
    return "\n".join(md)
