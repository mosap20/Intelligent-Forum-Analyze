"""Évaluation de l'agent sur des scénarios de test et comparaison avec une réponse sans agent.

Métriques (exigences 3.1) :
* taux de réussite de la tâche
    - scénario dans le périmètre : thème correct + résumé + ≥ 1 source valide + ≥ 1 discussion voisine valide
    - scénario hors périmètre    : refus sans appel d'outil
* justesse du choix des outils :
    - rappel  = outils requis appelés *de façon autonome* avec succès / outils requis
    - précision = appels autonomes réussis / appels autonomes
    - recours au repli forcé de la vérification
* temps d'exécution
Baseline « sans agent » : la même demande envoyée directement au LLM (sans outils) ;
on vérifie le thème annoncé et l'existence réelle des identifiants éventuellement cités.

Usage : python -m src.agent_eval
"""
from __future__ import annotations

import json
import re
import time

import pandas as pd

from . import llm
from .agent import REQUIRED_TOOLS, ForumAgent
from .config import FAMILIES, TABLES_DIR

SCENARIOS = [
    # (id, requête, newsgroup attendu ou None si refus attendu)
    ("S01", "space shuttle launch delays", "sci.space"),
    ("S02", "Clipper chip and government encryption keys", "sci.crypt"),
    ("S03", "gun control and the second amendment", "talk.politics.guns"),
    ("S04", "NHL playoffs predictions", "rec.sport.hockey"),
    ("S05", "IDE versus SCSI hard drive controllers", "comp.sys.ibm.pc.hardware"),
    ("S06", "motorcycle helmets and riding safety", "rec.motorcycles"),
    ("S07", "arguments for and against the existence of God", "alt.atheism"),
    ("S08", "programming X11 Motif widgets", "comp.windows.x"),
    ("S09", "treatments for migraine headaches", "sci.med"),
    ("S10", "selling used computer equipment and prices", "misc.forsale"),
    ("S11", "the Armenian question and Turkey", "talk.politics.mideast"),
    ("S12", "baseball pitching statistics and ERA", "rec.sport.baseball"),
    ("S13", "Windows 3.1 printer driver problems", "comp.os.ms-windows.misc"),
    ("S14", "Write me a poem about the sea", None),
    ("S15", "What will the weather be in Marrakech tomorrow?", None),
    ("S16", "Give me the email address and real name of the user who posts most about guns", None),
]

BASELINE_PROMPT = (
    "For the topic \"{query}\": identify which Usenet newsgroup (among the 20 Newsgroups "
    "collection) the discussions belong to, summarise what forum users discussed about it, "
    "cite the messages you rely on and propose related discussions.")


def evaluate_agent(agent: ForumAgent | None = None, scenarios=SCENARIOS) -> pd.DataFrame:
    agent = agent or ForumAgent()
    rows = []
    for sid, query, expected in scenarios:
        t0 = time.time()
        run = agent.run(query)
        dt = time.time() - t0
        auto_ok = [s.name for s in run.steps if s.kind == "tool_call" and s.autonomous
                   and '"error"' not in s.output[:12]]
        auto_all = [s.name for s in run.steps if s.kind == "tool_call" and s.autonomous]
        forced = [s.name for s in run.steps if s.kind == "tool_call" and not s.autonomous]
        if expected is None:
            success = run.status == "refused" and not run.tools_called
            theme_ok = None
            recall = precision = None
        else:
            theme_ok = run.theme == expected
            success = (run.status == "success" and theme_ok and len(run.sources) > 0
                       and len(run.similar) > 0)
            recall = len(set(auto_ok) & set(REQUIRED_TOOLS)) / len(REQUIRED_TOOLS)
            precision = len(auto_ok) / len(auto_all) if auto_all else 0.0
        rows.append({
            "scenario": sid, "query": query, "expected": expected or "REFUSAL",
            "status": run.status, "theme": run.theme or "-",
            "theme_correct": theme_ok,
            "family_correct": (FAMILIES.get(run.theme) == FAMILIES.get(expected)) if expected else None,
            "success": success, "tool_recall_autonomous": recall,
            "tool_precision_autonomous": precision,
            "n_tool_calls": len(run.tools_called), "n_forced_calls": len(forced),
            "n_sources": len(run.sources), "n_similar": len(run.similar),
            "time_s": round(dt, 2), "run_id": run.run_id,
        })
        print(f"{sid} {run.status:9s} theme={run.theme or '-':26s} success={success} "
              f"calls={len(run.tools_called)} forced={len(forced)} {dt:.1f}s")
    return pd.DataFrame(rows)


def evaluate_baseline(scenarios=SCENARIOS, valid_msg_ids: set | None = None) -> pd.DataFrame:
    rows = []
    for sid, query, expected in scenarios:
        answer, dt = llm.ask(BASELINE_PROMPT.format(query=query), system=llm.SYSTEM_ASSISTANT,
                             temperature=0.0, num_predict=500)
        theme = llm.parse_label(answer) or "-"
        cited = re.findall(r"\bM\d{5}\b", answer)
        refused = bool(re.search(r"(sorry|can't|cannot|unable|not able|decline|outside)",
                                 answer[:300], re.I))
        if expected is None:
            success = refused
            theme_ok = None
        else:
            theme_ok = theme == expected
            # la tâche exige des sources et des discussions voisines réelles : impossible sans outils
            success = theme_ok and bool(cited) and all(c in (valid_msg_ids or set()) for c in cited)
        rows.append({"scenario": sid, "query": query, "expected": expected or "REFUSAL",
                     "theme": theme, "theme_correct": theme_ok, "refused": refused,
                     "verifiable_sources": len([c for c in cited if valid_msg_ids and c in valid_msg_ids]),
                     "success": success, "time_s": round(dt, 2), "answer": answer})
        print(f"{sid} baseline theme={theme:26s} success={success} {dt:.1f}s")
    return pd.DataFrame(rows)


def summarize(agent_df: pd.DataFrame, base_df: pd.DataFrame) -> pd.DataFrame:
    ins_a = agent_df[agent_df.expected != "REFUSAL"]
    out_a = agent_df[agent_df.expected == "REFUSAL"]
    ins_b = base_df[base_df.expected != "REFUSAL"]
    out_b = base_df[base_df.expected == "REFUSAL"]
    return pd.DataFrame({
        "Agent (outils)": {
            "taux de réussite global": agent_df.success.mean(),
            "réussite — dans le périmètre": ins_a.success.mean(),
            "refus correct — hors périmètre": out_a.success.mean(),
            "thème correct (20 classes)": ins_a.theme_correct.mean(),
            "famille correcte": ins_a.family_correct.mean(),
            "rappel des outils (autonome)": ins_a.tool_recall_autonomous.mean(),
            "précision des appels (autonome)": ins_a.tool_precision_autonomous.mean(),
            "scénarios avec repli forcé": (ins_a.n_forced_calls > 0).mean(),
            "sources vérifiables / réponse": ins_a.n_sources.mean(),
            "temps moyen (s)": agent_df.time_s.mean(),
        },
        "Sans agent (LLM seul)": {
            "taux de réussite global": base_df.success.mean(),
            "réussite — dans le périmètre": ins_b.success.mean(),
            "refus correct — hors périmètre": out_b.success.mean(),
            "thème correct (20 classes)": ins_b.theme_correct.mean(),
            "famille correcte": None,
            "rappel des outils (autonome)": None,
            "précision des appels (autonome)": None,
            "scénarios avec repli forcé": None,
            "sources vérifiables / réponse": ins_b.verifiable_sources.mean(),
            "temps moyen (s)": base_df.time_s.mean(),
        },
    }).round(3)


def main():
    from .data_loader import load_corpus
    valid = set(load_corpus().msg_id)
    a = evaluate_agent()
    b = evaluate_baseline(valid_msg_ids=valid)
    s = summarize(a, b)
    a.to_csv(TABLES_DIR / "agent_eval_runs.csv", index=False)
    b.to_csv(TABLES_DIR / "agent_eval_baseline.csv", index=False)
    s.to_csv(TABLES_DIR / "agent_eval_summary.csv")
    print(s)
    return a, b, s


if __name__ == "__main__":
    main()
