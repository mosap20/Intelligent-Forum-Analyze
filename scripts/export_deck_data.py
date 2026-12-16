"""Exporte les résultats nécessaires à la présentation dans presentation/deck_data.json."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
OUT = ROOT / "presentation"
OUT.mkdir(exist_ok=True)


def rec(name, **kw):
    p = T / name
    return pd.read_csv(p, **kw) if p.exists() else None


d = {"corpus": json.loads((T / "corpus_stats.json").read_text())}
per = rec("corpus_per_class.csv")
d["per_class"] = per[["newsgroup", "total"]].to_dict("records")
d["representations"] = rec("representation_similarity.csv").to_dict("records")
d["supervised"] = rec("model_comparison.csv")[["modèle", "accuracy", "F1 (macro)", "prédiction (s)"]].to_dict("records")
d["leakage"] = rec("leakage_experiment.csv").to_dict("records")
d["ablation"] = rec("subject_ablation.csv").to_dict("records")
d["confusions"] = rec("top_confusions.csv").head(4).to_dict("records")
d["ksel"] = rec("kmeans_k_selection.csv")[["k", "ARI", "NMI"]].to_dict("records")
d["cah"] = rec("cah_vs_kmeans.csv").to_dict("records")
d["clust_rep"] = rec("clustering_representation.csv").rename(columns={"Unnamed: 0": "rep"}).to_dict("records")
for name, key in [("classic_vs_llm_vs_hybrid.csv", "llm"), ("temperature_study.csv", "temperature"),
                  ("retrieval_comparison.csv", "retrieval"), ("agent_eval_summary.csv", "agent"),
                  ("agent_eval_runs.csv", "agent_runs"), ("rag_vs_no_rag.csv", "rag")]:
    df = rec(name)
    if df is not None:
        d[key] = df.rename(columns={"Unnamed: 0": "index"}).to_dict("records")
if (T / "web_kpis.json").exists():
    d["kpis"] = json.loads((T / "web_kpis.json").read_text())
    d["top_topics"] = rec("web_top_topics.csv").head(8).to_dict("records")
d = json.loads(json.dumps(d, default=str).replace("NaN", "null"))
(OUT / "deck_data.json").write_text(json.dumps(d, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("ok", list(d))
