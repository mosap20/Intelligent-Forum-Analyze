"""Génère les tableaux LaTeX de l'article (article/tables/*.tex) directement depuis
results/tables/ — aucun chiffre n'est recopié à la main.

Usage : python -m scripts.make_article_tables
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
OUT = ROOT / "article" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def esc(x):
    s = str(x)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b) if a != "\\" else s
    return s


def fmt(v, nd=3):
    if isinstance(v, float):
        return "--" if pd.isna(v) else f"{v:.{nd}f}"
    return esc(v)


def table(df, name, caption, label, colspec=None, nd=3, bold_max=None, size=r"\small"):
    cols = list(df.columns)
    colspec = colspec or ("l" + "r" * (len(cols) - 1))
    best = {}
    for c in (bold_max or []):
        best[c] = df[c].max()
    lines = [r"\begin{table}[htbp]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             " & ".join(rf"\textbf{{{esc(c)}}}" for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            s = fmt(r[c], nd)
            if c in best and r[c] == best[c]:
                s = rf"\textbf{{{s}}}"
            cells.append(s)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    print("écrit", name)


def main():
    # corpus
    st = json.loads((T / "corpus_stats.json").read_text())
    rows = [("Raw messages (train + test)", st["messages_bruts"]),
            ("Messages kept after cleaning", st["messages_retenus"]),
            ("Train / test (chronological split)", f'{st["train"]} / {st["test"]}'),
            ("Classes (newsgroups) / families", f'{st["classes"]} / {st["familles"]}'),
            ("Reconstructed discussions (threads)", st["discussions"]),
            ("Threads with $\\geq$ 2 messages", st["discussions_multi_messages"]),
            ("Mean / median length (characters)", f'{st["longueur_moyenne_caracteres"]:.0f} / {st["longueur_mediane_caracteres"]:.0f}'),
            ("Volume removed by cleaning", f'{st["reduction_taille_nettoyage_%"]:.0f}\\%'),
            ("Largest / smallest class ratio", st["ratio_classe_max_min"])]
    lines = [r"\begin{table}[htbp]", r"\centering\small", r"\caption{Descriptive statistics of the corpus.}",
             r"\label{tab:corpus}", r"\begin{tabular}{lr}", r"\toprule", r"\textbf{Statistic} & \textbf{Value} \\",
             r"\midrule"] + [f"{a} & {b} \\\\" for a, b in rows] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "corpus.tex").write_text("\n".join(lines), encoding="utf-8")

    rep = pd.read_csv(T / "representation_similarity.csv")
    rep.columns = ["Representation", "P@10 (topic)", "P@10 (family)", "Intra/inter sim."]
    rep["Representation"] = ["BoW (counts)", "TF-IDF", "Word2Vec (mean)", "Word2Vec (IDF-weighted mean)"]
    table(rep, "representations", "Comparison of vector representations for message similarity "
          "(1,000 test queries, 10 nearest training messages, cosine).", "tab:rep",
          bold_max=["P@10 (topic)", "P@10 (family)"], nd=3)

    mc = pd.read_csv(T / "model_comparison.csv")
    mc = mc[["modèle", "hyperparamètre", "accuracy", "précision (macro)", "rappel (macro)", "F1 (macro)", "prédiction (s)"]]
    mc.columns = ["Model", "Best hyper-parameter", "Accuracy", "Precision", "Recall", "F1", "Pred. time (s)"]
    mc["Model"] = mc["Model"].str.replace("NB multinomial", "Multinomial NB").str.replace("NB gaussien", "Gaussian NB")
    mc["Best hyper-parameter"] = mc["Best hyper-parameter"].str.replace("'", "").str.replace("{", "").str.replace("}", "")
    table(mc, "supervised", "Supervised classification on the test set (7,407 messages, 20 classes; macro-averaged "
          "precision, recall and F1; hyper-parameters tuned by 5-fold cross-validation on the training set).",
          "tab:supervised", colspec="llrrrrr", bold_max=["Accuracy", "Precision", "Recall", "F1"])

    ab = pd.read_csv(T / "subject_ablation.csv")
    ab.columns = ["Input text", "Acc. (all)", "F1 (all)", "Acc. (new threads)", "F1 (new threads)"]
    ab["Input text"] = ["body only", "subject + body (used)"]
    lk = pd.read_csv(T / "leakage_experiment.csv")
    lines = [r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{Control experiments with Multinomial NB + TF-IDF. Top: information leakage through headers, "
             r"quotes and signatures (standard scikit-learn text). Bottom: contribution of the thread subject, on the "
             r"whole test set and on test messages whose thread has no training message.}", r"\label{tab:ablation}",
             r"\begin{tabular}{lrr}", r"\toprule", r"\textbf{Text version (scikit-learn loader)} & \textbf{Accuracy} & \textbf{F1} \\", r"\midrule",
             f"raw (headers + quotes + signatures) & {lk.iloc[0,1]:.3f} & {lk.iloc[0,2]:.3f} \\\\",
             f"cleaned (headers, quotes, signatures removed) & {lk.iloc[1,1]:.3f} & {lk.iloc[1,2]:.3f} \\\\",
             r"\bottomrule", r"\end{tabular}", r"\\[6pt]", r"\begin{tabular}{lrrrr}", r"\toprule",
             " & ".join(rf"\textbf{{{c}}}" for c in ab.columns) + r" \\", r"\midrule"]
    for _, r in ab.iterrows():
        lines.append(" & ".join([r.iloc[0]] + [f"{v:.3f}" for v in r.iloc[1:]]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "ablation.tex").write_text("\n".join(lines), encoding="utf-8")

    pc = pd.read_csv(T / "per_class_f1.csv", index_col=0)
    tc = pd.read_csv(T / "top_confusions.csv").head(6)
    tc.columns = ["True class", "Predicted class", "Errors"]
    table(tc, "confusions", "Most frequent confusions of the best model (Multinomial NB + TF-IDF).", "tab:conf",
          colspec="llr")

    ks = pd.read_csv(T / "kmeans_k_selection.csv")[["k", "ARI", "NMI", "pureté", "silhouette"]]
    ks.columns = ["k", "ARI", "NMI", "Purity", "Silhouette"]
    ks["k"] = ks["k"].astype(str)
    table(ks, "kselection", "K-means on TF-IDF + LSA (100 dimensions): agreement with the 20 newsgroups "
          "as a function of k (labels used only for evaluation).", "tab:ksel", bold_max=["ARI", "NMI"])

    cah = pd.read_csv(T / "cah_vs_kmeans.csv")
    cah = cah[["critère", "ARI (20)", "NMI (20)", "pureté (20)", "ARI (7 familles)", "NMI (7 familles)", "taille du plus gros cluster (20)"]]
    cah.columns = ["Method", "ARI (20)", "NMI (20)", "Purity (20)", "ARI (7 fam.)", "NMI (7 fam.)", "Largest cluster"]
    cah["Method"] = cah["Method"].str.replace("K-means (même échantillon)", "K-means (same sample)", regex=False) \
        .str.replace("ward (euclidean)", "HAC Ward (Euclidean)", regex=False) \
        .str.replace("average (cosine)", "HAC average (cosine)", regex=False) \
        .str.replace("complete (cosine)", "HAC complete (cosine)", regex=False) \
        .str.replace("single (cosine)", "HAC single (cosine)", regex=False)
    cah["Largest cluster"] = cah["Largest cluster"].astype(int).astype(str)
    table(cah, "cah", "Hierarchical agglomerative clustering (HAC) vs K-means on a stratified sample of 2,000 "
          "messages (100 per class), cut at 20 clusters and at 7 clusters (families).", "tab:cah",
          bold_max=["ARI (20)", "NMI (20)", "Purity (20)"])

    ci = pd.read_csv(T / "kmeans_clusters_interpretation.csv", index_col=0).sort_values("part majoritaire", ascending=False)
    ci = ci.reset_index()
    ci.columns = ["Cluster", "Size", "Majority newsgroup", "Share", "Dominant terms"]
    ci["Dominant terms"] = ci["Dominant terms"].str.split(", ").str[:6].str.join(", ")
    table(ci, "clusters", "Interpretation of the 20 K-means clusters (dominant centroid terms; majority newsgroup "
          "and its share in the cluster).", "tab:clusters", colspec="rrllp{6.3cm}", nd=2, size=r"\scriptsize")

    opt = {
        "classic_vs_llm_vs_hybrid.csv": "llm",
        "temperature_study.csv": "temperature",
        "retrieval_comparison.csv": "retrieval",
        "agent_eval_summary.csv": "agent",
        "web_kpis.json": "kpis",
    }
    if (T / "classic_vs_llm_vs_hybrid.csv").exists():
        d = pd.read_csv(T / "classic_vs_llm_vs_hybrid.csv")
        d = d[["méthode", "accuracy", "F1 (macro)", "réponses invalides", "latence (s/msg)"]]
        d.columns = ["Method", "Accuracy", "F1", "Invalid answers", "Latency (s/msg)"]
        d["Method"] = (d["Method"].str.replace("Naïve Bayes", "Naive Bayes").str.replace("zero-shot + descriptions",
                       "zero-shot + label descriptions").str.replace("Hybride NB top-3 + LLM", "Hybrid: NB top-3 + LLM")
                       .str.replace("LLM P1", "LLM P1").str.replace("few-shot", "few-shot"))
        d["Invalid answers"] = d["Invalid answers"].astype(int).astype(str)
        table(d, "llm", "Classical vs LLM (Qwen2.5-3B, temperature 0) vs hybrid classification on the same stratified "
              "sample of 200 test messages (10 per class).", "tab:llm", bold_max=["Accuracy", "F1"], nd=3)
    if (T / "temperature_study.csv").exists():
        d = pd.read_csv(T / "temperature_study.csv")
        d.columns = ["Temperature", "Words", "Distinct-2", "Stability (Jaccard)", "Keyword coverage", "Topic fidelity"]
        d["Temperature"] = d["Temperature"].map(lambda x: f"{x:.1f}")
        table(d, "temperature", "Effect of the temperature on thread summaries (6 threads $\\times$ 3 runs per temperature).",
              "tab:temp", nd=3)
    if (T / "retrieval_comparison.csv").exists():
        d = pd.read_csv(T / "retrieval_comparison.csv")
        d.columns = ["Retrieval method", "P@5 (same topic)"]
        d["Retrieval method"] = ["TF-IDF (lexical)", "Word2Vec (IDF-weighted mean)", "nomic-embed-text (dense)",
                                 "Hybrid RRF (TF-IDF + dense)"]
        table(d, "retrieval", "Retrieval quality for short queries (subjects of 200 test messages; the query's own "
              "thread is excluded).", "tab:retrieval", bold_max=["P@5 (same topic)"])
    if (T / "agent_eval_summary.csv").exists():
        d = pd.read_csv(T / "agent_eval_summary.csv")
        d.columns = ["Metric", "Agent (tools)", "LLM only (no agent)"]
        tr = {"taux de réussite global": "Task success rate (16 scenarios)",
              "réussite — dans le périmètre": "Success, in-scope scenarios (13)",
              "refus correct — hors périmètre": "Correct refusal, out-of-scope (3)",
              "thème correct (20 classes)": "Correct newsgroup (in-scope)",
              "famille correcte": "Correct family (in-scope)",
              "rappel des outils (autonome)": "Tool recall (autonomous calls)",
              "précision des appels (autonome)": "Tool-call precision (autonomous)",
              "scénarios avec repli forcé": "Scenarios needing a forced call",
              "sources vérifiables / réponse": "Verifiable sources per answer",
              "temps moyen (s)": "Mean execution time (s)"}
        d["Metric"] = d["Metric"].map(tr)
        table(d, "agent", "Evaluation of the discussion-synthesis agent vs. the same LLM without tools.",
              "tab:agent", colspec="lrr", nd=2)
    if (T / "web_kpis.json").exists():
        k = json.loads((T / "web_kpis.json").read_text())
        rows = [("Sessions", k["sessions"]), ("Events", k["events"]),
                ("Interaction rate", f'{100*k["interaction_rate"]:.1f}\\%'),
                ("Active interactions per session", k["interactions_per_session"]),
                ("Searches", k["searches"]), ("Zero-result search rate", f'{100*k["zero_result_rate"]:.1f}\\%'),
                ("Search CTR", f'{100*k["search_ctr"]:.1f}\\%'),
                ("Suggested-discussion CTR", f'{100*k["suggestion_ctr"]:.1f}\\%'),
                ("Agent launches / mean rating", f'{k["agent_launches"]} / {k["agent_avg_rating"]}'),
                ("Mean session duration (s)", k["avg_session_duration_s"]),
                ("Bounce rate", f'{100*k["bounce_rate"]:.1f}\\%')]
        lines = [r"\begin{table}[htbp]", r"\centering\small",
                 r"\caption{Web Analytics KPIs computed on 405 sessions: 400 simulated sessions over 30 days and 5 real test sessions.}", r"\label{tab:kpis}",
                 r"\begin{tabular}{lr}", r"\toprule", r"\textbf{KPI} & \textbf{Value} \\", r"\midrule"] + \
                [f"{a} & {b} \\\\" for a, b in rows] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (OUT / "kpis.tex").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
