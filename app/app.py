"""Intelligent Forum Analyzer — plateforme d'exploration des discussions thématiques.

Lancement :  streamlit run app/app.py
La logique métier est dans src/ ; l'identité visuelle et les composants dans app/ui.py.
"""
from __future__ import annotations

import json
import re
import sys
import uuid
from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import analytics, llm  # noqa: E402
from src.config import FAMILIES, NEWSGROUPS, OLLAMA_MODEL, TABLES_DIR, TOPIC_DESCRIPTIONS  # noqa: E402
from src.search import ForumService  # noqa: E402
import ui  # noqa: E402
from ui import (AMBER, CHART_COLORS, FAMILY_COLORS, INK, RUST, SLATE, TEAL, chips, esc, family_badge,  # noqa: E402
                hero, md, note, section, style_fig, topic_badge)

st.set_page_config(page_title="Intelligent Forum Analyzer", page_icon="💬", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()

PAGES = ["Accueil", "Explorer", "Recherche", "Classifier", "Clusters", "Assistant RAG", "Agent",
         "Tableau de bord"]
ICONS = {"Accueil": "home", "Explorer": "explore", "Recherche": "search", "Classifier": "label",
         "Clusters": "bubble_chart", "Assistant RAG": "forum", "Agent": "smart_toy",
         "Tableau de bord": "monitoring"}


# ------------------------------------------------------------------ ressources
@st.cache_resource(show_spinner="Chargement des modèles…")
def get_service() -> ForumService:
    return ForumService()


@st.cache_resource(show_spinner="Initialisation de l'agent…")
def get_agent():
    from src.agent import ForumAgent
    return ForumAgent(get_service())


@st.cache_data(ttl=60)
def ollama_ok() -> bool:
    return llm.is_available()


svc = get_service()
df, threads = svc.a.df, svc.a.threads

# ------------------------------------------------------------------ session & tracking
if "sid" not in st.session_state:
    st.session_state.sid = uuid.uuid4().hex[:12]
    st.session_state.nav = "Accueil"
    st.session_state.last_page = None
    analytics.log_event(st.session_state.sid, "session_start")


def track(event_type: str, **kw):
    analytics.log_event(st.session_state.sid, event_type, **kw)


def go_to(page: str):
    st.session_state.nav = page


def open_thread(thread_id: str, source: str):
    """Callback : ouvre une discussion dans l'explorateur et journalise le clic."""
    t = threads.iloc[svc.a.row_of_thread[thread_id]]
    if source in ("click_result", "click_suggestion"):
        track(source, page=st.session_state.nav, thread_id=thread_id, topic=t.newsgroup,
              query=st.session_state.get("last_query_text"))
    st.session_state.exp_thread = thread_id
    st.session_state.nav = "Explorer"
    st.session_state.exp_family = t.family
    st.session_state.exp_group = t.newsgroup


def card(t: dict, key: str, source: str, **kw):
    ui.thread_card(t, key, open_thread, (t["thread_id"], source), **kw)


def need_llm() -> bool:
    if not ollama_ok():
        md(note("<b>Ollama n'est pas démarré.</b> Lancez l'application Ollama (ou <code>ollama serve</code>) "
                "puis rechargez la page.", "bad"))
        return False
    return True


if st.session_state.get("_goto"):  # discussion demandée depuis une fenêtre modale
    open_thread(st.session_state.pop("_goto"), "click_result")

# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    md('<div class="ifa-brand"><div class="ifa-logo">IF</div><div><div class="ifa-brand-name">'
       'Intelligent Forum<br>Analyzer</div><div class="ifa-brand-sub">Groupe 6 · FST Marrakech</div></div></div>')
    md('<div class="ifa-side-label">Navigation</div>')
    page = st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed",
                    format_func=lambda p: f":material/{ICONS[p]}: {p}")
    ok = ollama_ok()
    md(f'<div class="ifa-side-foot"><b>Corpus</b> · 20 Newsgroups<br>{len(df):,} messages · '
       f'{len(threads):,} discussions<br><br><b>LLM local</b> · {esc(OLLAMA_MODEL)}<br>'
       f'<span class="ifa-dot" style="background:{"#4CC38A" if ok else RUST}"></span>'
       f'{"disponible" if ok else "Ollama arrêté"}<br><br><b>Session anonyme</b><br>'
       f'<span style="font-family:monospace">{st.session_state.sid}</span></div>'.replace(",", " "))

if st.session_state.last_page != page:
    track("page_view", page=page)
    st.session_state.last_page = page


# ================================================================== ACCUEIL
def page_home():
    hero("NLP · Text Mining · LLM · Web Analytics", "Explorer une archive de forums, intelligemment",
         "Classement automatique des messages, découverte de sujets, recherche par similarité, "
         "assistant RAG et agent LLM qui résume une discussion et propose des discussions voisines. "
         "Tout tourne en local.", big=True)
    ui.kpi_row([(f"{len(df):,}".replace(",", " "), "messages nettoyés et anonymisés", INK),
                (f"{len(threads):,}".replace(",", " "), "discussions reconstituées", TEAL),
                ("20", "thématiques, regroupées en 7 familles", AMBER),
                ("0,781", "accuracy du classifieur Naïve Bayes", RUST)])
    st.write("")
    section("Que voulez-vous faire ?")
    feats = [("Explorer", "explore", "Parcourir les thématiques et lire les discussions.", SLATE),
             ("Recherche", "search", "Retrouver des discussions par mots-clés ou par sens.", TEAL),
             ("Classifier", "label", "Prédire la thématique d'un nouveau message.", AMBER),
             ("Clusters", "bubble_chart", "Voir les sujets découverts sans étiquettes.", "#8E7DBE"),
             ("Assistant RAG", "forum", "Poser une question, réponse sourcée par le forum.", INK),
             ("Agent", "smart_toy", "Synthèse complète d'un sujet par un agent LLM.", RUST)]
    for row in (feats[:3], feats[3:]):
        cols = st.columns(3)
        for c, (p, icon, text, color) in zip(cols, row):
            with c.container(border=True):
                md(f'<div class="ifa-feature-title">{esc(p)}</div><div class="ifa-feature-text">{esc(text)}</div>')
                st.button(f":material/{icon}: Ouvrir", key=f"home_{p}", on_click=go_to, args=(p,),
                          use_container_width=True)
    st.write("")
    left, right = st.columns([1.1, 1])
    counts = df.groupby(["family", "newsgroup"]).size().reset_index(name="messages")
    with left.container(border=True):
        fig = px.sunburst(counts, path=["family", "newsgroup"], values="messages", color="family",
                          color_discrete_map=FAMILY_COLORS)
        fig.update_traces(insidetextfont=dict(color="#FFFFFF"), hovertemplate="%{label}<br>%{value} messages")
        st.plotly_chart(style_fig(fig, 430, "Thématiques et familles"), use_container_width=True)
    mc = Path(TABLES_DIR / "model_comparison.csv")
    with right.container(border=True):
        if mc.exists():
            m = pd.read_csv(mc).sort_values("F1 (macro)")
            fig = go.Figure(go.Bar(x=m["F1 (macro)"], y=m["modèle"], orientation="h",
                                   marker_color=[TEAL if i == len(m) - 1 else "#C9D2DF" for i in range(len(m))],
                                   text=m["F1 (macro)"].map(lambda v: f"{v:.3f}"), textposition="outside"))
            fig.update_xaxes(range=[0.5, 0.85], title="F1 macro (jeu de test, 7 407 messages)")
            st.plotly_chart(style_fig(fig, 430, "Performances des classifieurs"), use_container_width=True)
    md(note("Les chiffres de cette page décrivent les <b>données</b>. Les indicateurs d'<b>usage</b> de la "
            "plateforme sont dans le tableau de bord.", "info"))


# ================================================================== EXPLORER
def page_explorer():
    hero("Explorer", "Parcourir les discussions", "Choisissez une famille, une thématique puis une discussion.")
    fams = sorted(set(FAMILIES.values()))
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1.3, 1])
        fam = c1.selectbox("Famille", fams, key="exp_family")
        groups = [g for g in NEWSGROUPS if FAMILIES[g] == fam]
        if st.session_state.get("exp_group") not in groups:
            st.session_state.exp_group = groups[0]
        group = c2.selectbox("Thématique", groups, key="exp_group")
        sort = c3.selectbox("Trier par", ["Plus de messages", "Ordre alphabétique"])
        if st.session_state.get("_last_topic") != group:
            track("topic_view", page="Explorer", topic=group)
            st.session_state._last_topic = group
        th = threads[threads.newsgroup == group]
        th = th.sort_values("n_messages", ascending=False) if sort == "Plus de messages" \
            else th.sort_values("title")
        options = th.thread_id.tolist()
        if st.session_state.get("exp_thread") not in options:
            st.session_state.exp_thread = options[0]
        labels = dict(zip(th.thread_id, th.title.str.slice(0, 95) + "  ·  " + th.n_messages.astype(str) + " msg"))
        tid = st.selectbox(f"Discussion — {len(th)} dans {group}", options, key="exp_thread",
                           format_func=lambda x: labels[x])
        md(f'<div class="ifa-meta" style="margin-top:.2rem"><i>{esc(TOPIC_DESCRIPTIONS[group])}</i> · '
           f'mots-clés de la thématique : {esc(", ".join(svc.a.meta["class_terms"][group][:10]))}</div>')

    t = threads.iloc[svc.a.row_of_thread[tid]]
    sims = svc.similar_threads(tid, k=5)
    if st.session_state.get("_last_thread") != tid:
        track("thread_view", page="Explorer", thread_id=tid, topic=t.newsgroup,
              meta={"suggestions": [s["thread_id"] for s in sims]})
        st.session_state._last_thread = tid

    st.write("")
    left, right = st.columns([1.75, 1], gap="large")
    with left:
        md(f'<div class="ifa-title" style="font-size:1.75rem">{esc(t.title)}</div>')
        md(f'<div style="margin:.6rem 0 .3rem 0">{family_badge(t.family)}{topic_badge(t.newsgroup)}'
           f'<span class="ifa-meta">{t.n_messages} message(s) · <span class="ifa-id">{esc(tid)}</span></span></div>')
        md(f'<div style="margin-bottom:1rem">{chips(svc.thread_keywords(tid, 10))}</div>')
        msgs = svc.thread_messages(tid)
        palette = [ui.family_color(t.newsgroup), SLATE, AMBER, TEAL, "#8E7DBE"]
        md("".join(ui.message_block(i + 1, m, palette[i % len(palette)]) for i, m in enumerate(msgs[:12])))
        if len(msgs) > 12:
            md(f'<div class="ifa-meta">… et {len(msgs) - 12} autres messages.</div>')
    with right:
        section("Discussions voisines", "Les plus proches par similarité TF-IDF.")
        for s_ in sims:
            card(s_, key=f"sim_{tid}_{s_['thread_id']}", source="click_suggestion")


# ================================================================== RECHERCHE
def page_search():
    hero("Recherche", "Rechercher des discussions",
         "La recherche <b>lexicale</b> retrouve les mots exacts (TF-IDF) ; la recherche <b>sémantique</b> "
         "retrouve le sens (embeddings nomic-embed-text). Requêtes en anglais.")
    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 1.4, 1.2])
        q = c1.text_input("Votre recherche", placeholder="ex. clipper chip encryption, nhl playoffs…",
                          key="search_q")
        mode = c2.segmented_control("Méthode", ["Lexicale", "Sémantique"], default="Lexicale") or "Lexicale"
        filt = c3.selectbox("Thématique", ["Toutes"] + NEWSGROUPS)
    if not q:
        st.write("")
        md('<div class="ifa-meta" style="margin-bottom:.4rem">Essayez un exemple :</div>')
        ex = st.columns(4)
        for c, e in zip(ex, ["space shuttle launch", "gun control", "jpeg image format", "motorcycle helmet"]):
            c.button(e, key=f"ex_{e}", on_click=lambda e=e: st.session_state.update(search_q=e),
                     use_container_width=True)
        return
    ng = None if filt == "Toutes" else filt
    mode_label = "Lexicale (TF-IDF)" if mode == "Lexicale" else "Sémantique (embeddings)"
    if mode == "Lexicale":
        res = svc.search_threads(q, k=10, newsgroup=ng)
    elif need_llm():
        from src.rag import semantic_search
        hits = semantic_search(q, k=25, newsgroup=ng)
        seen, res = set(), []
        for h in hits:
            if h["thread_id"] not in seen:
                seen.add(h["thread_id"])
                res.append(svc._thread_dict(svc.a.row_of_thread[h["thread_id"]], h["score"]))
        res = res[:10]
    else:
        res = []
    if st.session_state.get("last_query") != (q, mode_label, filt):
        track("search", page="Recherche", query=q, n_results=len(res),
              topic=res[0]["newsgroup"] if res else None, meta={"mode": mode_label, "filter": filt})
        st.session_state.last_query = (q, mode_label, filt)
        st.session_state.last_query_text = q
    st.write("")
    if not res:
        md(note("<b>Aucune discussion trouvée.</b> Vérifiez l'orthographe ou essayez d'autres mots-clés en "
                "anglais, ou la recherche sémantique.", "warn"))
        return
    topics = pd.Series([r["newsgroup"] for r in res]).value_counts()
    md(f'<div style="margin-bottom:.8rem"><span class="ifa-meta">{len(res)} discussions · thématiques '
       f'dominantes : </span>{"".join(topic_badge(k) for k in topics.index[:4])}</div>')
    cols = st.columns(2)
    for i, r in enumerate(res):
        card(r, key=f"res_{i}_{r['thread_id']}", source="click_result", rank=i + 1, container=cols[i % 2])


# ================================================================== CLASSIFIER
def page_classify():
    hero("Classifier", "Prédire la thématique d'un message",
         "Collez un message en anglais : Naïve Bayes et KNN (entraînés au chapitre 02) proposent leurs "
         "3 thématiques les plus probables ; le LLM peut être comparé.")
    left, right = st.columns([1, 1.05], gap="large")
    with left:
        with st.container(border=True):
            ex = df[df.split == "test"].sample(1, random_state=st.session_state.get("ex_seed", 0)).iloc[0]
            if st.button(":material/shuffle: Exemple aléatoire du jeu de test"):
                st.session_state.ex_seed = st.session_state.get("ex_seed", 0) + 1
                st.session_state.cls_text = ex.text[:1500]
                st.session_state.cls_truth = (ex.text[:1500], ex.newsgroup)
            text = st.text_area("Message", key="cls_text", height=260,
                                placeholder="Paste a forum message here…")
            use_llm = st.toggle(f"Comparer avec le LLM ({OLLAMA_MODEL}) et l'approche hybride")
            go_btn = st.button("Classer le message", type="primary", use_container_width=True)
        if go_btn and text.strip():
            res = svc.classify(text)
            if "error" in res:
                md(note(esc(res["error"]), "bad"))
            else:
                st.session_state.cls_res = res
                track("classify", page="Classifier", topic=res["naive_bayes"][0]["topic"])
                if use_llm and need_llm():
                    with st.spinner("Le LLM réfléchit…"):
                        a, dt = llm.ask(llm.classify_prompt(text, "desc"), num_predict=20)
                        cands = [r["topic"] for r in res["naive_bayes"]]
                        h, dt2 = llm.ask(llm.hybrid_prompt(text, cands), num_predict=20)
                    st.session_state.cls_llm = (llm.parse_label(a) or a, dt, llm.parse_label(h, cands) or h, dt2)
                else:
                    st.session_state.cls_llm = None
        elif go_btn:
            md(note("Saisissez d'abord un message.", "warn"))
    res = st.session_state.get("cls_res")
    with right:
        if not res:
            with st.container(border=True):
                md('<div class="ifa-section">Résultat</div><div class="ifa-section-cap">Le résultat apparaîtra '
                   'ici : thématique prédite, probabilités, mots-clés et cluster.</div>')
            return
        top = res["naive_bayes"][0]
        truth = st.session_state.get("cls_truth")
        fam = FAMILIES.get(top["topic"], "")
        md(f'<div class="ifa-theme-card"><div class="ifa-eyebrow">Thématique prédite · Naïve Bayes</div>'
           f'<div class="ifa-theme-name">{esc(top["topic"])}</div><div class="ifa-theme-desc">'
           f'{esc(TOPIC_DESCRIPTIONS.get(top["topic"], ""))} · famille {esc(fam)} · confiance '
           f'{100*top["proba"]:.0f} %</div></div>')
        st.write("")
        c1, c2 = st.columns(2)
        with c1.container(border=True):
            md('<div class="ifa-card-title">Naïve Bayes</div>' + ui.prob_bars(res["naive_bayes"], TEAL))
        with c2.container(border=True):
            md('<div class="ifa-card-title">KNN</div>' + ui.prob_bars(res["knn"], SLATE))
        with st.container(border=True):
            cl = svc.cluster_of_text(st.session_state.cls_text)
            md(f'<div class="ifa-card-title">Mots-clés extraits</div>{chips(res["keywords"])}'
               f'<div class="ifa-card-title" style="margin-top:.6rem">Cluster K-means n° {cl}</div>'
               f'{chips(svc.a.meta["cluster_terms"][str(cl)][:8])}')
            if truth and truth[0] == st.session_state.cls_text:
                md(f'<div class="ifa-meta" style="margin-top:.6rem">Vraie thématique de l\'exemple : '
                   f'{topic_badge(truth[1])}</div>')
            if st.session_state.get("cls_llm"):
                lab, dt, hyb, dt2 = st.session_state.cls_llm
                md(f'<div class="ifa-card-title" style="margin-top:.6rem">LLM</div>'
                   f'<div class="ifa-meta">LLM seul : {topic_badge(lab)} ({dt:.1f} s) · '
                   f'hybride NB top-3 → LLM : {topic_badge(hyb)} ({dt2:.1f} s)</div>')
        md('<div class="ifa-meta" style="margin:.4rem 0">La prédiction Naïve Bayes est-elle correcte ?</div>')
        f1, f2, _ = st.columns([1, 1, 2.5])
        if f1.button(":material/thumb_up: Oui", use_container_width=True):
            track("feedback", page="Classifier", topic=top["topic"], value=1)
            st.toast("Merci pour votre retour !")
        if f2.button(":material/thumb_down: Non", use_container_width=True):
            track("feedback", page="Classifier", topic=top["topic"], value=0)
            st.toast("Merci, retour enregistré.")


# ================================================================== CLUSTERS
@st.dialog("Discussions du cluster", width="large")
def cluster_dialog(cid: int):
    md(f'<div class="ifa-section">Cluster {cid}</div><div style="margin-bottom:.6rem">'
       f'{chips(svc.a.meta["cluster_terms"][str(cid)][:10])}</div>'
       '<div class="ifa-section-cap">Les discussions qui contiennent le plus de messages de ce cluster.</div>')
    ids = df[df.cluster == cid].thread_id.value_counts().head(8).index
    cols = st.columns(2)
    for i, tid in enumerate(ids):
        # une fenêtre modale est un fragment : on relance toute l'application pour changer de page
        if ui.thread_card(svc._thread_dict(svc.a.row_of_thread[tid], 0), f"cl_{cid}_{tid}", None, (),
                          show_score=False, container=cols[i % 2]):
            st.session_state._goto = tid
            st.rerun()


def page_clusters():
    hero("Clusters", "Sujets découverts sans étiquettes",
         "K-means (k = 20) sur TF-IDF réduit par LSA. Les étiquettes ne servent qu'à interpréter les groupes : "
         "la <b>pureté</b> est la part de la thématique majoritaire dans le cluster.")
    ct = pd.crosstab(df.cluster, df.newsgroup)
    info = pd.DataFrame({"cluster": ct.index, "taille": ct.sum(axis=1).values,
                         "maj": ct.idxmax(axis=1).values,
                         "purete": (ct.max(axis=1) / ct.sum(axis=1)).values})
    info = info.sort_values("purete", ascending=False)
    rows = [info.iloc[i:i + 4] for i in range(0, len(info), 4)]
    for r in rows:
        cols = st.columns(4)
        for c, (_, x) in zip(cols, r.iterrows()):
            cid = int(x.cluster)
            pc = TEAL if x.purete >= .8 else (AMBER if x.purete >= .5 else RUST)
            with c.container(border=True):
                md(f'<div style="display:flex;justify-content:space-between;align-items:baseline">'
                   f'<span class="ifa-card-title">Cluster {cid}</span><span class="ifa-meta">{int(x.taille)} msg</span></div>'
                   f'{topic_badge(x.maj)}<div class="ifa-meta" style="margin-top:.2rem">pureté {100*x.purete:.0f} %</div>'
                   f'{ui.bar(x.purete, pc)}<div style="margin-top:.6rem;min-height:3.4rem">'
                   f'{chips(svc.a.meta["cluster_terms"][str(cid)][:5])}</div>')
                if st.button("Voir les discussions →", key=f"cl_btn_{cid}", type="tertiary"):
                    cluster_dialog(cid)
    st.write("")
    with st.expander("Composition détaillée des clusters (carte de chaleur)"):
        ctn = ct.div(ct.sum(axis=1), axis=0)
        fig = px.imshow(ctn, aspect="auto", color_continuous_scale=["#FFFFFF", "#9CCFC4", TEAL, INK])
        fig.update_layout(coloraxis_colorbar=dict(title="part"))
        st.plotly_chart(style_fig(fig, 560), use_container_width=True)


# ================================================================== RAG
def page_rag():
    hero("Assistant RAG", "Poser une question au forum",
         "L'assistant retrouve les 5 messages les plus proches de la question, puis le LLM répond "
         "<b>uniquement</b> à partir d'eux, en citant leurs identifiants.")
    with st.container(border=True):
        q = st.text_input("Question (en anglais)", placeholder="What problems did users report with the Clipper chip?")
        c1, c2 = st.columns([3, 1])
        with c1.expander("Options"):
            temp = st.slider("Température", 0.0, 1.5, 0.2, 0.1,
                             help="0 = réponse stable et fidèle ; plus haut = plus variée.")
        clicked = c2.button("Demander", type="primary", use_container_width=True)
    if clicked and not q.strip():
        md(note("Saisissez d'abord une question.", "warn"))
    if clicked and q.strip() and need_llm():
        from src.rag import rag_answer
        with st.spinner("Recherche des messages et génération de la réponse…"):
            r = rag_answer(q, k=5, temperature=temp)
        track("search", page="Assistant RAG", query=q, n_results=len(r["sources"]),
              topic=r["sources"][0]["newsgroup"] if r["sources"] else None, meta={"mode": "rag"})
        st.session_state.rag_last = (q, r)
    last = st.session_state.get("rag_last")
    if not last:
        return
    q, r = last
    st.write("")
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        with st.container(border=True):
            md(f'<div class="ifa-eyebrow">Réponse</div><div class="ifa-card-title" style="font-size:1.08rem">'
               f'{esc(q)}</div>')
            md(ui.cite_html(r["answer"]))
            md(f'<div class="ifa-meta" style="margin-top:.6rem">Latence : {r["latency_s"]} s · modèle '
               f'{esc(OLLAMA_MODEL)}</div>')
    with right:
        section("Sources", "Messages fournis au LLM.")
        for i, s in enumerate(r["sources"]):
            with st.container(border=True):
                md(f'<div class="ifa-card-title"><span class="ifa-cite">{esc(s["msg_id"])}</span> '
                   f'{esc(s["subject"])}</div><div>{topic_badge(s["newsgroup"])}'
                   f'<span class="ifa-meta">score {s["score"]:.2f}</span></div>'
                   f'<div class="ifa-meta" style="margin-top:.35rem">{esc(" ".join(s["snippet"].split())[:220])}…</div>')
                st.button("Ouvrir la discussion →", key=f"rag_{i}", on_click=open_thread,
                          args=(s["thread_id"], "click_result"), type="tertiary")


# ================================================================== AGENT
STEP_STYLE = {"guardrail": ("Garde-fou", RUST), "plan": ("Plan", SLATE), "llm": ("Décision LLM", "#8E7DBE"),
              "tool_call": ("Outil", TEAL), "verification": ("Vérification", AMBER),
              "final": ("Réponse", INK), "error": ("Erreur", RUST)}


def step_html(s) -> str:
    label, color = STEP_STYLE.get(s.kind, (s.kind, SLATE))
    args = f'<div class="ifa-step-args">{esc(json.dumps(s.args)[:140])}</div>' if s.args else ""
    forced = ' <span class="ifa-forced">forcé par la vérification</span>' if not s.autonomous else ""
    return (f'<div class="ifa-step"><span class="ifa-dot" style="background:{color};margin-top:6px"></span>'
            f'<span class="ifa-step-kind" style="color:{color}">{label}</span><div style="flex:1">'
            f'<b>{esc(s.name)}</b>{forced}{args}</div><span class="ifa-meta">{s.duration_s} s</span></div>')


def split_answer(text: str) -> tuple[str, list[str]]:
    """Sépare la réponse finale du LLM en résumé et points clés (sections Markdown)."""
    t = re.sub(r"(?s)^\s*#+\s*Theme\b.*?(?=^#+\s)", "", text, flags=re.M)
    parts = re.split(r"(?m)^#+\s*", t)
    summary, points = "", []
    for p in parts:
        head, _, body = p.partition("\n")
        if head.lower().startswith("summary"):
            summary = body.strip()
        elif head.lower().startswith("key"):
            points = [re.sub(r"^[-*•\d.\s]+", "", ln).strip() for ln in body.splitlines() if ln.strip()]
    return (summary or t.strip()), points


def page_agent():
    hero("Agent LLM", "Synthèse d'un sujet par un agent",
         "Pour un sujet, l'agent retrouve les messages, identifie la thématique, résume et propose des "
         "discussions voisines. Il choisit lui-même ses outils ; chaque étape est vérifiée et journalisée.")
    with st.container(border=True):
        c1, c2 = st.columns([4, 1])
        q = c1.text_input("Sujet", placeholder="ex. space shuttle launch delays", label_visibility="collapsed")
        clicked = c2.button(":material/play_arrow: Lancer l'agent", type="primary", use_container_width=True)
        with st.expander("Outils et garde-fous de l'agent"):
            md(chips(["search_messages", "classify_topic", "summarize_messages", "find_similar_discussions",
                      "get_topic_overview"])
               + '<div class="ifa-meta" style="margin-top:.4rem">Refus des demandes hors périmètre et des '
                 'demandes de données personnelles · les outils n\'acceptent que des identifiants réellement '
                 'retrouvés · corpus anonymisé.</div>')
    if clicked and not q.strip():
        md(note("Saisissez d'abord un sujet.", "warn"))
    if clicked and q.strip() and need_llm():
        agent = get_agent()
        track("agent_launch", page="Agent", query=q)
        box = st.status("L'agent travaille…", expanded=True)

        def on_step(s):
            box.markdown(step_html(s), unsafe_allow_html=True)
            if s.kind == "tool_call":
                track("tool_call", page="Agent", query=s.name, meta={"autonomous": s.autonomous})

        run = agent.run(q, on_step=on_step)
        box.update(label=f"Terminé en {run.total_s} s — {run.status}", state="complete", expanded=False)
        if run.theme:
            track("topic_view", page="Agent", topic=run.theme)
        st.session_state.agent_run = run
    run = st.session_state.get("agent_run")
    if not run:
        return
    st.write("")
    if run.status in ("refused", "no_result"):
        md(note(f"<b>{'Demande refusée' if run.status == 'refused' else 'Aucun résultat pertinent'}</b> — "
                f"{esc(run.answer)}", "warn"))
        return
    summary, points = split_answer(run.answer)
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        md(f'<div class="ifa-theme-card"><div class="ifa-eyebrow">Sujet : {esc(run.query)}</div>'
           f'<div class="ifa-theme-name">{esc(run.theme)}</div><div class="ifa-theme-desc">'
           f'{esc(TOPIC_DESCRIPTIONS.get(run.theme, ""))} · famille {esc(run.theme_family)}</div></div>')
        st.write("")
        with st.container(border=True):
            md('<div class="ifa-section">Résumé</div>')
            md(ui.cite_html(summary))
            if points:
                md('<div class="ifa-section" style="margin-top:.8rem">Points clés</div><ul class="ifa-answer">'
                   + "".join(f"<li>{ui.cite_html(p).replace(chr(10), ' ')}</li>" for p in points) + "</ul>")
        with st.container(border=True):
            md('<div class="ifa-section">Sources</div>' + "".join(
                f'<div style="padding:.35rem 0;border-bottom:1px dashed #E6E9EE"><span class="ifa-cite">'
                f'{esc(s["msg_id"])}</span> {esc(s["subject"])} {topic_badge(s["newsgroup"])}</div>'
                for s in run.sources))
    with right:
        section("Discussions voisines", f"Durée totale {run.total_s} s.")
        for s in run.similar:
            card(s, key=f"ag_{run.run_id}_{s['thread_id']}", source="click_suggestion")
        with st.container(border=True):
            with st.form(f"rate_{run.run_id}", border=False):
                note_v = st.slider("Votre évaluation de la réponse", 1, 5, 4)
                if st.form_submit_button("Envoyer l'évaluation", use_container_width=True):
                    track("agent_rating", page="Agent", value=note_v, query=run.query, topic=run.theme)
                    st.toast("Évaluation enregistrée.")
    with st.expander("Journal d'exécution (étapes et appels d'outils)"):
        md("".join(step_html(s) for s in run.steps))
        md(f'<div class="ifa-meta" style="margin-top:.6rem"><b>Plan du LLM</b><br>{esc(run.plan)}</div>')


# ================================================================== TABLEAU DE BORD
def page_dashboard():
    hero("Web Analytics", "Tableau de bord d'usage",
         "Indicateurs calculés à partir des événements anonymes de l'application. Les sessions simulées "
         "servent à valider la chaîne de calcul ; filtrez « Réelles uniquement » pour l'usage réel.")
    ev_all = analytics.load_events()
    if ev_all.empty:
        md(note("Aucun événement. Lancez <code>python -m scripts.simulate_traffic</code> ou utilisez "
                "l'application.", "info"))
        return
    with st.container(border=True):
        c1, c2 = st.columns([1.3, 1])
        src = c1.segmented_control("Données", ["Toutes", "Réelles uniquement", "Simulées uniquement"],
                                   default="Toutes") or "Toutes"
        dmin, dmax = ev_all.ts.min().date(), ev_all.ts.max().date()
        rng = c2.date_input("Période", (max(dmin, dmax - timedelta(days=30)), dmax), min_value=dmin,
                            max_value=dmax)
    ev = ev_all.copy()
    if src == "Réelles uniquement":
        ev = ev[ev.simulated == 0]
    elif src == "Simulées uniquement":
        ev = ev[ev.simulated == 1]
    if isinstance(rng, tuple) and len(rng) == 2:
        ev = ev[(ev.ts.dt.date >= rng[0]) & (ev.ts.dt.date <= rng[1])]
    if ev.empty:
        md(note("Aucun événement pour ces filtres.", "warn"))
        return
    k = analytics.compute_kpis(ev)
    pct = lambda v: f"{100*v:.1f} %".replace(".", ",")  # noqa: E731
    st.write("")
    ui.kpi_row([(k["sessions"], "sessions", INK), (pct(k["interaction_rate"]), "taux d'interaction", TEAL),
                (k["searches"], "recherches", INK), (k["thread_views"], "discussions lues", INK),
                (k["agent_launches"], "lancements de l'agent", INK)])
    st.write("")
    ui.kpi_row([(pct(k["search_ctr"]), "CTR des recherches", AMBER),
                (pct(k["suggestion_ctr"]), "CTR des discussions voisines", AMBER),
                (pct(k["zero_result_rate"]), "recherches sans résultat", RUST),
                ((f'{k["agent_avg_rating"]} / 5'.replace(".", ",") if k["agent_avg_rating"] else "–"),
                 "note moyenne de l'agent", INK),
                (pct(k["bounce_rate"]), "taux de rebond", SLATE)])
    st.write("")

    def chart(col, fig, h, title, legend=False):
        with col.container(border=True):
            st.plotly_chart(style_fig(fig, h, title, legend), use_container_width=True)

    a, b = st.columns(2)
    tt = analytics.top_topics(ev, 12).sort_values("views")
    fig = go.Figure(go.Bar(x=tt.views, y=tt.topic, orientation="h",
                           marker_color=[ui.family_color(t) for t in tt.topic]))
    chart(a, fig, 400, "Thématiques consultées")
    fs = analytics.frequent_searches(ev, 12).sort_values("count")
    fig = go.Figure(go.Bar(x=fs["count"], y=fs.query_norm, orientation="h",
                           marker_color=[RUST if z > 0 else SLATE for z in fs.zero_result]))
    with b.container(border=True):
        st.plotly_chart(style_fig(fig, 360, "Recherches fréquentes"), use_container_width=True)
        zr = ev[(ev.event_type == "search") & (ev.n_results == 0)]["query"].str.lower().value_counts().head(8)
        if len(zr):
            md('<div class="ifa-meta">Sans résultat : ' + chips(f"{q} ({n})" for q, n in zr.items()) + "</div>")

    a, b = st.columns(2)
    pt = analytics.popular_threads(ev, 8)
    pt["title"] = pt.thread_id.map(threads.set_index("thread_id")["title"]).str.slice(0, 70)
    with a.container(border=True):
        md('<div class="ifa-section">Discussions populaires</div>')
        md("".join(f'<div style="display:flex;justify-content:space-between;gap:.6rem;padding:.45rem 0;'
                   f'border-bottom:1px dashed #E6E9EE"><div><span class="ifa-rank">{i + 1}</span>{esc(r.title)} '
                   f'{topic_badge(r.topic)}</div><span class="ifa-meta" style="white-space:nowrap">{r.views} vues'
                   f'</span></div>' for i, r in enumerate(pt.itertuples())))
    fn = analytics.funnel(ev)
    fig = go.Figure(go.Funnel(y=fn.step, x=fn.sessions, marker_color=[INK, SLATE, TEAL, AMBER, RUST][:len(fn)],
                              textinfo="value+percent initial"))
    chart(b, fig, 380, "Entonnoir de navigation (sessions)")

    a, b = st.columns(2)
    da = analytics.daily_activity(ev)
    fig = go.Figure([go.Scatter(x=da.date, y=da.sessions, name="sessions", mode="lines+markers",
                                line=dict(color=INK, width=2)),
                     go.Scatter(x=da.date, y=da.events, name="événements", mode="lines", yaxis="y2",
                                line=dict(color=AMBER, width=2, dash="dot"))])
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False))
    chart(a, fig, 340, "Activité quotidienne", legend=True)
    fu = analytics.feature_usage(ev).sort_values("views")
    fig = go.Figure(go.Bar(x=fu.views, y=fu.page, orientation="h", marker_color=TEAL))
    chart(b, fig, 340, "Utilisation des fonctionnalités (pages vues)")

    a, b = st.columns(2)
    rt = ev[ev.event_type == "agent_rating"]
    if len(rt):
        vc = rt.value.astype(int).value_counts().reindex(range(1, 6), fill_value=0)
        fig = go.Figure(go.Bar(x=[f"{i} ★" for i in vc.index], y=vc.values, marker_color=AMBER))
        chart(a, fig, 300, "Notes données à l'agent")
    tu = analytics.agent_tool_usage(ev)
    if len(tu):
        fig = go.Figure(go.Bar(x=tu.tool, y=tu.calls, marker_color=CHART_COLORS[:len(tu)]))
        chart(b, fig, 300, "Appels d'outils de l'agent")
    with st.expander("Données brutes (événements)"):
        st.dataframe(ev.sort_values("ts", ascending=False).head(500), hide_index=True)
        st.download_button("Exporter en CSV", ev.to_csv(index=False).encode(), "events.csv", "text/csv")


{"Accueil": page_home, "Explorer": page_explorer, "Recherche": page_search, "Classifier": page_classify,
 "Clusters": page_clusters, "Assistant RAG": page_rag, "Agent": page_agent,
 "Tableau de bord": page_dashboard}[page]()
