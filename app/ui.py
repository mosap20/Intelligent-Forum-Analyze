"""Identité visuelle et composants d'interface de l'application (HTML/CSS + Plotly).

Toutes les chaînes HTML sont construites sur une seule ligne : en Markdown, une ligne indentée de
4 espaces serait affichée comme du code. Tout texte venant du corpus ou du LLM passe par `esc()`.
"""
from __future__ import annotations

import html
import re

import plotly.graph_objects as go
import streamlit as st

from src.config import FAMILIES

# ------------------------------------------------------------------ palette
INK, INK_2, AMBER, TEAL, RUST, SLATE = "#1B2A41", "#2E4057", "#F2A541", "#3E8E7E", "#C8553D", "#6C8EAD"
MUTED, LINE, BG = "#5B6779", "#E2E6EC", "#F4F5F7"
FAMILY_COLORS = {
    "Informatique": "#4C6FA5", "Loisirs": "#D98E2B", "Sport": "#3E8E7E", "Sciences": "#8E7DBE",
    "Politique": "#C8553D", "Religion": "#6F8450", "Petites annonces": "#A8687A",
}
CHART_COLORS = [INK, AMBER, TEAL, SLATE, RUST, "#8E7DBE", "#6F8450", "#A8687A"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, p, li, label, input, textarea, select, button { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }
.ifa-kpi-value { white-space: nowrap; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1320px; }
h1, h2, h3, .ifa-serif { font-family: 'Fraunces', Georgia, Cambria, serif !important; letter-spacing: -0.01em; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"] { display: none; }

/* ---------- barre latérale ---------- */
section[data-testid="stSidebar"] { border-right: none; }
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: 1.2rem; }
.ifa-brand { display:flex; align-items:center; gap:.7rem; margin: .2rem 0 1.4rem 0; }
.ifa-logo { width:40px; height:40px; border-radius:12px; background:#F2A541; color:#1B2A41; display:flex; align-items:center; justify-content:center; font-family:'Fraunces',Georgia,serif; font-weight:650; font-size:1.05rem; }
.ifa-brand-name { font-family:'Fraunces',Georgia,serif; font-size:1.12rem; line-height:1.15; color:#FFFFFF; font-weight:600; }
.ifa-brand-sub { font-size:.72rem; color:#9AA8BC; letter-spacing:.04em; text-transform:uppercase; margin-top:2px; }
.ifa-side-label { font-size:.68rem; letter-spacing:.12em; text-transform:uppercase; color:#7F8EA5; margin:.2rem 0 .4rem .2rem; font-weight:600; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 2px; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label { width:100%; padding:.52rem .75rem; border-radius:10px; margin:0; transition: background .15s; cursor:pointer; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display:none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: rgba(255,255,255,.06); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) { background: rgba(242,165,65,.15); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { color:#F2A541 !important; font-weight:600; }
section[data-testid="stSidebar"] div[role="radiogroup"] p { font-size:.93rem; color:#D5DCE6; }
.ifa-side-foot { margin-top:1.6rem; padding:.9rem 1rem; border-radius:12px; background:#24344F; font-size:.78rem; color:#B7C2D2; line-height:1.6; }
.ifa-side-foot b { color:#FFFFFF; font-weight:600; }
.ifa-dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; vertical-align:middle; }

/* ---------- en-tête de page ---------- */
.ifa-hero { margin: 0 0 1.6rem 0; }
.ifa-eyebrow { font-size:.74rem; letter-spacing:.14em; text-transform:uppercase; color:#C47F1E; font-weight:700; margin-bottom:.35rem; }
.ifa-title { font-family:'Fraunces',Georgia,serif; font-size:2.35rem; line-height:1.1; color:#1B2A41; font-weight:600; margin:0; }
.ifa-sub { color:#5B6779; font-size:1.02rem; margin-top:.55rem; max-width: 820px; line-height:1.55; }
.ifa-hero-big .ifa-title { font-size:3rem; }

/* ---------- cartes ---------- */
div[data-testid="stVerticalBlockBorderWrapper"], div.stVerticalBlock[data-testid="stVerticalBlock"]:has(> div > div > .ifa-card-anchor) { background:#FFFFFF; border-radius:14px; }
[data-testid="stVerticalBlockBorderWrapper"] { box-shadow: 0 1px 2px rgba(27,42,65,.04), 0 4px 16px rgba(27,42,65,.04); }
.ifa-kpi { background:#FFFFFF; border:1px solid #E2E6EC; border-radius:14px; padding:1rem 1.15rem; height:100%; box-shadow: 0 1px 2px rgba(27,42,65,.04); }
.ifa-kpi-value { font-family:'Fraunces',Georgia,serif; font-size:1.9rem; font-weight:600; line-height:1.1; }
.ifa-kpi-label { color:#5B6779; font-size:.82rem; margin-top:.3rem; line-height:1.35; }
.ifa-section { font-family:'Fraunces',Georgia,serif; font-size:1.25rem; font-weight:600; color:#1B2A41; margin:.4rem 0 .15rem 0; }
.ifa-section-cap { color:#5B6779; font-size:.86rem; margin-bottom:.7rem; }
.ifa-card-title { font-weight:600; font-size:1rem; color:#1B2A41; line-height:1.35; margin-bottom:.35rem; }
.ifa-meta { color:#5B6779; font-size:.8rem; }
.ifa-rank { display:inline-flex; width:26px; height:26px; border-radius:8px; background:#F4F5F7; color:#2E4057; font-weight:700; font-size:.8rem; align-items:center; justify-content:center; margin-right:.55rem; }
.ifa-feature-icon { width:38px; height:38px; border-radius:11px; display:flex; align-items:center; justify-content:center; font-size:1.2rem; margin-bottom:.6rem; }
.ifa-feature-title { font-weight:650; font-size:1rem; color:#1B2A41; }
.ifa-feature-text { color:#5B6779; font-size:.86rem; line-height:1.5; margin-top:.2rem; min-height:2.6rem; }

/* ---------- badges et puces ---------- */
.ifa-badge { display:inline-block; padding:.16rem .55rem; border-radius:999px; font-size:.74rem; font-weight:600; margin:0 .3rem .3rem 0; white-space:nowrap; }
.ifa-chip { display:inline-block; padding:.18rem .6rem; border-radius:8px; font-size:.78rem; background:#F1F3F6; color:#2E4057; margin:0 .3rem .35rem 0; border:1px solid #E6E9EE; }
.ifa-id { font-family: ui-monospace, 'Cascadia Code', Consolas, monospace; font-size:.74rem; color:#5B6779; background:#F4F5F7; padding:.1rem .4rem; border-radius:6px; }
.ifa-bar { height:6px; border-radius:6px; background:#EEF0F3; overflow:hidden; margin-top:.35rem; }
.ifa-bar > div { height:100%; border-radius:6px; }

/* ---------- messages ---------- */
.ifa-msg { background:#FFFFFF; border:1px solid #E2E6EC; border-radius:14px; padding:1rem 1.15rem; margin-bottom:.75rem; }
.ifa-msg-head { display:flex; align-items:center; gap:.6rem; margin-bottom:.55rem; }
.ifa-avatar { width:30px; height:30px; border-radius:50%; display:flex; align-items:center; justify-content:center; color:#fff; font-size:.78rem; font-weight:700; }
.ifa-msg-body { font-size:.9rem; line-height:1.55; color:#26344A; max-height:300px; overflow:auto; }

/* ---------- probabilités ---------- */
.ifa-prob { margin-bottom:.7rem; }
.ifa-prob-row { display:flex; justify-content:space-between; font-size:.86rem; color:#26344A; }
.ifa-prob-row b { font-weight:600; }

/* ---------- agent ---------- */
.ifa-step { display:flex; align-items:flex-start; gap:.6rem; padding:.35rem 0; font-size:.86rem; border-bottom:1px dashed #E6E9EE; }
.ifa-step-kind { font-weight:600; min-width:92px; }
.ifa-step-args { font-family: ui-monospace, Consolas, monospace; font-size:.74rem; color:#5B6779; word-break:break-all; }
.ifa-forced { color:#C8553D; font-weight:600; font-size:.74rem; }
.ifa-theme-card { border-radius:14px; padding:1.1rem 1.2rem; color:#FFFFFF; background:#1B2A41; }
.ifa-theme-card .ifa-eyebrow { color:#F2A541; }
.ifa-theme-name { font-family:'Fraunces',Georgia,serif; font-size:1.6rem; font-weight:600; }
.ifa-theme-desc { color:#C9D2DF; font-size:.9rem; margin-top:.2rem; }
.ifa-answer { font-size:.97rem; line-height:1.65; color:#26344A; }
.ifa-cite { display:inline-block; font-family: ui-monospace, Consolas, monospace; font-size:.76rem; background:#FDF1DE; color:#8A5A12; border-radius:6px; padding:0 .35rem; }
.ifa-note { border-radius:12px; padding:.8rem 1rem; font-size:.86rem; line-height:1.5; }

/* ---------- widgets ---------- */
.stButton > button { border-radius:10px; font-weight:600; }
.stButton > button[kind="primary"] { background:#1B2A41; border-color:#1B2A41; }
.stButton > button[kind="primary"]:hover { background:#2E4057; border-color:#2E4057; }
.stButton > button[kind="tertiary"] { color:#C47F1E; padding-left:0; }
.stButton > button[kind="tertiary"]:hover { color:#1B2A41; }
.stButton > button[kind="tertiary"] p { font-size:.86rem; }
.ifa-rank { background:#E9ECF1 !important; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea { font-size:.98rem; }
[data-testid="stExpander"] details { border-radius:12px; background:#FFFFFF; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    """Échappe un texte pour l'insérer dans du HTML, sur une seule ligne (les sauts deviennent <br>) :
    une ligne vide terminerait le bloc HTML et le reste serait interprété comme du Markdown."""
    t = html.escape(str(x), quote=True).replace("\r\n", "\n")
    return re.sub(r"\n", "<br>", t)


def md(s: str, container=st):
    container.markdown(s, unsafe_allow_html=True)


# ------------------------------------------------------------------ composants
def hero(eyebrow: str, title: str, sub: str = "", big: bool = False, container=st):
    cls = "ifa-hero ifa-hero-big" if big else "ifa-hero"
    md(f'<div class="{cls}"><div class="ifa-eyebrow">{esc(eyebrow)}</div>'
       f'<div class="ifa-title">{esc(title)}</div>'
       + (f'<div class="ifa-sub">{sub}</div>' if sub else "") + "</div>", container)


def section(title: str, caption: str = "", container=st):
    md(f'<div class="ifa-section">{esc(title)}</div>'
       + (f'<div class="ifa-section-cap">{caption}</div>' if caption else ""), container)


def kpi(value, label: str, color: str = INK) -> str:
    return (f'<div class="ifa-kpi"><div class="ifa-kpi-value" style="color:{color}">{esc(value)}</div>'
            f'<div class="ifa-kpi-label">{esc(label)}</div></div>')


def kpi_row(items: list[tuple], container=st):
    cols = container.columns(len(items))
    for c, it in zip(cols, items):
        md(kpi(*it), c)


def family_color(newsgroup: str) -> str:
    return FAMILY_COLORS.get(FAMILIES.get(newsgroup, ""), SLATE)


def topic_badge(newsgroup: str) -> str:
    c = family_color(newsgroup)
    return f'<span class="ifa-badge" style="background:{c}1A;color:{c}">{esc(newsgroup)}</span>'


def family_badge(family: str) -> str:
    c = FAMILY_COLORS.get(family, SLATE)
    return f'<span class="ifa-badge" style="background:{c};color:#FFFFFF">{esc(family)}</span>'


def chips(words, limit: int | None = None) -> str:
    words = list(words)[:limit] if limit else list(words)
    return "".join(f'<span class="ifa-chip">{esc(w)}</span>' for w in words)


def bar(value: float, color: str = AMBER) -> str:
    v = max(0.0, min(1.0, float(value)))
    return f'<div class="ifa-bar"><div style="width:{100*v:.0f}%;background:{color}"></div></div>'


def prob_bars(rows: list[dict], color: str) -> str:
    out = []
    for i, r in enumerate(rows):
        c = color if i == 0 else "#B9C3D0"
        out.append(f'<div class="ifa-prob"><div class="ifa-prob-row"><span>{"<b>" if i == 0 else ""}'
                   f'{esc(r["topic"])}{"</b>" if i == 0 else ""}</span><span>{100*r["proba"]:.0f} %</span></div>'
                   f'{bar(r["proba"], c)}</div>')
    return "".join(out)


def thread_card(t: dict, key: str, on_open, args: tuple, rank: int | None = None, show_score: bool = True,
                container=st):
    with container.container(border=True):
        r = f'<span class="ifa-rank">{rank}</span>' if rank else ""
        score = (f' · similarité {t["score"]:.2f}' if show_score and t.get("score") else "")
        md(f'<div class="ifa-card-title">{r}{esc(t["title"])}</div>'
           f'<div>{topic_badge(t["newsgroup"])}<span class="ifa-meta">{t["n_messages"]} message(s){score} · '
           f'<span class="ifa-id">{esc(t["thread_id"])}</span></span></div>')
        if on_open is None:
            return st.button("Ouvrir la discussion →", key=key, type="tertiary")
        st.button("Ouvrir la discussion →", key=key, on_click=on_open, args=args, type="tertiary")
        return False


def message_block(i: int, m: dict, color: str) -> str:
    return (f'<div class="ifa-msg"><div class="ifa-msg-head"><div class="ifa-avatar" style="background:{color}">'
            f'{i}</div><div><b style="font-size:.9rem">Message {i}</b> '
            f'<span class="ifa-id">{esc(m["msg_id"])}</span></div></div>'
            f'<div class="ifa-msg-body">{esc(m["text"].strip())}</div></div>')


def note(text: str, kind: str = "info") -> str:
    bg, fg = {"info": ("#EAF1F8", "#2E4057"), "warn": ("#FDF1DE", "#7A4E0F"),
              "bad": ("#FBE9E5", "#8A2F1C"), "ok": ("#E6F2EF", "#24594E")}[kind]
    return f'<div class="ifa-note" style="background:{bg};color:{fg}">{text}</div>'


def cite_html(text: str) -> str:
    """Réponse du LLM à afficher en Markdown (gras, listes) : HTML échappé, identifiants cités mis en évidence."""
    t = html.escape(str(text), quote=False)
    return re.sub(r"\[?\b(M\d{5})\b\]?", r'<span class="ifa-cite">\1</span>', t)


# ------------------------------------------------------------------ graphiques
def style_fig(fig: go.Figure, height: int = 360, title: str | None = None, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=8, r=12, t=46 if title else 12, b=8),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=INK_2),
        title=dict(text=title, font=dict(family="Fraunces, Georgia, serif", size=16, color=INK), x=0, xanchor="left")
        if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=1, xanchor="right", title=None), colorway=CHART_COLORS,
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, bordercolor=LINE))
    fig.update_xaxes(gridcolor="#EEF0F3", zeroline=False, linecolor=LINE, title_font=dict(size=11, color=MUTED))
    fig.update_yaxes(gridcolor="#EEF0F3", zeroline=False, linecolor=LINE, title_font=dict(size=11, color=MUTED))
    return fig
