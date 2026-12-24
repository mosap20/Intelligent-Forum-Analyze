# Intelligent Forum Analyzer — Groupe 6
**Projet de fin de module NLP & Web Analytics — IRSI 3, FST Marrakech (2026-2027)**
Hajar Elasi · Ali Drissi · Mossaab Sadki

Plateforme intelligente d'organisation et d'exploration des discussions en ligne, construite sur le corpus
**20 Newsgroups** : prétraitement NLP, classification (Naïve Bayes, KNN), découverte de sujets (K-means, CAH),
LLM local (Ollama / Qwen2.5), RAG, **agent de synthèse de discussions** et **Web Analytics**.

---

## Démarrage rapide (membres du groupe)

Pour lancer l'application sans tout recalculer (~10 min, surtout des téléchargements) :

```powershell
git clone https://github.com/mosap20/Intelligent-Forum-Analyze.git
cd Intelligent-Forum-Analyze
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

1. Installer [Ollama](https://ollama.com) (local, aucun compte), puis :
   ```powershell
   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text
   ```
2. Télécharger **`data_models.zip`** depuis la page **Releases** du dépôt et le décompresser **à la racine**
   du projet : on doit obtenir les dossiers `data/` et `models/` à côté de `src/`.
3. Construire l'interface React (une seule fois, [Node.js](https://nodejs.org) 20 ou plus) :
   ```powershell
   npm install --prefix frontend
   npm run build --prefix frontend
   ```
4. Lancer l'application :
   ```powershell
   uvicorn api.main:app --port 8000
   ```
   Elle s'ouvre sur http://localhost:8000. Pour modifier l'interface, lancer en plus
   `npm run dev --prefix frontend` (http://localhost:5180, rechargement automatique).
   L'ancienne interface reste disponible : `streamlit run app/app.py`. Sans Ollama, tout fonctionne sauf l'assistant RAG, l'agent et la
   comparaison LLM du classifieur ; la page Agent permet alors de revoir les exécutions enregistrées.

Sans le zip, les dossiers `data/` et `models/` se reconstruisent avec les étapes de la section 2 (~45 min).
Les résultats (`results/`), les notebooks exécutés, l'article et la présentation sont déjà dans le dépôt.

**Travailler à plusieurs** : `git pull` avant de commencer, une branche par tâche
(`git switch -c etat-de-l-art`), puis `git push` et une *pull request*. Ne jamais committer `data/` ni `models/`
(ils sont exclus par `.gitignore`).

## 1. Installation

Prérequis : Python 3.10+, [Ollama](https://ollama.com) (exécution **locale**, aucun compte requis).

```powershell
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

## 2. Reconstruire tout le projet (ordre d'exécution)

| Étape | Commande | Durée indicative* |
|---|---|---|
| 1. Corpus nettoyé + discussions | exécuté par le notebook 01 (ou `python -c "from src.data_loader import build_corpus; build_corpus()"`) | ~1 min |
| 2. Prétraitement (lemmatisation) | automatique au premier `load_preprocessed()` | ~5 min |
| 3. Notebooks 01 → 04 | `python -m scripts.make_notebooks --execute --only 01,02,03,04` | ~10 min |
| 4. Index sémantique (embeddings) | `python -m scripts.build_index` | ~3 min (GPU) |
| 5. Notebooks 05 → 07 (Ollama requis) | `python -m scripts.make_notebooks --execute --only 05,06,07` | ~25 min |
| 6. Trafic simulé (tableau de bord) | `python -m scripts.simulate_traffic --sessions 400 --days 30` | ~1 min |
| 7. Application web | `uvicorn api.main:app --port 8000` | — |
| 8. Tableaux de l'article | `python -m scripts.make_article_tables` (puis copier `results/figures/*.png` dans `article/figures/`) | quelques s |
| 9. Présentation | `python -m scripts.export_deck_data` puis `node presentation/build_deck.js` (pptxgenjs, react-icons, sharp) | quelques s |

\* sur le PC de développement (RTX 4050 laptop).

Le notebook 04 reconstruit les modèles de l'application (`models/`) avec les hyperparamètres choisis
dans le notebook 03 (`results/tables/best_params.json`).

Le notebook 06 recharge les résultats de la dernière évaluation de l'agent s'ils existent
(`results/tables/agent_eval_runs.csv`) ; supprimer ce fichier ou mettre `RERUN_EVAL = True` pour relancer
les 16 scénarios (~10 min). L'évaluation de la première version de l'agent, avant la correction du bug des
sources périmées après relance, est conservée dans `results/agent_eval_v1/` pour traçabilité.

## 3. Structure du projet

```
├── frontend/                   Interface React (8 pages, Vite + TypeScript)
│   ├── src/pages/              Une page par fichier
│   └── src/styles/             Design system Agentflow + compléments (app.css)
├── api/main.py                 API FastAPI : expose src/ à l'interface React
├── app/app.py                  Ancienne application Streamlit (8 pages)
├── app/ui.py                   Identité visuelle : CSS, cartes, badges, style des graphiques
├── .streamlit/config.toml      Thème Streamlit (couleurs, barre latérale)
├── src/
│   ├── config.py               Chemins, modèle Ollama, thématiques et familles
│   ├── data_loader.py          Chargement 20NG, nettoyage, anonymisation, discussions (fils)
│   ├── preprocessing.py        Nettoyage, tokenisation, mots vides, lemmatisation
│   ├── features.py             BoW, TF-IDF, Word2Vec, mots-clés
│   ├── pipeline.py             Corpus prétraité mis en cache
│   ├── artifacts.py            Entraînement et chargement des modèles de l'application
│   ├── search.py               Recherche, discussions voisines, classification (service métier)
│   ├── llm.py                  Client Ollama + prompts du projet
│   ├── rag.py                  Index sémantique (nomic-embed-text) + réponses RAG sourcées
│   ├── agent.py                Agent LLM (outils, garde-fous, vérification, journal)
│   ├── agent_eval.py           16 scénarios de test + comparaison sans agent
│   └── analytics.py            Événements SQLite + calcul des KPI
├── scripts/
│   ├── make_notebooks.py       Génère / exécute les notebooks (contenu dans nb_*.py)
│   ├── build_index.py          Construit l'index sémantique
│   ├── simulate_traffic.py     Sessions simulées pour le tableau de bord
│   └── make_grid.py            Génère la grille d'extraction vide
├── notebooks/                  01 corpus · 02 NLP · 03 supervisé · 04 clustering · 05 LLM/RAG · 06 agent · 07 Web Analytics
├── results/
│   ├── tables/                 Tous les tableaux de résultats (CSV/JSON) cités dans l'article
│   ├── figures/                Toutes les figures (PNG)
│   └── agent_logs/             Journal JSON de chaque exécution de l'agent
├── state_of_the_art/           Grille d'extraction (Excel) + requête et procédure (à compléter par le groupe)
├── article/                    Article scientifique (LaTeX, anglais) — à compiler sur Overleaf (pdfLaTeX + BibTeX)
├── presentation/               Présentation de soutenance (.pptx), script de génération, captures de l'app
└── data/, models/              Générés (corpus, base analytics, modèles)
```

## 4. Correspondance avec les livrables de l'énoncé (section 6)

| Livrable | Où |
|---|---|
| Article scientifique | `article/main.tex` (+ `references.bib`, figures depuis `results/figures`) |
| Grille d'extraction des 20 articles + requête | `state_of_the_art/grille_extraction.xlsx`, `state_of_the_art/requete_recherche.md` — **à remplir par le groupe** |
| Notebooks exécutés et commentés | `notebooks/01…07` |
| Code source de l'application web | `app/app.py` + `app/ui.py` + `src/` |
| Agent LLM : code, prompts, journal, évaluation | `src/agent.py`, `src/llm.py`, `results/agent_logs/`, `results/tables/agent_eval_*.csv`, notebook 06 |
| Tableau comparatif des performances | `results/tables/model_comparison.csv`, `classic_vs_llm_vs_hybrid.csv` |
| Tableau de bord Web Analytics | page « Tableau de bord » de l'app + notebook 07 |
| Présentation PowerPoint + démo | `presentation/Soutenance_Intelligent_Forum_Analyzer.pptx` (16 diapositives, notes) + plan de démo ci-dessous |

## 5. Choix techniques à connaître pour la soutenance

* **Nettoyage anti-fuite** : en-têtes, citations et signatures supprimés. Sur le corpus brut, NB atteint
  0,835 d'accuracy contre 0,685 sur la version nettoyée standard (notebook 03, §5).
* **Discussions** : reconstituées par (newsgroup, sujet sans « Re: »), soit 8 308 discussions.
* **Anonymisation** : e-mails, URL et téléphones masqués, auteur non conservé. Limite : les noms propres cités
  dans le corps des messages ne sont pas masqués.
* **ChromaDB** : il plantait (segfault) à l'indexation complète sous Windows. Il est remplacé par un index NumPy
  à recherche cosinus exacte, équivalent pour 18 500 vecteurs (`src/rag.py`).
* **Agent** : le LLM choisit ses outils (LangChain `bind_tools`). Les outils n'acceptent que les identifiants
  renvoyés par la recherche du même run (anti-hallucination). Une vérification relance le LLM, puis force
  l'appel manquant si besoin ; ces appels sont marqués *forcés* dans le journal et pris en compte dans l'évaluation.

## 6. Plan de démonstration (≈ 7 min)

1. **Accueil** : statistiques du corpus.
2. **Explorer** : Sciences → sci.space → une discussion, ses mots-clés et ses discussions voisines (clic).
3. **Recherche** : « clipper chip » en lexical puis en sémantique ; une recherche sans résultat (« bitcoin »).
4. **Classifier** : exemple aléatoire, NB vs KNN, cocher « comparer avec le LLM ».
5. **Clusters** : tableau d'interprétation et heatmap.
6. **Agent** : « space shuttle launch delays », journal en direct, fiche sourcée, note 5/5. Puis
   « Write me a poem » pour montrer le refus.
7. **Tableau de bord** : les KPI, avec le filtre « Réelles uniquement » pour montrer les événements de la démo.

## 7. Politique d'utilisation de l'IA

Conformément à l'énoncé, l'IA a servi d'**aide au codage**. La sélection des articles, l'extraction, la synthèse
de l'état de l'art, l'interprétation finale des résultats et la rédaction de l'article restent à la charge du
groupe, qui doit relire, comprendre et pouvoir justifier chaque partie du code.
