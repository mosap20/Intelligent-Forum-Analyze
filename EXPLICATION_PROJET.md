# Intelligent Forum Analyzer — Explication du projet

Groupe 6 · Hajar Elasi, Ali Drissi, Mossaab Sadki · IRSI 3 · NLP & Web Analytics · FST Marrakech

Ce document explique ce qui a été fait, dans l'ordre où les données le traversent. L'idée générale est
**une seule chaîne où chaque brique sert à la suivante**. Le classifieur du chapitre 2 devient un outil
de l'agent du chapitre 3, et l'agent alimente les statistiques du chapitre 4.

---

## 1. Les données : 20 Newsgroups

**Ce qu'on a fait :** on a chargé les 18 846 messages de forums Usenet des années 1990, répartis en
20 thématiques (sci.space, rec.sport.hockey, talk.politics.guns…). On les a regroupées en 7 familles
(Informatique, Sport, Sciences, Politique, Religion, Loisirs, Petites annonces).

**Nettoyage** ([src/data_loader.py](src/data_loader.py)) :

- **Retrait des en-têtes, des citations (« > ») et des signatures.** C'est le point le plus important.
  Les en-têtes contiennent directement le nom du groupe. Sans ce nettoyage, un modèle obtient 0,835
  d'accuracy en « trichant » ; avec, il tombe à 0,685. Beaucoup de scores publiés sur ce corpus mesurent
  en fait ces métadonnées.
- **Anonymisation :** les e-mails, URL et numéros de téléphone sont masqués.
- **Suppression des messages vides** (moins de 30 caractères) : il en reste 18 553.
- **Reconstitution des discussions** en regroupant les messages qui ont le même sujet (sans le « Re: »).
  On obtient 8 308 discussions. C'est indispensable pour un « forum analyzer » : on raisonne en fils de
  discussion, pas seulement en messages isolés.

Le découpage train/test d'origine est conservé : 11 146 / 7 407 messages.

→ Notebook [01_corpus_presentation](notebooks/01_corpus_presentation.ipynb)

---

## 2. Chapitre 01 — NLP : prétraitement et représentation du texte

**Prétraitement** ([src/preprocessing.py](src/preprocessing.py)) :

- mise en minuscules et tokenisation ;
- retrait des mots vides, y compris ceux propres aux forums (« article », « writes »…) ;
- **lemmatisation** : *launches → launch*, *running → run*. Elle réduit le vocabulaire de 19 %
  (63 000 → 51 000 mots distincts).

**Trois façons de transformer un texte en vecteur** ([src/features.py](src/features.py)) :

| Représentation | Principe | Résultat |
|---|---|---|
| **BoW** | on compte les mots | la plus faible |
| **TF-IDF** | on pondère : un mot fréquent partout (« good ») compte peu, un mot rare et spécifique (« clipper ») compte beaucoup | meilleure pour la recherche |
| **Word2Vec** | chaque mot devient un vecteur de 200 dimensions appris sur le corpus ; des mots proches (« car », « auto ») ont des vecteurs proches | aussi bonne pour trouver des voisins, mais toutes ses similarités se ressemblent, donc il est difficile de fixer un seuil |

**Comment on les a comparées :** pour 1 000 messages, on prend les 10 plus proches voisins et on regarde
combien sont de la même thématique (P@10). On a aussi fait de l'extraction de mots-clés par TF-IDF. Ils
sont affichés dans l'application pour chaque discussion.

→ Notebook [02_nlp_preprocessing_vectorization](notebooks/02_nlp_preprocessing_vectorization.ipynb)

---

## 3. Chapitre 02 — Text Mining

### 3.1 Classification supervisée (le modèle apprend à partir d'exemples étiquetés)

- **Naïve Bayes :** il calcule la probabilité de chaque thématique à partir des mots du message.
- **KNN :** il regarde les k messages les plus proches et prend la thématique majoritaire.

Les réglages (α pour NB, k pour KNN) ont été choisis par **validation croisée** sur le train uniquement,
pour ne jamais « regarder » le test.

| Modèle | Accuracy | Temps de prédiction du test |
|---|---|---|
| **NB + TF-IDF** | **0,781** | 0,01 s |
| KNN + TF-IDF | 0,758 | 2,47 s |

**NB gagne sur les deux plans.** Les erreurs restantes concernent des sujets vraiment proches : politique
générale vs armes, religion vs christianisme.

**Expérience supplémentaire :** on a vérifié que le sujet du message aide vraiment, même pour des
discussions jamais vues à l'entraînement (0,725 → 0,768). Ce contrôle était nécessaire parce que 31,5 % des
messages de test appartiennent à une discussion déjà présente dans le train.

→ Notebook [03_supervised_classification](notebooks/03_supervised_classification.ipynb)

### 3.2 Clustering (non supervisé : sans utiliser les étiquettes)

- **K-means :** il regroupe les messages en k groupes. On a testé k de 5 à 30, et k = 20 donne le
  meilleur accord avec les vraies thématiques (ARI 0,39 avec Word2Vec).
- **CAH (classification hiérarchique) :** elle construit un arbre de regroupements (dendrogramme). La
  variante Ward est la meilleure, mais reste sous K-means. Les variantes « lien simple » et « moyen »
  produisent un énorme groupe : c'est l'effet de chaîne.
- **Découverte intéressante :** un cluster isole l'**affaire de Waco** (fbi, batf, koresh), un sujet qui
  n'existe pas dans les 20 étiquettes. C'est exactement l'intérêt du clustering : trouver des sujets cachés.

→ Notebook [04_clustering_topic_discovery](notebooks/04_clustering_topic_discovery.ipynb)

---

## 4. Chapitre 03 — LLM et agent

Tout tourne **en local** avec **Ollama**. Aucune donnée ne part sur Internet. On utilise deux modèles :

- **Qwen2.5-3B**, le modèle de langage ;
- **nomic-embed-text**, pour la recherche sémantique.

### 4.1 Prompt engineering ([src/llm.py](src/llm.py))

On a demandé au LLM de classer 200 messages de quatre façons :

| Méthode | Accuracy |
|---|---|
| Zero-shot (juste la liste des labels) | 0,36 |
| + description de chaque label | 0,40 |
| Few-shot (un exemple par thème) | 0,23, pire : le prompt est trop long pour un petit modèle |
| **Hybride** (NB propose 3 choix, le LLM choisit) | 0,58 |
| NB seul, pour comparaison | 0,77 |

**Conclusion honnête :** un petit LLM ne remplace pas un classifieur entraîné. Il est utile pour résumer
et expliquer.

**Température :** à T = 0, les résumés sont stables et fidèles au sujet. Plus T monte, plus ils varient
et s'éloignent du sujet. On a donc retenu T = 0.

### 4.2 RAG ([src/rag.py](src/rag.py))

Fonctionnement : on transforme tous les messages en vecteurs sémantiques. Pour une question, on retrouve
les 5 messages les plus proches et on demande au LLM de répondre **uniquement à partir d'eux**, en citant
leurs identifiants.

- Sans RAG, la réponse est plausible mais invérifiable.
- Avec RAG, les sources sont toujours du bon sujet et aucun identifiant n'est inventé.

### 4.3 L'agent ([src/agent.py](src/agent.py)) : la pièce centrale

Pour un sujet (ex. « clipper chip encryption »), l'agent procède en étapes :

1. **Garde-fous.** Une règle refuse les demandes de données personnelles, et le LLM vérifie que la demande
   concerne bien le forum. Il refuse par exemple un poème ou la météo.
2. **Planification.** Le LLM écrit son plan.
3. **Action.** Le LLM choisit lui-même parmi 5 outils construits dans le projet : recherche de messages,
   classification (le NB du chapitre 2), résumé, discussions similaires, statistiques d'une thématique.
4. **Vérification.** Le code contrôle que les outils ont bien produit leurs résultats et que les
   identifiants utilisés ont vraiment été retrouvés : le petit modèle a tendance à en inventer. Sinon, il
   relance le LLM, puis force l'appel si nécessaire. Ces appels forcés sont marqués comme tels.
5. **Réponse.** On obtient une fiche avec la thématique, le résumé, les points clés, les sources et les
   discussions voisines.

Chaque étape est enregistrée dans un journal JSON (`results/agent_logs/`).

**Évaluation sur 16 scénarios** ([src/agent_eval.py](src/agent_eval.py)) : 13 sujets normaux et 3 demandes
à refuser.

| | Agent | Même LLM sans outils |
|---|---|---|
| Scénarios réussis | **15/16** | 0/16 |
| Bonne thématique | 92 % | 31 % |
| Sources vérifiables | 5 par réponse | 0 |
| Refus corrects | 3/3 | 0/3 |
| Temps moyen | 31 s | 4 s |

**Limite à connaître :** seuls 47 % des appels d'outils décidés par le modèle sont valides. C'est la
couche de vérification qui rend l'agent fiable.

**Bug corrigé pendant l'évaluation :** quand l'agent ne faisait sa recherche qu'au moment de vérifier sa
réponse, il répondait sans aucune source. Après correction, l'évaluation a été relancée entièrement
(14 → 15 scénarios réussis). La première évaluation est conservée dans `results/agent_eval_v1/`.

→ Notebooks [05_llm_prompting_rag](notebooks/05_llm_prompting_rag.ipynb) et
[06_agent_evaluation](notebooks/06_agent_evaluation.ipynb)

---

## 5. Chapitre 04 — Web Analytics

**Ce qu'on enregistre** ([src/analytics.py](src/analytics.py)) : chaque action dans l'application crée un
**événement anonyme** dans une base SQLite (page vue, recherche, clic, discussion lue, lancement de
l'agent, note…). Ni auteur ni adresse IP ne sont stockés.

**Les indicateurs demandés par l'énoncé** sont calculés à partir de ces événements :

- thématiques consultées ;
- recherches fréquentes et recherches sans résultat ;
- discussions populaires ;
- taux d'interaction ;
- en plus : CTR, entonnoir de navigation, taux de rebond, note de l'agent.

| Indicateur | Valeur |
|---|---|
| Taux d'interaction | 78,8 % |
| CTR des recherches | 61,7 % |
| CTR des discussions voisines | 22,0 % |
| Recherches sans résultat | 3,4 % |
| Note moyenne de l'agent | 3,92 / 5 |
| Taux de rebond | 16,5 % |

**Point important pour la soutenance :** l'application n'a pas eu de vrais utilisateurs. On a donc
**simulé 400 sessions sur 30 jours** ([scripts/simulate_traffic.py](scripts/simulate_traffic.py)) qui
utilisent le vrai moteur de recherche, plus 5 vraies sessions de test. Ces chiffres valident la chaîne de
calcul, pas un comportement réel. C'est dit clairement dans l'article et la présentation.

→ Notebook [07_web_analytics](notebooks/07_web_analytics.ipynb)

---

## 6. L'application web ([app/app.py](app/app.py))

Une application **Streamlit** de 8 pages, lancée avec `streamlit run app/app.py` (logique dans [app/app.py](app/app.py), design dans [app/ui.py](app/ui.py) et [.streamlit/config.toml](.streamlit/config.toml) : barre latérale sombre, titres en serif, cartes blanches, couleurs par famille de thématiques) :

| Page | Rôle |
|---|---|
| Accueil | présentation et chiffres du corpus |
| Explorer | parcourir famille → thématique → discussion, avec mots-clés et discussions voisines |
| Recherche | recherche lexicale (TF-IDF) ou sémantique |
| Classifier | coller un texte et voir la prédiction de NB, KNN et, en option, du LLM |
| Clusters | les sujets découverts par K-means |
| Assistant RAG | questions sur le forum, avec sources |
| Agent | journal des étapes en direct, puis la fiche finale |
| Tableau de bord | les KPI Web Analytics, filtrables (réel / simulé, période) |

---

## 7. Les livrables

| Livrable | Où | Statut |
|---|---|---|
| Notebooks 01 à 07 exécutés et commentés | [notebooks/](notebooks/) | ✅ |
| Code de l'application | [app/app.py](app/app.py) + [app/ui.py](app/ui.py) + [src/](src/) | ✅ |
| Agent : code, prompts, journaux, évaluation | [src/agent.py](src/agent.py), [src/llm.py](src/llm.py), `results/agent_logs/`, `results/tables/agent_eval_*.csv` | ✅ |
| Tableaux comparatifs et figures | `results/tables/`, `results/figures/` | ✅ |
| Tableau de bord Web Analytics | page « Tableau de bord » + notebook 07 | ✅ |
| Article en anglais | [article/main.tex](article/main.tex) | ✅ sauf l'état de l'art |
| Présentation | [presentation/Soutenance_Intelligent_Forum_Analyzer.pptx](presentation/Soutenance_Intelligent_Forum_Analyzer.pptx) | ✅ sauf la diapositive 5 |
| Grille d'extraction des 20 articles | [state_of_the_art/grille_extraction.xlsx](state_of_the_art/grille_extraction.xlsx) | ⚠️ modèle vide, **à remplir par le groupe** |

L'énoncé impose que l'état de l'art (choix des articles, extraction, synthèse) soit fait par le groupe.
C'est pour ça qu'il n'a pas été rédigé : l'article contient des encadrés jaunes « TODO (group) » à
compléter, ainsi que la section « Comparison with the literature ». L'article doit être compilé sur
Overleaf (pdfLaTeX + BibTeX), en vérifiant qu'il fait entre 6 et 12 pages.

---

## 8. Le message à retenir pour la soutenance

> Les modèles classiques (Naïve Bayes) restent les plus précis et les moins coûteux pour classer. Le LLM
> devient vraiment utile quand on le guide avec ces modèles sous forme d'outils et qu'on vérifie ce qu'il
> fait.

Pour l'ordre d'exécution complet, le plan de démonstration et les choix techniques, voir le
[README](README.md).
