# État de l'art : mode d'emploi (étapes 1 à 4 de l'énoncé)

> **À faire par le groupe.** L'énoncé (section 6, « Originalité et collaboration ») précise que la sélection
> des articles, l'extraction des informations et la rédaction de la synthèse sont **des travaux du groupe**.
> Ce dossier fournit seulement les outils : une requête de départ, une grille vide et la procédure.
> Aucun article n'est pré-rempli, pour ne pas risquer des références inventées.

## Étape 1 : mots-clés (4 axes) et requête

Le détail des axes et des synonymes est dans l'onglet *Mots-clés et requête* de `grille_extraction.xlsx`.

**Requête large (Scopus : champ TITLE-ABS-KEY ; IEEE Xplore / ScienceDirect : recherche avancée) :**
```
("20 Newsgroups" OR "20newsgroups" OR "newsgroup*" OR "online forum*" OR "discussion thread*"
   OR "online discussion*")
AND ("text classification" OR "document classification" OR "topic model*" OR "topic discovery"
   OR "document clustering" OR "text clustering" OR "summari*")
AND ("naive Bayes" OR "k-nearest" OR "KNN" OR "k-means" OR "TF-IDF" OR "word2vec"
   OR "large language model*" OR "LLM" OR "retrieval-augmented")
```

**Requêtes ciblées (pour atteindre 20 articles pertinents) :**
1. `("20 Newsgroups") AND ("text classification" OR "clustering")` : travaux sur le même corpus, utiles pour comparer vos scores.
2. `("large language model*" OR "LLM") AND ("text classification" OR "zero-shot classification") AND ("naive Bayes" OR "TF-IDF" OR "traditional")` : comparaison classique vs LLM.
3. `("topic model*" OR "document clustering") AND ("k-means" OR "hierarchical") AND ("TF-IDF" OR "embedding*")`
4. `("thread summari*" OR "discussion summari*" OR "forum summari*") AND ("LLM" OR "transformer")`
5. `("LLM agent*" OR "tool-augmented" OR "retrieval-augmented generation") AND ("document*" OR "text mining")`

Exemple de clause NOT si le bruit est trop fort : `NOT ("image" OR "speech" OR "medical imaging")`.

**Filtres :** articles de revue (pas de conférences), 2022–2026 (élargir à 2017–2026 si nécessaire), anglais.

## Étape 2 : collecte et vérification du quartile
1. Lancer chaque requête dans au moins 2 bases (Scopus ou Web of Science, plus IEEE Xplore, ScienceDirect ou SpringerLink).
2. Noter dans l'onglet *Journal de sélection* : requête exacte, date, nombre de résultats, nombre écartés avec motif (hors sujet, conférence, revue Q4 ou non classée, doublon, avant 2017…).
3. Vérifier le quartile de **chaque revue** sur https://www.scimagojr.com (catégorie la plus pertinente, année de publication ou la plus récente). Ne retenir que Q1, Q2 et Q3.
4. Importer les références dans **Zotero**, puis exporter en BibTeX vers `article/references.bib`.

## Étape 3 : extraction
Remplir une ligne par article dans l'onglet *Grille d'extraction* : objectif, corpus, algorithmes,
résultats (métrique = valeur **pour chaque algorithme**), innovation, limitations, plus une colonne
« lien avec notre projet ».

## Étape 4 : synthèse
Organisation conseillée **par catégories** :
(a) approches classiques (NB, KNN, SVM, TF-IDF) ; (b) clustering et modélisation de sujets ;
(c) LLM (classification zero/few-shot, résumé, RAG, agents).
Traiter dans chaque catégorie les 6 variables, construire le **tableau comparatif des 20 articles**
(il peut être généré depuis la grille), puis conclure sur les **lacunes**.

Exemples de lacunes à vérifier dans vos lectures (ne les écrivez que si la littérature les confirme) :
- peu de travaux intègrent classification, clustering, LLM et analytics d'usage dans une même plateforme ;
- les évaluations des agents LLM (choix des outils, garde-fous) sur des tâches d'exploration documentaire restent rares ;
- les comparaisons classique vs LLM sur 20 Newsgroups utilisent souvent des versions non nettoyées (fuite par les en-têtes).
