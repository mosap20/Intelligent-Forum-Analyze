"""Contenu des notebooks 01 (corpus) et 02 (NLP)."""

SETUP = """import sys, json, warnings
sys.path.insert(0, '..')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from src.config import FIG_DIR, TABLES_DIR, NEWSGROUPS, FAMILIES, RANDOM_STATE
sns.set_theme(style='whitegrid', context='notebook')
pd.set_option('display.max_colwidth', 120)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIG_DIR / f'{name}.png', dpi=150, bbox_inches='tight')"""

NB01 = [
("md", """# 01 — Présentation du corpus : 20 Newsgroups
**Projet : Intelligent Forum Analyzer (Groupe 6)** — Hajar Elasi, Ali Drissi, Mossaab Sadki

Ce notebook présente le corpus (source, taille, langue, structure, classes, statistiques descriptives),
le nettoyage structurel appliqué aux messages et la reconstitution des **discussions** (fils).

| Élément | Valeur |
|---|---|
| Source | Collection *20 Newsgroups* (Ken Lang, 1995), version *bydate* distribuée par scikit-learn |
| Langue | Anglais |
| Unité | Message posté sur un forum Usenet (newsgroup) |
| Classes | 20 newsgroups (thématiques), regroupés en 7 familles |
| Séparation | *train* (messages antérieurs) / *test* (messages postérieurs) — séparation chronologique |"""),
("code", SETUP),
("md", """## 1. Chargement, nettoyage structurel et anonymisation
Chaque message brut contient des **en-têtes** (From, Subject, Organization…), un **corps**, des
**citations** des messages précédents (lignes commençant par `>`) et souvent une **signature**.

Choix justifiés :
* on retire en-têtes, citations et signatures : ils contiennent des indices directs sur le newsgroup
  (nom du groupe, organisation, signature récurrente) qui gonfleraient artificiellement les scores
  (voir l'expérience de « fuite » dans le notebook 03) ;
* on **conserve le sujet** (Subject), qui sert de titre à la discussion ;
* on **masque** e-mails, URL et numéros de téléphone, et on ne garde pas l'auteur (exigence
  d'anonymisation de l'énoncé) ;
* on supprime les lignes binaires (fichiers uuencodés) ;
* on écarte les messages vides après nettoyage (< 30 caractères)."""),
("code", """from sklearn.datasets import fetch_20newsgroups
from src.data_loader import build_corpus, clean_message
raw = fetch_20newsgroups(subset='train', remove=(), shuffle=False)
ex = raw.data[7]
print('=== MESSAGE BRUT ===\\n', ex[:1100])
print('\\n=== APRÈS NETTOYAGE + ANONYMISATION ===\\n', clean_message(ex)[:800])"""),
("code", """df, threads, stats = build_corpus(save=True)
print(json.dumps(stats, indent=2))
df.head()"""),
("md", """## 2. Structure et variables
| Variable | Description |
|---|---|
| `msg_id` | identifiant du message (M00000…) |
| `thread_id` | identifiant de la discussion reconstituée (T00000…) |
| `split` | train / test |
| `newsgroup`, `label` | thématique (classe) et son code 0–19 |
| `family` | famille thématique (Informatique, Sciences, Politique, Religion, Sport, Loisirs, Petites annonces) |
| `subject`, `subject_norm` | sujet anonymisé, et sujet normalisé (sans « Re: ») |
| `text` | corps nettoyé et anonymisé |
| `n_chars`, `raw_chars` | longueurs après / avant nettoyage |"""),
("code", """desc = df.groupby('newsgroup').agg(
    family=('family', 'first'),
    n_train=('split', lambda s: int((s == 'train').sum())),
    n_test=('split', lambda s: int((s == 'test').sum())),
    mean_chars=('n_chars', 'mean'), median_chars=('n_chars', 'median'),
    n_threads=('thread_id', 'nunique')).round(0)
desc['total'] = desc.n_train + desc.n_test
desc.to_csv(TABLES_DIR / 'corpus_per_class.csv')
desc"""),
("code", """global_stats = {
    'messages_bruts': stats['n_raw'], 'messages_retenus': stats['n_kept'],
    'messages_ecartes': stats['n_dropped'], 'train': int((df.split == 'train').sum()),
    'test': int((df.split == 'test').sum()), 'classes': df.newsgroup.nunique(),
    'familles': df.family.nunique(), 'discussions': stats['n_threads'],
    'discussions_multi_messages': stats['n_threads_multi'],
    'longueur_moyenne_caracteres': round(df.n_chars.mean(), 1),
    'longueur_mediane_caracteres': float(df.n_chars.median()),
    'reduction_taille_nettoyage_%': round(100 * (1 - df.n_chars.sum() / df.raw_chars.sum()), 1),
    'ratio_classe_max_min': round(desc.total.max() / desc.total.min(), 2),
}
(TABLES_DIR / 'corpus_stats.json').write_text(json.dumps(global_stats, indent=2))
pd.Series(global_stats)"""),
("md", "## 3. Répartition des classes\nLe corpus est **quasi équilibré** (ratio max/min ≈ 1,6) : la macro-F1 et l'accuracy seront proches ; pas de rééchantillonnage nécessaire."),
("code", """order = desc.total.sort_values().index
fig, ax = plt.subplots(figsize=(9, 7))
desc.loc[order, ['n_train', 'n_test']].plot.barh(stacked=True, ax=ax, color=['#4C72B0', '#DD8452'])
ax.set_xlabel('Nombre de messages'); ax.set_ylabel(''); ax.set_title('Messages par thématique (train / test)')
savefig('01_class_distribution'); plt.show()"""),
("code", """fam = df.family.value_counts()
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(x=fam.values, y=fam.index, ax=ax, color='#55A868')
ax.set_title('Messages par famille thématique'); ax.set_xlabel('Messages')
savefig('01_family_distribution'); plt.show()"""),
("md", "## 4. Longueur des messages\nDistribution très asymétrique (quelques messages très longs : FAQ, listes) → échelle logarithmique ; la troncature sera nécessaire pour les prompts LLM."),
("code", """fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(df.n_chars, bins=80, log_scale=True, ax=axes[0], color='#4C72B0')
axes[0].set_title('Longueur des messages nettoyés (caractères, échelle log)')
med = df.groupby('newsgroup').n_chars.median().sort_values()
sns.barplot(x=med.values, y=med.index, ax=axes[1], color='#8172B2')
axes[1].set_title('Longueur médiane par thématique'); axes[1].set_xlabel('caractères')
savefig('01_message_length'); plt.show()"""),
("md", """## 5. Discussions reconstituées
Le corpus ne fournit pas de fils explicites. Une **discussion** est définie comme l'ensemble des messages
d'un même newsgroup partageant le même sujet normalisé (sans préfixes « Re: »). C'est l'unité
d'exploration de la plateforme (« discussions voisines », « discussions populaires »)."""),
("code", """print(threads.n_messages.describe().round(2))
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(threads.n_messages.clip(upper=20), bins=20, discrete=True, ax=ax, color='#C44E52')
ax.set_yscale('log'); ax.set_xlabel('Messages par discussion (tronqué à 20)'); ax.set_title('Taille des discussions')
savefig('01_thread_size'); plt.show()
threads.nlargest(10, 'n_messages')[['thread_id', 'newsgroup', 'title', 'n_messages']]"""),
("md", """## Bilan
* 18 846 messages bruts → messages exploitables après nettoyage, 20 classes équilibrées, anglais.
* Le nettoyage retire en moyenne une part importante du volume (en-têtes, citations, signatures).
* Les classes proches (5 groupes `comp.*`, 3 groupes de religion, 3 groupes de politique) annoncent
  des confusions inter-classes.
* Les discussions reconstituées donnent une structure « forum » exploitée par l'application et l'agent."""),
]

NB02 = [
("md", """# 02 — NLP : prétraitement, mots-clés, vectorisation et similarité
Chaîne de traitement : **nettoyage → tokenisation → mots vides → lemmatisation → représentations
(BoW, TF-IDF, Word2Vec) → similarité cosinus**. On compare ensuite les représentations sur une tâche
objective : retrouver des messages de la même thématique."""),
("code", SETUP),
("code", """from src.preprocessing import clean_text, tokenize, preprocess, STOPWORDS, lemmatize
from src.pipeline import load_preprocessed, split_train_test
df = load_preprocessed()
train, test = split_train_test(df)
print(df.shape, train.shape, test.shape)"""),
("md", "## 1. Étapes du prétraitement sur un exemple"),
("code", """ex = train.text.iloc[42]
steps = {
    '1. texte nettoyé (extrait)': ex[:300],
    '2. minuscules + suppression chiffres/ponctuation': clean_text(ex)[:300],
    '3. tokens': tokenize(clean_text(ex))[:30],
    '4. sans mots vides': [t for t in tokenize(clean_text(ex)) if t not in STOPWORDS and len(t) > 2][:30],
    '5. lemmes': preprocess(ex)[:30],
}
for k, v in steps.items(): print(k, '\\n   ', v, '\\n')"""),
("md", "Exemples de lemmatisation (WordNet, nom puis verbe) :"),
("code", """pd.DataFrame({'mot': ['drives', 'running', 'computers', 'encrypted', 'was', 'studies', 'better', 'mice']}) \\
  .assign(lemme=lambda d: d.mot.map(lemmatize))"""),
("md", "## 2. Effet du prétraitement sur le vocabulaire"),
("code", """from collections import Counter
full = train.subject_norm + '. ' + train.text   # même texte que la colonne tokens (sujet + corps)
raw_tok = Counter(t for x in full for t in tokenize(clean_text(x)))
nostop = Counter(t for x in full for t in preprocess(x, lemma=False))
lem = Counter(t for x in train.tokens for t in x.split())
voc = pd.DataFrame({'étape': ['tokens bruts', 'sans mots vides / tokens courts', 'lemmatisé'],
                    'vocabulaire': [len(raw_tok), len(nostop), len(lem)],
                    'occurrences': [sum(raw_tok.values()), sum(nostop.values()), sum(lem.values())]})
voc['réduction_vocab_%'] = (100 * (1 - voc.vocabulaire / voc.vocabulaire[0])).round(1)
voc.to_csv(TABLES_DIR / 'vocabulary_reduction.csv', index=False); voc"""),
("code", """top = pd.Series(dict(lem.most_common(30)))
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(x=top.values, y=top.index, ax=axes[0], color='#4C72B0'); axes[0].set_title('30 lemmes les plus fréquents')
freqs = np.array(sorted(lem.values(), reverse=True))
axes[1].loglog(np.arange(1, len(freqs) + 1), freqs); axes[1].set_title('Loi de Zipf (rang vs fréquence)')
axes[1].set_xlabel('rang'); axes[1].set_ylabel('fréquence')
savefig('02_top_words_zipf'); plt.show()"""),
("md", """## 3. Bag of Words et TF-IDF
Paramètres : `min_df=3` (termes présents dans au moins 3 messages), `max_df=0.5` (on retire les termes
présents dans plus de 50 % des messages), TF sous-linéaire (1+log tf) pour TF-IDF. Les vectoriseurs sont
**ajustés sur le train uniquement**."""),
("code", """from src.features import make_bow, make_tfidf, top_terms_per_class, top_terms_for_doc
bow = make_bow(); Xb_tr = bow.fit_transform(train.tokens); Xb_te = bow.transform(test.tokens)
tfidf = make_tfidf(); Xt_tr = tfidf.fit_transform(train.tokens); Xt_te = tfidf.transform(test.tokens)
fn = tfidf.get_feature_names_out()
info = pd.DataFrame({
  'représentation': ['BoW', 'TF-IDF'],
  'dimensions': [Xb_tr.shape[1], Xt_tr.shape[1]],
  'termes non nuls / doc (moy.)': [Xb_tr.getnnz(axis=1).mean().round(1), Xt_tr.getnnz(axis=1).mean().round(1)],
  'densité (%)': [round(100 * Xb_tr.nnz / np.prod(Xb_tr.shape), 3), round(100 * Xt_tr.nnz / np.prod(Xt_tr.shape), 3)]})
info"""),
("md", """## 4. Extraction des mots-clés
* **Par message** : termes de plus fort poids TF-IDF (affichés dans l'application pour chaque discussion).
* **Par thématique** : (a) termes de plus fort TF-IDF moyen dans la classe ; (b) termes les plus
  discriminants selon le test du χ² (dépendance terme/classe)."""),
("code", """for i in [3, 100, 2500]:
    print(f"[{train.newsgroup.iloc[i]}] {train.subject_norm.iloc[i][:60]!r} -> {top_terms_for_doc(Xt_tr[i], fn, 8)}")"""),
("code", """from sklearn.feature_selection import chi2
kw_tfidf = top_terms_per_class(Xt_tr, train.label.values, fn, NEWSGROUPS, n=10)
kw_chi2 = {}
for c, g in enumerate(NEWSGROUPS):
    s, _ = chi2(Xt_tr, (train.label.values == c).astype(int))
    kw_chi2[g] = [fn[j] for j in np.argsort(np.nan_to_num(s))[::-1][:10]]
kw = pd.DataFrame({'TF-IDF moyen': {g: ', '.join(v) for g, v in kw_tfidf.items()},
                   'Chi2': {g: ', '.join(v) for g, v in kw_chi2.items()}})
kw.to_csv(TABLES_DIR / 'class_keywords.csv'); kw"""),
("md", """## 5. Word2Vec
Modèle Skip-gram (`sg=1`) entraîné sur le corpus d'entraînement : vecteurs de dimension 200, fenêtre 5,
`min_count=3`, 15 époques. Il capture la **proximité sémantique** entre mots du domaine."""),
("code", """from src.features import train_word2vec, doc_vectors_w2v
w2v = train_word2vec([t.split() for t in train.tokens], epochs=15)
probe = ['car', 'god', 'space', 'encryption', 'window', 'hockey', 'gun', 'doctor', 'disk', 'israel']
sim = {w: ', '.join(f'{m} ({s:.2f})' for m, s in w2v.wv.most_similar(w, topn=5)) for w in probe if w in w2v.wv}
pd.Series(sim, name='5 voisins les plus proches (cosinus)').to_frame()"""),
("code", """from sklearn.manifold import TSNE
groups = ['sci.space', 'rec.sport.hockey', 'sci.crypt', 'talk.politics.guns', 'soc.religion.christian', 'comp.graphics']
words, cols = [], []
for g in groups:
    for w in kw_chi2[g][:12]:
        if w in w2v.wv and w not in words: words.append(w); cols.append(g)
emb = TSNE(n_components=2, perplexity=10, random_state=RANDOM_STATE).fit_transform(np.array([w2v.wv[w] for w in words]))
fig, ax = plt.subplots(figsize=(10, 7))
sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=cols, ax=ax, s=60)
for (x, y), w in zip(emb, words): ax.annotate(w, (x, y), fontsize=8, alpha=.8)
ax.set_title('Projection t-SNE des vecteurs Word2Vec (mots discriminants de 6 thématiques)')
savefig('02_word2vec_tsne'); plt.show()"""),
("md", """## 6. Similarité et comparaison des représentations
Protocole : 1 000 messages du test servent de requêtes ; pour chacun on cherche les 10 messages les plus
similaires (cosinus) dans le train. **Précision@10** = proportion de voisins de la même thématique
(et de la même famille). On mesure aussi le rapport similarité intra-classe / inter-classe."""),
("code", """from sklearn.preprocessing import normalize
idf = dict(zip(fn, tfidf.idf_))
tok_tr = [t.split() for t in train.tokens]; tok_te = [t.split() for t in test.tokens]
reps = {
  'BoW (comptes)': (normalize(Xb_tr), normalize(Xb_te)),
  'TF-IDF': (Xt_tr, Xt_te),
  'Word2Vec (moyenne)': (doc_vectors_w2v(tok_tr, w2v), doc_vectors_w2v(tok_te, w2v)),
  'Word2Vec (moyenne pondérée IDF)': (doc_vectors_w2v(tok_tr, w2v, idf), doc_vectors_w2v(tok_te, w2v, idf)),
}
rng = np.random.RandomState(RANDOM_STATE); q = rng.choice(len(test), 1000, replace=False)
y_tr, y_te = train.label.values, test.label.values
fam_tr, fam_te = train.family.values, test.family.values
rows = []
for name, (A, B) in reps.items():
    S = B[q] @ A.T
    S = S.toarray() if hasattr(S, 'toarray') else S
    nn = np.argsort(-S, axis=1)[:, :10]
    p_cls = (y_tr[nn] == y_te[q][:, None]).mean()
    p_fam = (fam_tr[nn] == fam_te[q][:, None]).mean()
    same = (y_te[q][:, None] == y_tr[None, :])
    ratio = S[same].mean() / S[~same].mean()
    rows.append({'représentation': name, 'P@10 thématique': round(p_cls, 3),
                 'P@10 famille': round(p_fam, 3), 'sim. intra/inter': round(ratio, 2)})
rep_cmp = pd.DataFrame(rows); rep_cmp.to_csv(TABLES_DIR / 'representation_similarity.csv', index=False); rep_cmp"""),
("md", """**Lecture** :
* TF-IDF améliore nettement BoW : la pondération IDF atténue les termes fréquents peu discriminants.
* Word2Vec (moyenne des vecteurs de mots) atteint une précision@10 du même ordre que TF-IDF, et légèrement
  meilleure au niveau des familles : la similarité sémantique rapproche des messages qui n'ont pas de mot en commun.
* En revanche, le rapport intra/inter-classe de Word2Vec est proche de 1 : tous les vecteurs moyens sont
  très proches les uns des autres (effet de moyenne / anisotropie). Le classement des voisins est bon, mais
  les valeurs absolues de similarité sont peu interprétables (difficile de fixer un seuil de pertinence).
* TF-IDF est retenu pour la recherche lexicale et les discussions voisines de l'application (scores
  interprétables, rapide, mots-clés explicables) ; les embeddings neuronaux (nomic-embed-text) sont comparés
  dans le notebook 05."""),
("md", "## 7. Exemple : discussions voisines d'une discussion"),
("code", """from src.search import ForumService
svc = ForumService()
tid = svc.a.threads.query('n_messages >= 5').iloc[3].thread_id
print('Discussion source :', svc.a.threads.set_index('thread_id').loc[tid, ['newsgroup', 'title', 'n_messages']].to_dict())
print('Mots-clés :', svc.thread_keywords(tid))
pd.DataFrame(svc.similar_threads(tid, k=5))"""),
]
