"""Contenu des notebooks 03 (classification supervisée) et 04 (clustering)."""
from scripts.nb_01_02 import SETUP

NB03 = [
("md", """# 03 — Text Mining supervisé : classification automatique des discussions
Modèles enseignés : **Naïve Bayes** et **K plus proches voisins (KNN)**, croisés avec trois
représentations (BoW, TF-IDF, Word2Vec). Protocole :
1. séparation **train / test chronologique** fournie par le corpus (11 146 / 7 407 messages) ;
2. réglage des hyperparamètres par **validation croisée stratifiée à 5 plis** sur le train (critère : F1 macro) ;
3. évaluation finale **une seule fois** sur le test : accuracy, précision, rappel, F1 (macro) et matrices de confusion."""),
("code", SETUP),
("code", """import time
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)
from sklearn.preprocessing import normalize
from src.pipeline import load_preprocessed, split_train_test
from src.features import make_bow, make_tfidf, train_word2vec, doc_vectors_w2v
df = load_preprocessed(); train, test = split_train_test(df)
y_tr, y_te = train.label.values, test.label.values
bow = make_bow(); Xb_tr = bow.fit_transform(train.tokens); Xb_te = bow.transform(test.tokens)
tfidf = make_tfidf(); Xt_tr = tfidf.fit_transform(train.tokens); Xt_te = tfidf.transform(test.tokens)
w2v = train_word2vec([t.split() for t in train.tokens], epochs=15)
idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))
Xw_tr = doc_vectors_w2v([t.split() for t in train.tokens], w2v, idf)
Xw_te = doc_vectors_w2v([t.split() for t in test.tokens], w2v, idf)
cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
print(Xb_tr.shape, Xt_tr.shape, Xw_tr.shape)"""),
("md", "## 1. Réglage des hyperparamètres (validation croisée 5 plis)"),
("code", """configs = {
  'NB multinomial + BoW':  (MultinomialNB(), {'alpha': [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]}, Xb_tr, Xb_te),
  'NB multinomial + TF-IDF': (MultinomialNB(), {'alpha': [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]}, Xt_tr, Xt_te),
  'NB gaussien + Word2Vec': (GaussianNB(), {'var_smoothing': [1e-9, 1e-6, 1e-3, 1e-2]}, Xw_tr, Xw_te),
  'KNN + BoW': (KNeighborsClassifier(metric='cosine', algorithm='brute', weights='distance'),
                {'n_neighbors': [1, 5, 10, 25, 50]}, Xb_tr, Xb_te),
  'KNN + TF-IDF': (KNeighborsClassifier(metric='cosine', algorithm='brute', weights='distance'),
                   {'n_neighbors': [1, 3, 5, 10, 15, 25, 50]}, Xt_tr, Xt_te),
  'KNN + Word2Vec': (KNeighborsClassifier(metric='cosine', algorithm='brute', weights='distance'),
                     {'n_neighbors': [1, 5, 10, 25, 50]}, Xw_tr, Xw_te),
}
cv_results, best = {}, {}
for name, (est, grid, Xtr, _) in configs.items():
    gs = GridSearchCV(est, grid, scoring='f1_macro', cv=cv, n_jobs=-1).fit(Xtr, y_tr)
    best[name] = gs
    p = list(grid)[0]
    cv_results[name] = pd.Series(gs.cv_results_['mean_test_score'], index=gs.cv_results_[f'param_{p}'].data)
    print(f'{name:28s} meilleur {gs.best_params_}  F1-macro CV = {gs.best_score_:.3f}')"""),
("code", """fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for name in ['NB multinomial + BoW', 'NB multinomial + TF-IDF']:
    cv_results[name].plot(ax=axes[0], marker='o', logx=True, label=name)
axes[0].set_xlabel('alpha (lissage de Laplace/Lidstone)'); axes[0].set_ylabel('F1 macro (CV)'); axes[0].legend(); axes[0].set_title('Naïve Bayes')
for name in ['KNN + BoW', 'KNN + TF-IDF', 'KNN + Word2Vec']:
    cv_results[name].plot(ax=axes[1], marker='o', label=name)
axes[1].set_xlabel('k (nombre de voisins)'); axes[1].set_title('KNN (distance cosinus, pondération par la distance)'); axes[1].legend()
savefig('03_hyperparameters'); plt.show()"""),
("md", "## 2. Évaluation sur le jeu de test"),
("code", """rows, preds = [], {}
for name, gs in best.items():
    Xtr, Xte = configs[name][2], configs[name][3]
    model = gs.best_estimator_
    t0 = time.time(); model.fit(Xtr, y_tr); t_fit = time.time() - t0
    t0 = time.time(); yp = model.predict(Xte); t_pred = time.time() - t0
    preds[name] = yp
    p, r, f, _ = precision_recall_fscore_support(y_te, yp, average='macro', zero_division=0)
    rows.append({'modèle': name, 'hyperparamètre': gs.best_params_, 'accuracy': accuracy_score(y_te, yp),
                 'précision (macro)': p, 'rappel (macro)': r, 'F1 (macro)': f,
                 'apprentissage (s)': t_fit, 'prédiction (s)': t_pred})
results = pd.DataFrame(rows).round(3).sort_values('F1 (macro)', ascending=False)
results.to_csv(TABLES_DIR / 'model_comparison.csv', index=False)
results"""),
("code", """fig, ax = plt.subplots(figsize=(10, 4))
results.set_index('modèle')[['accuracy', 'précision (macro)', 'rappel (macro)', 'F1 (macro)']].plot.bar(ax=ax, rot=20)
ax.set_ylim(0, 1); ax.set_title('Comparaison des modèles supervisés (jeu de test)'); ax.legend(loc='lower right')
savefig('03_model_comparison'); plt.show()"""),
("md", "## 3. Matrices de confusion des meilleurs modèles NB et KNN"),
("code", """best_nb = results[results.modèle.str.startswith('NB')].iloc[0].modèle
best_knn = results[results.modèle.str.startswith('KNN')].iloc[0].modèle
short = [g.replace('comp.', 'c.').replace('rec.', 'r.').replace('sci.', 's.').replace('talk.', 't.')
          .replace('soc.religion.', 'soc.rel.').replace('.ms-windows', '.mswin') for g in NEWSGROUPS]
fig, axes = plt.subplots(1, 2, figsize=(22, 9))
for ax, name in zip(axes, [best_nb, best_knn]):
    cm = confusion_matrix(y_te, preds[name], normalize='true')
    sns.heatmap(cm, ax=ax, cmap='Blues', xticklabels=short, yticklabels=short, vmin=0, vmax=1, cbar=False,
                annot=np.where(cm >= 0.05, np.round(cm * 100).astype(int), 0), fmt='d',
                annot_kws={'size': 7})
    ax.set_title(f'{name} — matrice de confusion normalisée (%)'); ax.set_xlabel('prédit'); ax.set_ylabel('réel')
savefig('03_confusion_matrices'); plt.show()"""),
("code", """rep = pd.DataFrame(classification_report(y_te, preds[best_nb], target_names=NEWSGROUPS, output_dict=True)).T
rep_knn = pd.DataFrame(classification_report(y_te, preds[best_knn], target_names=NEWSGROUPS, output_dict=True)).T
per_class = pd.DataFrame({f'F1 {best_nb}': rep['f1-score'], f'F1 {best_knn}': rep_knn['f1-score']}).loc[NEWSGROUPS].round(3)
per_class.to_csv(TABLES_DIR / 'per_class_f1.csv'); per_class.sort_values(per_class.columns[0])"""),
("code", """cm = confusion_matrix(y_te, preds[best_nb])
np.fill_diagonal(cm, 0)
pairs = [(NEWSGROUPS[i], NEWSGROUPS[j], cm[i, j]) for i in range(20) for j in range(20) if cm[i, j] > 0]
conf = pd.DataFrame(sorted(pairs, key=lambda x: -x[2])[:10], columns=['réel', 'prédit', 'erreurs'])
conf.to_csv(TABLES_DIR / 'top_confusions.csv', index=False); conf"""),
("md", """## 4. Effet de la taille d'apprentissage
NB et KNN sur TF-IDF, entraînés sur 10 %, 25 %, 50 % et 100 % du train."""),
("code", """a_nb = best['NB multinomial + TF-IDF'].best_params_['alpha']
k_knn = best['KNN + TF-IDF'].best_params_['n_neighbors']
rows = []
for frac in [0.1, 0.25, 0.5, 1.0]:
    idx = np.random.RandomState(0).choice(len(y_tr), int(frac * len(y_tr)), replace=False)
    for name, m in [('NB + TF-IDF', MultinomialNB(alpha=a_nb)),
                    ('KNN + TF-IDF', KNeighborsClassifier(k_knn, metric='cosine', algorithm='brute', weights='distance'))]:
        m.fit(Xt_tr[idx], y_tr[idx])
        rows.append({'fraction': frac, 'modèle': name, 'F1 (macro)': precision_recall_fscore_support(y_te, m.predict(Xt_te), average='macro')[2]})
lc = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(7, 4)); sns.lineplot(data=lc, x='fraction', y='F1 (macro)', hue='modèle', marker='o', ax=ax)
ax.set_title("Courbe d'apprentissage"); savefig('03_learning_curve'); plt.show()
lc.pivot(index='fraction', columns='modèle', values='F1 (macro)').round(3)"""),
("md", """## 5. Expérience de contrôle : la fuite d'information par les en-têtes
On ré-entraîne NB + TF-IDF sur les messages **bruts** (en-têtes, citations, signatures conservés) pour
mesurer l'optimisme qu'aurait introduit un nettoyage insuffisant."""),
("code", """from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
leak = {}
for label, remove in [('brut (en-têtes + citations + signatures)', ()), ('nettoyé (sans en-têtes/citations/signatures)', ('headers', 'footers', 'quotes'))]:
    tr = fetch_20newsgroups(subset='train', remove=remove); te = fetch_20newsgroups(subset='test', remove=remove)
    v = TfidfVectorizer(sublinear_tf=True, min_df=3, max_df=0.5, stop_words='english')
    m = MultinomialNB(alpha=0.01).fit(v.fit_transform(tr.data), tr.target)
    yp = m.predict(v.transform(te.data))
    leak[label] = {'accuracy': accuracy_score(te.target, yp), 'F1 (macro)': precision_recall_fscore_support(te.target, yp, average='macro')[2]}
leak = pd.DataFrame(leak).T.round(3); leak.to_csv(TABLES_DIR / 'leakage_experiment.csv'); leak"""),
("md", """## 6. Ablation : rôle du sujet de la discussion
Notre texte = **sujet + corps**. Or 31,5 % des messages de test appartiennent à une discussion déjà présente
dans le train (même sujet) : le sujet peut donc favoriser la classification de ces messages. On compare
NB + TF-IDF **avec et sans le sujet**, sur tout le test et sur le sous-ensemble des messages de **discussions
nouvelles** (aucun message de la discussion dans le train)."""),
("code", """from src.preprocessing import preprocess_to_string
body_tr = [preprocess_to_string(t) for t in train.text]; body_te = [preprocess_to_string(t) for t in test.text]
new_thread = ~test.thread_id.isin(set(train.thread_id)).to_numpy()
print(f'Messages de test dans une discussion nouvelle : {new_thread.mean():.3f}')
rows = []
for label, Xtr_txt, Xte_txt in [('corps seul', body_tr, body_te), ('sujet + corps (retenu)', train.tokens, test.tokens)]:
    v = make_tfidf(); A = v.fit_transform(Xtr_txt); B = v.transform(Xte_txt)
    yp = MultinomialNB(alpha=a_nb).fit(A, y_tr).predict(B)
    rows.append({'texte': label, 'accuracy (tout le test)': accuracy_score(y_te, yp),
                 'F1 macro (tout le test)': precision_recall_fscore_support(y_te, yp, average='macro')[2],
                 'accuracy (discussions nouvelles)': accuracy_score(y_te[new_thread], yp[new_thread]),
                 'F1 macro (discussions nouvelles)': precision_recall_fscore_support(y_te[new_thread], yp[new_thread], average='macro')[2]})
abl = pd.DataFrame(rows).round(3); abl.to_csv(TABLES_DIR / 'subject_ablation.csv', index=False); abl"""),
("md", "## 7. Paramètres retenus pour l'application"),
("code", """from src.artifacts import best_params
params = best_params()
params.update({'nb_alpha': float(a_nb), 'knn_k': int(k_knn)})
(TABLES_DIR / 'best_params.json').write_text(json.dumps(params, indent=2)); params"""),
]

NB04 = [
("md", """# 04 — Text Mining non supervisé : découverte de sujets par clustering
Objectif : retrouver automatiquement les thématiques **sans utiliser les labels**, puis évaluer
l'accord entre clusters et thématiques réelles (les labels ne servent qu'à l'évaluation).

Méthodes enseignées : **K-means (centres mobiles)** et **CAH (classification ascendante hiérarchique)**.
Représentation : TF-IDF réduit par **LSA** (SVD tronquée, 100 dimensions) puis normalisé L2 —
la distance euclidienne entre vecteurs normalisés est alors équivalente à la distance cosinus."""),
("code", SETUP),
("code", """from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import (silhouette_score, adjusted_rand_score, normalized_mutual_info_score,
                             homogeneity_score, completeness_score)
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from src.pipeline import load_preprocessed
from src.features import make_tfidf
from src.data_loader import stratified_sample
df = load_preprocessed()
tfidf = make_tfidf(); X = tfidf.fit_transform(df.tokens); fn = tfidf.get_feature_names_out()
svd = TruncatedSVD(100, random_state=RANDOM_STATE); Z = normalize(svd.fit_transform(X))
y = df.label.values; fam = pd.factorize(df.family)[0]
print(X.shape, '-> LSA', Z.shape, '| variance expliquée :', round(svd.explained_variance_ratio_.sum(), 3))

def purity(y_true, y_pred):
    ct = pd.crosstab(y_pred, y_true); return ct.max(axis=1).sum() / ct.values.sum()
def scores(y_true, y_pred, Zs=None):
    d = {'ARI': adjusted_rand_score(y_true, y_pred), 'NMI': normalized_mutual_info_score(y_true, y_pred),
         'homogénéité': homogeneity_score(y_true, y_pred), 'complétude': completeness_score(y_true, y_pred),
         'pureté': purity(y_true, y_pred)}
    if Zs is not None: d['silhouette'] = silhouette_score(Zs, y_pred, sample_size=min(4000, len(Zs)), random_state=RANDOM_STATE)
    return {k: round(v, 3) for k, v in d.items()}"""),
("md", "## 1. K-means : choix du nombre de clusters (coude + silhouette)"),
("code", """rows = []
for k in [5, 7, 10, 12, 15, 18, 20, 22, 25, 30]:
    km = KMeans(k, n_init=5, random_state=RANDOM_STATE).fit(Z)
    rows.append({'k': k, 'inertie': km.inertia_, **scores(y, km.labels_, Z)})
ksel = pd.DataFrame(rows).round(3); ksel.to_csv(TABLES_DIR / 'kmeans_k_selection.csv', index=False)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].plot(ksel.k, ksel.inertie, 'o-'); axes[0].set_title('Inertie intra-classe (coude)')
axes[1].plot(ksel.k, ksel.silhouette, 'o-', color='C1'); axes[1].set_title('Silhouette')
axes[2].plot(ksel.k, ksel.NMI, 'o-', color='C2', label='NMI'); axes[2].plot(ksel.k, ksel.ARI, 'o-', color='C3', label='ARI')
axes[2].legend(); axes[2].set_title('Accord avec les 20 thématiques')
for a in axes: a.set_xlabel('k')
savefig('04_kmeans_k_selection'); plt.show(); ksel"""),
("md", """**Choix de k.** L'inertie décroît régulièrement, sans coude net. La silhouette reste très faible
(< 0,08) et augmente simplement avec k : les textes forment des groupes qui se recouvrent fortement dans un
espace de grande dimension, et la silhouette ne permet donc pas de choisir. L'accord avec les thématiques est
maximal en ARI pour **k = 20** et la NMI est quasi stable entre 15 et 20. On retient **k = 20**, qui correspond
à la granularité des thématiques du forum, et on étudie aussi **k = 7**, la granularité des familles."""),
("code", """km20 = KMeans(20, n_init=10, random_state=RANDOM_STATE).fit(Z)
km7 = KMeans(7, n_init=10, random_state=RANDOM_STATE).fit(Z)
km_scores = pd.DataFrame({'K-means k=20 vs 20 thématiques': scores(y, km20.labels_, Z),
                          'K-means k=7 vs 7 familles': scores(fam, km7.labels_, Z)}).T
km_scores"""),
("md", "## 2. Interprétation des clusters (k = 20)\nMots dominants = termes de plus fort poids dans le centroïde reprojeté dans l'espace TF-IDF ; thématique majoritaire et part de cette thématique dans le cluster."),
("code", """cent = svd.inverse_transform(km20.cluster_centers_)
ct = pd.crosstab(km20.labels_, df.newsgroup)
interp = pd.DataFrame({
  'taille': ct.sum(axis=1),
  'thématique majoritaire': ct.idxmax(axis=1),
  'part majoritaire': (ct.max(axis=1) / ct.sum(axis=1)).round(2),
  'mots dominants': [', '.join(fn[i] for i in cent[c].argsort()[::-1][:10]) for c in range(20)]})
interp.to_csv(TABLES_DIR / 'kmeans_clusters_interpretation.csv'); interp.sort_values('part majoritaire', ascending=False)"""),
("code", """ctn = ct.div(ct.sum(axis=1), axis=0)
order = ctn.idxmax(axis=1).map({g: i for i, g in enumerate(NEWSGROUPS)}).sort_values().index
fig, ax = plt.subplots(figsize=(14, 8))
sns.heatmap(ctn.loc[order], cmap='Greens', ax=ax, vmin=0, vmax=1, annot=np.where(ctn.loc[order] >= .1, (ctn.loc[order]*100).round().astype(int), 0), fmt='d', annot_kws={'size': 7}, cbar=False)
ax.set_title('Composition des clusters K-means (k=20) par thématique réelle (% du cluster)'); ax.set_ylabel('cluster')
savefig('04_kmeans_crosstab'); plt.show()"""),
("md", """## 3. CAH sur un échantillon stratifié
La CAH a une complexité mémoire O(n²) : on travaille sur un **échantillon stratifié de 100 messages par
thématique (2 000 messages)**, comme l'autorise l'énoncé. On compare plusieurs critères d'agrégation."""),
("code", """samp = stratified_sample(df.reset_index(drop=False), 100, seed=RANDOM_STATE)
idx = samp['index'].values; Zs = Z[idx]; ys = y[idx]; fs = fam[idx]
rows = []
for method, metric in [('ward', 'euclidean'), ('average', 'cosine'), ('complete', 'cosine'), ('single', 'cosine')]:
    L = linkage(Zs, method=method, metric=metric)
    lab20 = fcluster(L, 20, criterion='maxclust'); lab7 = fcluster(L, 7, criterion='maxclust')
    s20 = scores(ys, lab20, Zs); s7 = scores(fs, lab7)
    rows.append({'critère': f'{method} ({metric})', 'ARI (20)': s20['ARI'], 'NMI (20)': s20['NMI'],
                 'pureté (20)': s20['pureté'], 'silhouette (20)': s20['silhouette'],
                 'ARI (7 familles)': s7['ARI'], 'NMI (7 familles)': s7['NMI'],
                 'taille du plus gros cluster (20)': int(np.bincount(lab20).max())})
kms = KMeans(20, n_init=10, random_state=RANDOM_STATE).fit(Zs).labels_
s = scores(ys, kms, Zs)
rows.append({'critère': 'K-means (même échantillon)', 'ARI (20)': s['ARI'], 'NMI (20)': s['NMI'], 'pureté (20)': s['pureté'],
             'silhouette (20)': s['silhouette'], 'ARI (7 familles)': np.nan, 'NMI (7 familles)': np.nan,
             'taille du plus gros cluster (20)': int(np.bincount(kms).max())})
cah = pd.DataFrame(rows).round(3); cah.to_csv(TABLES_DIR / 'cah_vs_kmeans.csv', index=False); cah"""),
("md", "Le critère de **Ward** produit des clusters équilibrés et interprétables ; les liens *single* et *average* créent un « effet de chaîne » (un cluster géant). Dendrogramme (Ward), tronqué aux 40 dernières fusions :"),
("code", """L = linkage(Zs, method='ward')
fig, ax = plt.subplots(figsize=(14, 5))
dendrogram(L, truncate_mode='lastp', p=40, ax=ax, leaf_rotation=90, color_threshold=L[-20, 2])
ax.set_title('CAH (Ward) — dendrogramme tronqué ; seuil de couleur = coupe en 20 clusters'); ax.set_ylabel('distance de Ward')
savefig('04_dendrogram'); plt.show()"""),
("code", """lab = fcluster(L, 20, criterion='maxclust')
ctc = pd.crosstab(lab, samp.newsgroup.values)
cah_interp = pd.DataFrame({'taille': ctc.sum(axis=1), 'thématique majoritaire': ctc.idxmax(axis=1),
                           'part majoritaire': (ctc.max(axis=1) / ctc.sum(axis=1)).round(2)})
cah_interp.sort_values('part majoritaire', ascending=False)"""),
("md", "## 4. Clustering sur Word2Vec (comparaison de représentation)"),
("code", """from gensim.models import Word2Vec
from src.features import train_word2vec, doc_vectors_w2v
w2v = train_word2vec([t.split() for t in df.tokens], epochs=10)
W = doc_vectors_w2v([t.split() for t in df.tokens], w2v, dict(zip(fn, tfidf.idf_)))
kmw = KMeans(20, n_init=10, random_state=RANDOM_STATE).fit(W)
rep_cmp = pd.DataFrame({'TF-IDF + LSA (100)': scores(y, km20.labels_, Z), 'Word2Vec (moy. IDF)': scores(y, kmw.labels_, W)}).T
rep_cmp.to_csv(TABLES_DIR / 'clustering_representation.csv'); rep_cmp"""),
("md", "## 5. Visualisation 2D (t-SNE sur l'échantillon)"),
("code", """from sklearn.manifold import TSNE
E2 = TSNE(2, perplexity=30, random_state=RANDOM_STATE, init='pca').fit_transform(Zs)
fig, axes = plt.subplots(1, 2, figsize=(17, 7))
sns.scatterplot(x=E2[:, 0], y=E2[:, 1], hue=samp.family.values, s=12, ax=axes[0], palette='tab10')
axes[0].set_title('Familles réelles'); axes[0].legend(fontsize=8, markerscale=2)
sns.scatterplot(x=E2[:, 0], y=E2[:, 1], hue=km20.labels_[idx], s=12, ax=axes[1], palette='tab20', legend=False)
axes[1].set_title('Clusters K-means (k=20)')
for a in axes: a.set_xticks([]); a.set_yticks([])
savefig('04_tsne_clusters'); plt.show()"""),
("md", "## 6. Construction des artefacts de l'application\nLes modèles finaux (TF-IDF, NB, KNN, LSA + K-means, Word2Vec, matrice des discussions) sont entraînés avec les hyperparamètres retenus et sauvegardés dans `models/`."),
("code", """from src.artifacts import build_all
build_all()"""),
]
