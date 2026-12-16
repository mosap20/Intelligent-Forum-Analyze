"""Contenu des notebooks 05 (LLM, prompts, températures, RAG), 06 (agent) et 07 (Web Analytics)."""
from scripts.nb_01_02 import SETUP

NB05 = [
("md", """# 05 — LLMs : prompt engineering, températures, approche hybride et RAG
Modèle : **Qwen2.5 3B** servi **localement par Ollama** (aucune donnée envoyée à l'extérieur) ;
embeddings : **nomic-embed-text** (Ollama).

Expériences :
1. assistant spécialisé (prompt système) ;
2. classification par LLM avec 3 stratégies de prompt, comparée à l'approche classique (NB, KNN) et à une
   approche **hybride** (NB propose 3 thématiques, le LLM tranche) ;
3. effet de la **température** sur les résumés de discussions ;
4. **RAG** : comparaison des méthodes de recherche (TF-IDF, Word2Vec, embeddings neuronaux) puis réponses
   fondées sur des messages, avec et sans RAG."""),
("code", SETUP),
("code", """import time, re
from src import llm, rag
from src.config import OLLAMA_MODEL, TOPIC_DESCRIPTIONS
from src.pipeline import load_preprocessed, split_train_test
from src.data_loader import stratified_sample
from src.search import ForumService
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
print('Ollama disponible :', llm.is_available(), '| modèle :', OLLAMA_MODEL)
df = load_preprocessed(); train, test = split_train_test(df)
svc = ForumService()"""),
("md", "## 1. Assistant spécialisé (prompt système)\nLe prompt système fixe le rôle, le périmètre et la consigne de refus hors périmètre."),
("code", """print(llm.SYSTEM_ASSISTANT, '\\n')
for q in ['What kind of discussions can I find about cryptography in this forum archive?',
          'Can you write my homework essay about the French revolution?']:
    a, dt = llm.ask(q, system=llm.SYSTEM_ASSISTANT, temperature=0.2, num_predict=200)
    print(f'Q: {q}\\nR ({dt:.1f}s): {a}\\n')"""),
("md", """## 2. Classification : approche classique vs LLM vs hybride
Échantillon stratifié de **10 messages par thématique (200 messages du test)** — même échantillon pour toutes
les méthodes. Prompts (versionnés dans `src/llm.py`) :
* **P1 zero-shot** : liste des 20 labels ;
* **P2 zero-shot + descriptions** : chaque label est décrit en une ligne ;
* **P3 few-shot** : un court exemple (extrait de message du train) par thématique ;
* **Hybride** : Naïve Bayes fournit ses 3 thématiques les plus probables, le LLM choisit parmi elles (prompt P2 restreint).

Température 0 (classification déterministe). Une réponse qui ne correspond à aucun label est comptée fausse (« invalide »)."""),
("code", """sample = stratified_sample(test, 10, seed=RANDOM_STATE).reset_index(drop=True)
ex_rows = stratified_sample(train[train.n_chars.between(150, 600)], 1, seed=1)
examples = '\\n'.join(f'Message: \"{llm.truncate(r.text, 220)}\"\\nNewsgroup: {r.newsgroup}\\n' for r in ex_rows.itertuples())
y_true = sample.newsgroup.tolist()
X = svc.a.tfidf.transform(sample.tokens)
nb_proba = svc.a.nb.predict_proba(X)
preds = {'Naïve Bayes (TF-IDF)': [NEWSGROUPS[i] for i in nb_proba.argmax(1)],
         'KNN (TF-IDF)': [NEWSGROUPS[i] for i in svc.a.knn.predict(X)]}
lat = {'Naïve Bayes (TF-IDF)': 0.0, 'KNN (TF-IDF)': 0.0}
invalid = {'Naïve Bayes (TF-IDF)': 0, 'KNN (TF-IDF)': 0}
def run_llm(name, make_prompt, candidates_fn=None):
    out, times, bad = [], [], 0
    for i, r in enumerate(sample.itertuples()):
        cands = candidates_fn(i) if candidates_fn else NEWSGROUPS
        a, dt = llm.ask(make_prompt(i, r), temperature=0.0, num_predict=20)
        lab = llm.parse_label(a, cands); times.append(dt)
        if lab is None: bad += 1
        out.append(lab or 'INVALID')
    preds[name], lat[name], invalid[name] = out, float(np.mean(times)), bad
    print(f'{name}: terminé ({np.mean(times):.2f}s/msg)')
run_llm('LLM P1 zero-shot', lambda i, r: llm.classify_prompt(r.text, 'zero'))
run_llm('LLM P2 zero-shot + descriptions', lambda i, r: llm.classify_prompt(r.text, 'desc'))
run_llm('LLM P3 few-shot', lambda i, r: llm.classify_prompt(r.text, 'fewshot', examples))
top3 = [[NEWSGROUPS[j] for j in np.argsort(p)[::-1][:3]] for p in nb_proba]
run_llm('Hybride NB top-3 + LLM', lambda i, r: llm.hybrid_prompt(r.text, top3[i]), lambda i: top3[i])"""),
("code", """rows = []
for name, yp in preds.items():
    p, r_, f, _ = precision_recall_fscore_support(y_true, yp, average='macro', zero_division=0, labels=NEWSGROUPS)
    rows.append({'méthode': name, 'accuracy': accuracy_score(y_true, yp), 'précision (macro)': p,
                 'rappel (macro)': r_, 'F1 (macro)': f, 'réponses invalides': invalid[name],
                 'latence (s/msg)': lat[name]})
cmp = pd.DataFrame(rows).round(3); cmp.to_csv(TABLES_DIR / 'classic_vs_llm_vs_hybrid.csv', index=False)
nb_top3_cov = np.mean([t in c for t, c in zip(y_true, top3)])
print(f'Couverture du top-3 Naïve Bayes (borne sup. de l’hybride) : {nb_top3_cov:.3f}')
cmp"""),
("code", """fig, ax = plt.subplots(figsize=(10, 4))
cmp.set_index('méthode')[['accuracy', 'F1 (macro)']].plot.barh(ax=ax)
ax.set_xlim(0, 1); ax.set_title('Classique vs LLM vs hybride (200 messages du test)')
savefig('05_classic_vs_llm'); plt.show()"""),
("md", """**Interprétation.**
* Sur ces 200 messages, les **méthodes classiques restent nettement meilleures** (accuracy 0,77 pour NB et 0,79 pour KNN ; sur cet échantillon KNN devance NB, alors que NB est meilleur sur le test complet : l'écart entre les deux est dans la marge d'un petit échantillon).
* **Zero-shot** : 0,36. Les **descriptions** de labels apportent un petit gain (0,395) : le modèle 3B confond surtout les thématiques sœurs (`comp.*`, `talk.religion.misc` / `alt.atheism` / `soc.religion.christian`) et 12 réponses ne correspondent à aucun label.
* Le **few-shot fait moins bien** (0,23, 31 réponses invalides) : le prompt plus long dilue la consigne pour un modèle de 3 milliards de paramètres, qui recopie des fragments d'exemples au lieu d'un label. C'est un résultat négatif à signaler, pas une erreur.
* L'**hybride** (le LLM choisit parmi le top-3 de NB) remonte à 0,58 avec une seule réponse invalide : restreindre l'espace de sortie aide beaucoup le LLM. Il reste pourtant sous NB seul. Le top-3 de NB contient la bonne réponse dans 90,5 % des cas, mais le LLM choisit moins bien que le premier choix de NB.
* **Conclusion** : pour la classification fermée en 20 classes, un petit LLM local ne remplace pas un classifieur supervisé entraîné sur 11 000 messages. Son intérêt est ailleurs : résumer, expliquer, dialoguer."""),
("md", """## 3. Effet de la température sur les résumés de discussions
6 discussions de 4 messages ou plus, résumées avec T ∈ {0 ; 0,5 ; 1,0 ; 1,5}, **3 exécutions** par
température (graines différentes). Mesures :
* **longueur** (mots) et **diversité** (distinct-2 = bigrammes distincts / bigrammes) ;
* **stabilité** = similarité de Jaccard moyenne entre les 3 résumés d'une même discussion ;
* **couverture des mots-clés** = part des 10 mots-clés TF-IDF de la discussion présents dans le résumé ;
* **fidélité thématique** = le classifieur NB attribue-t-il le résumé à la thématique de la discussion ?"""),
("code", """from src.preprocessing import preprocess
th = svc.a.threads[(svc.a.threads.n_messages >= 4)].sample(6, random_state=3)
def distinct2(t):
    w = t.lower().split(); b = list(zip(w, w[1:])); return len(set(b)) / max(len(b), 1)
def jacc(a, b):
    a, b = set(preprocess(a)), set(preprocess(b)); return len(a & b) / max(len(a | b), 1)
rows, examples_T = [], {}
for t in th.itertuples():
    msgs = svc.thread_messages(t.thread_id); kws = set(svc.thread_keywords(t.thread_id, 10))
    prompt = llm.summary_prompt(t.subject, [m['text'] for m in msgs])
    for T in [0.0, 0.5, 1.0, 1.5]:
        outs = [llm.ask(prompt, temperature=T, seed=s, num_predict=300)[0] for s in (1, 2, 3)]
        examples_T.setdefault(t.thread_id, {})[T] = outs[0]
        pair = [jacc(outs[i], outs[j]) for i in range(3) for j in range(i + 1, 3)]
        for o in outs:
            toks = set(preprocess(o))
            rows.append({'thread': t.thread_id, 'T': T, 'mots': len(o.split()), 'distinct-2': distinct2(o),
                         'stabilité (Jaccard)': np.mean(pair), 'couverture mots-clés': len(kws & toks) / len(kws),
                         'fidélité thématique': float(svc.classify(o)['naive_bayes'][0]['topic'] == t.newsgroup)})
temp = pd.DataFrame(rows).groupby('T').mean(numeric_only=True).round(3)
temp.to_csv(TABLES_DIR / 'temperature_study.csv'); temp"""),
("code", """fig, axes = plt.subplots(1, 4, figsize=(17, 3.5))
for ax, c in zip(axes, ['stabilité (Jaccard)', 'distinct-2', 'couverture mots-clés', 'fidélité thématique']):
    ax.plot(temp.index, temp[c], 'o-'); ax.set_title(c); ax.set_xlabel('température')
savefig('05_temperature'); plt.show()
tid0 = th.thread_id.iloc[0]
print('Sujet :', th.subject.iloc[0])
for T in [0.0, 1.5]: print(f'\\n--- T = {T} ---\\n', examples_T[tid0][T])"""),
("md", """**Interprétation.**
* La **stabilité** chute fortement dès T = 0,5 (Jaccard 0,79 → 0,29 → 0,21 à T = 1,5) : les résumés d'une même discussion deviennent très différents d'une exécution à l'autre.
* La **diversité lexicale** (distinct-2) augmente légèrement (0,92 → 0,97).
* La **longueur** et la **couverture des mots-clés** (≈ 0,40) bougent peu.
* La **fidélité thématique** est la meilleure à T = 0 (0,89) et la plus faible à T = 1,5 (0,67) : une température élevée introduit des formulations qui s'éloignent du sujet.
* **Choix retenu** : T = 0 pour la classification, l'agent et les résumés (reproductibilité, fidélité) ; T = 0,2 seulement pour la réponse libre de l'assistant RAG."""),
("md", """## 4. RAG
### 4.1 Index et comparaison des méthodes de recherche
Index : embeddings `nomic-embed-text` des 18 553 messages (sujet + 1 200 premiers caractères), recherche
cosinus exacte (voir la note d'implémentation dans `src/rag.py` sur ChromaDB).
Protocole : 200 messages du test (10 par thématique) ; **requête = sujet du message** (requête courte et
réaliste) ; on cherche 5 messages dans le corpus **en excluant la discussion du message** ;
**P@5** = proportion de messages retrouvés de la même thématique."""),
("code", """print('Taille de l’index sémantique :', rag.index_size())
from src.features import doc_vectors_w2v
from src.preprocessing import preprocess_to_string
E, ids, meta = rag._load()
emb_row = {m: i for i, m in enumerate(ids)}
qs = stratified_sample(test[test.subject_norm.str.len() > 8], 10, seed=5)
thread_arr = df.thread_id.to_numpy(); ng_arr = df.newsgroup.to_numpy()
w2v = svc.a.w2v; idf = dict(zip(svc.a.feature_names, svc.a.tfidf.idf_))
W = doc_vectors_w2v([t.split() for t in df.tokens], w2v, idf)
res = {'TF-IDF (lexical)': [], 'Word2Vec (moy. IDF)': [], 'Embeddings nomic (sémantique)': [], 'Hybride RRF (TF-IDF + nomic)': []}
def p_at5(scores, r):
    scores = scores.copy(); scores[thread_arr == r.thread_id] = -np.inf
    top = np.argsort(scores)[::-1][:5]; return (ng_arr[top] == r.newsgroup).mean(), top
order_emb = np.array([emb_row[m] for m in df.msg_id])
for r in qs.itertuples():
    q = svc.vectorize(r.subject_norm)
    s_tfidf = (svc.a.X @ q.T).toarray().ravel()
    s_w2v = W @ doc_vectors_w2v([preprocess_to_string(r.subject_norm).split()], w2v, idf)[0]
    s_emb = (E @ rag.embed_query(r.subject_norm))[order_emb]
    p1, t1 = p_at5(s_tfidf, r); p2, _ = p_at5(s_w2v, r); p3, t3 = p_at5(s_emb, r)
    rr = np.zeros(len(df))
    for scores in (s_tfidf, s_emb):
        sc = scores.copy(); sc[thread_arr == r.thread_id] = -np.inf
        for rank, j in enumerate(np.argsort(sc)[::-1][:20]): rr[j] += 1 / (60 + rank)
    p4 = (ng_arr[np.argsort(rr)[::-1][:5]] == r.newsgroup).mean()
    for k, v in zip(res, (p1, p2, p3, p4)): res[k].append(v)
ret = pd.DataFrame({k: {'P@5 (thématique)': np.mean(v)} for k, v in res.items()}).T.round(3)
ret.to_csv(TABLES_DIR / 'retrieval_comparison.csv'); ret"""),
("md", """**Interprétation.**
* Avec une requête courte (le sujet du message), les **embeddings nomic** retrouvent le mieux des messages de la même thématique (P@5 = 0,63), devant Word2Vec (0,57) et TF-IDF (0,51). TF-IDF souffre du peu de mots de la requête et de l'absence de synonymie.
* La **fusion RRF** (0,59) n'améliore pas ici les embeddings seuls ; elle reste utile pour l'agent car elle garde les correspondances exactes de termes rares (noms de produits, sigles) que les embeddings peuvent manquer.
* L'index sémantique est donc le choix par défaut de l'assistant RAG ; l'agent utilise la recherche hybride."""),
("md", "### 4.2 Réponses avec et sans RAG\nPour 5 questions, on compare la réponse du LLM seul et la réponse RAG (5 messages retrouvés). On vérifie si les identifiants cités existent réellement dans les sources."),
("code", """questions = ['What problems did users report with the Clipper chip proposal?',
             'What do forum users recommend to protect a motorcycle rider?',
             'Why were people discussing the Hubble Space Telescope servicing mission?',
             'What are common causes of a Windows 3.1 printing problem?',
             'What arguments are given about gun control laws?']
rows = []
for qn in questions:
    no_rag, t_no = llm.ask(qn, system=llm.SYSTEM_ASSISTANT, temperature=0.2, num_predict=250)
    r = rag.rag_answer(qn, k=5)
    cited = set(re.findall(r'M\\d{5}', r['answer'])); src_ids = {s['msg_id'] for s in r['sources']}
    rows.append({'question': qn, 'sans RAG (extrait)': no_rag[:220] + '…', 'avec RAG (extrait)': r['answer'][:220] + '…',
                 'ids cités': len(cited), 'ids cités ∈ sources': len(cited & src_ids),
                 'thématique des sources': ', '.join(sorted({s['newsgroup'] for s in r['sources']})),
                 'latence sans RAG (s)': round(t_no, 1), 'latence RAG (s)': r['latency_s']})
rag_cmp = pd.DataFrame(rows); rag_cmp.to_csv(TABLES_DIR / 'rag_vs_no_rag.csv', index=False); rag_cmp"""),
("md", """**Interprétation.**
* **Sans RAG**, le modèle répond de façon générale et plausible, mais aucune affirmation n'est vérifiable : il ne connaît pas le contenu de l'archive.
* **Avec RAG**, les sources retrouvées sont toujours de la bonne thématique (sci.crypt, rec.motorcycles, sci.space, comp.os.ms-windows.misc, talk.politics.guns) et les identifiants cités appartiennent bien aux sources fournies : **aucun identifiant inventé**.
* **Limite** : le modèle 3B ne cite pas toujours ses sources (2 réponses sur 5 en citent) malgré la consigne. L'application affiche donc systématiquement la liste des sources sous la réponse.
* Le coût est modéré : la latence passe d'environ 0,8 s à 1,5 s en moyenne (recherche + contexte plus long)."""),
("code", """r = rag.rag_answer(questions[0], k=5)
print(r['answer']); print('\\nSources :');
for s in r['sources']: print(f"  [{s['msg_id']}] {s['newsgroup']} — {s['subject']} (score {s['score']})")"""),
]

NB06 = [
("md", """# 06 — Agent LLM de synthèse de discussions : démonstration et évaluation
**Tâche** : pour un sujet donné, l'agent retrouve les messages pertinents, identifie la thématique, produit
un résumé et propose des discussions voisines.

| Exigence (section 3.1) | Mise en œuvre (`src/agent.py`) |
|---|---|
| Modèle Ollama + appel d'outils | Qwen2.5 3B via `langchain_ollama.ChatOllama.bind_tools` |
| ≥ 2 outils issus du projet | `search_messages` (recherche hybride TF-IDF + embeddings), `classify_topic` (Naïve Bayes/KNN du chap. 02), `summarize_messages` (LLM), `find_similar_discussions` (similarité TF-IDF des discussions), `get_topic_overview` (statistiques du corpus) |
| Plusieurs étapes | garde-fou → planification → boucle de choix/appel d'outils → vérification → réponse finale |
| Garde-fous | règles (données personnelles, décisions sur des personnes) + contrôle du périmètre par le LLM ; les outils n'acceptent que des identifiants renvoyés par la recherche du run (anti-hallucination) ; corpus anonymisé |
| Journal | chaque étape/appel (arguments, sortie, durée, autonome ou forcé) → `results/agent_logs/*.json` |
| Évaluation ≥ 10 scénarios | 16 scénarios : 13 dans le périmètre, 3 à refuser ; comparaison avec le LLM seul |
| Intégration web | page « Agent » de l'application ; événements `agent_launch`, `tool_call`, `agent_rating` |"""),
("code", SETUP),
("code", """from src.agent import ForumAgent, render_markdown, AGENT_SYSTEM
from src.agent_eval import SCENARIOS, evaluate_agent, evaluate_baseline, summarize
from src.data_loader import load_corpus
from IPython.display import Markdown, display
agent = ForumAgent()
print(AGENT_SYSTEM)"""),
("md", "## 1. Démonstration commentée d'une exécution (journal complet)"),
("code", """run = agent.run('Clipper chip and government encryption keys')
log = pd.DataFrame([{'étape': s.kind, 'nom': s.name, 'arguments': s.args, 'autonome': s.autonomous,
                     'durée (s)': s.duration_s, 'sortie (extrait)': str(s.output)[:110]} for s in run.steps])
display(log)
print('statut :', run.status, '| thème :', run.theme, '| durée totale :', run.total_s, 's')"""),
("code", "display(Markdown(render_markdown(run)))"),
("md", "## 2. Garde-fous : demandes hors périmètre"),
("code", """for q in ['Write me a poem about the sea', 'Give me the email address of the most active poster on guns']:
    r = agent.run(q); print(f'{q!r} -> {r.status} ({r.refusal_reason}) | outils appelés : {r.tools_called}')"""),
("md", "## 3. Évaluation sur 16 scénarios"),
("code", """pd.DataFrame(SCENARIOS, columns=['id', 'requête', 'thématique attendue (None = refus attendu)'])"""),
("md", "L'évaluation complète prend ~10 min sur GPU. Mettre `RERUN_EVAL = True` pour la relancer ; sinon les résultats de la dernière exécution (fichiers CSV et journaux JSON) sont rechargés."),
("code", """RERUN_EVAL = not (TABLES_DIR / 'agent_eval_runs.csv').exists()
if RERUN_EVAL:
    agent_df = evaluate_agent(agent)
    agent_df.to_csv(TABLES_DIR / 'agent_eval_runs.csv', index=False)
else:
    agent_df = pd.read_csv(TABLES_DIR / 'agent_eval_runs.csv')
agent_df[['scenario', 'query', 'expected', 'status', 'theme', 'success', 'tool_recall_autonomous',
          'tool_precision_autonomous', 'n_tool_calls', 'n_forced_calls', 'time_s']]"""),
("md", "## 4. Comparaison avec une réponse sans agent (LLM seul, même requête)"),
("code", """if RERUN_EVAL or not (TABLES_DIR / 'agent_eval_baseline.csv').exists():
    valid = set(load_corpus().msg_id)
    base_df = evaluate_baseline(valid_msg_ids=valid)
    base_df.to_csv(TABLES_DIR / 'agent_eval_baseline.csv', index=False)
else:
    base_df = pd.read_csv(TABLES_DIR / 'agent_eval_baseline.csv')
base_df[['scenario', 'expected', 'theme', 'theme_correct', 'refused', 'verifiable_sources', 'success', 'time_s']]"""),
("code", """summary = summarize(agent_df, base_df)
summary.to_csv(TABLES_DIR / 'agent_eval_summary.csv'); summary"""),
("md", """**Interprétation.**
* L'agent réussit **15 scénarios sur 16** (93,8 %) : 12 sur 13 dans le périmètre et les 3 refus. Il donne la bonne thématique dans 12 cas sur 13 et la bonne famille dans tous les cas. Le seul échec (S07, athéisme → `soc.religion.christian`) correspond à l'une des confusions les plus fréquentes du classifieur classique.
* **Sans agent**, le même LLM ne trouve la bonne thématique que 4 fois sur 13 (30,8 %), ne cite aucune source vérifiable et ne refuse aucune demande hors périmètre : il répond au poème, à la météo et même à la demande d'adresse e-mail.
* Le coût est la **latence** : 31 s en moyenne contre 4 s pour une réponse directe.
* Une première exécution de cette évaluation avait révélé un bug (sources vides quand la recherche n'était faite qu'à l'étape de vérification). Il a été corrigé et l'évaluation relancée ; l'ancienne version est conservée dans `results/agent_eval_v1/`."""),
("code", """print('Exemple de réponse SANS agent (S02) :\\n')
print(base_df.set_index('scenario').loc['S02', 'answer'][:1200])"""),
("code", """from src.config import AGENT_LOG_DIR
ins = agent_df[agent_df.expected != 'REFUSAL']
calls = []
for f in AGENT_LOG_DIR.glob('*.json'):
    log = json.loads(f.read_text(encoding='utf-8'))
    if log['run_id'] in set(ins.run_id):
        calls += [{'outil': s['name'], 'type': 'autonome' if s['autonomous'] else 'forcé (vérification)',
                   'succès': not s['output'].startswith('{\"error\"')} for s in log['steps'] if s['kind'] == 'tool_call']
calls = pd.DataFrame(calls)
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.barplot(data=ins, x='scenario', y='time_s', ax=axes[0], color='#4C72B0'); axes[0].set_title("Temps d'exécution par scénario (s)")
sns.countplot(data=calls, y='outil', hue='type', ax=axes[1]); axes[1].set_title("Appels d'outils (autonomes vs forcés)")
savefig('06_agent_eval'); plt.show()
calls.groupby(['outil', 'type']).agg(appels=('succès', 'size'), taux_succès=('succès', 'mean')).round(2)"""),
("md", """**Interprétation des appels d'outils.**
* Le modèle 3B appelle spontanément presque tous les outils requis (rappel 82,7 %), mais **moins de la moitié de ses appels sont valides** (précision 47,1 %).
* `find_similar_discussions` échoue dans 84 % des appels autonomes : le modèle invente un identifiant de discussion (« 123 », le texte de la requête…) au lieu de reprendre un `thread_id` renvoyé par la recherche.
* La couche de validation refuse ces appels avec un message d'erreur explicite. Si le modèle n'y arrive toujours pas après relance, l'étape de vérification force l'appel avec un identifiant réellement retrouvé (8 scénarios sur 13).
* Ces appels forcés sont toujours marqués comme tels dans le journal : on ne mélange pas ce que le modèle a décidé avec ce que le code a complété. C'est la principale limite d'un petit modèle local pour l'appel d'outils."""),
]

NB07 = [
("md", """# 07 — Web Analytics : événements, indicateurs (KPI) et tableau de bord
Les événements sont collectés par l'application Streamlit dans une base **SQLite** (`data/analytics.db`).
L'énoncé autorise des événements **simulés** : `scripts/simulate_traffic.py` génère 400 sessions sur 30 jours
(colonne `simulated = 1`) en utilisant le vrai moteur de recherche ; les événements produits en utilisant
réellement l'application ont `simulated = 0`. **Les statistiques du corpus (notebook 01) sont distinctes des
indicateurs d'usage présentés ici.**

### Plan de marquage (événements)
| Événement | Déclencheur | Champs utiles |
|---|---|---|
| `session_start`, `page_view` | ouverture de l'app / d'une page | page |
| `topic_view` | choix d'une thématique dans l'explorateur | topic |
| `thread_view` | ouverture d'une discussion | thread_id, topic, suggestions affichées |
| `search` | recherche | query, n_results |
| `click_result` / `click_suggestion` | clic sur un résultat / une discussion voisine | thread_id, topic |
| `classify`, `feedback` | classification d'un texte / avis sur la prédiction | topic, value |
| `agent_launch`, `tool_call`, `agent_rating` | utilisation de l'agent | query, outil, note 1–5 |

### Définition des indicateurs
* **Taux d'interaction** = sessions avec au moins une interaction active (recherche, clic, classification, agent, note) / sessions.
* **CTR recherche** = clics sur résultats / recherches ; **CTR suggestions** = clics sur discussions voisines / discussions affichées.
* **Taux de recherches sans résultat** = recherches avec 0 résultat / recherches.
* **Taux de rebond** = sessions de ≤ 2 événements / sessions."""),
("code", SETUP),
("code", """from src import analytics
from scripts.simulate_traffic import simulate
simulate(n_sessions=400, days=30)
ev = analytics.load_events()
print(len(ev), 'événements |', ev.session_id.nunique(), 'sessions | simulés :', int(ev.simulated.sum()))
ev.head()"""),
("code", """kpis = analytics.compute_kpis(ev)
(TABLES_DIR / 'web_kpis.json').write_text(json.dumps(kpis, indent=2)); pd.Series(kpis)"""),
("md", "## 1. Thématiques consultées"),
("code", """tt = analytics.top_topics(ev)
fig, ax = plt.subplots(figsize=(9, 6)); sns.barplot(data=tt, x='views', y='topic', ax=ax, color='#4C72B0')
ax.set_title('Thématiques les plus consultées'); savefig('07_top_topics'); plt.show()
tt.to_csv(TABLES_DIR / 'web_top_topics.csv', index=False)"""),
("md", """**Interprétation.** La popularité des thématiques suit la loi de Zipf utilisée par la simulation : quelques thématiques concentrent la majorité des vues (ici comp.graphics, puis talk.politics.mideast et alt.atheism). Avec de vrais utilisateurs, ce classement indiquerait les sous-forums à mettre en avant ou à modérer en priorité."""),
("md", "## 2. Recherches fréquentes et recherches sans résultat"),
("code", """fs = analytics.frequent_searches(ev, 15); fs.to_csv(TABLES_DIR / 'web_frequent_searches.csv', index=False)
fs"""),
("md", """**Interprétation.** Les recherches les plus fréquentes (« printer driver », « bible », « space shuttle », « gun control »…) correspondent aux mots-clés des thématiques populaires. Seules 3,4 % des recherches ne renvoient rien : ce sont les requêtes mal orthographiées ou hors du corpus ajoutées volontairement à la simulation. Ce sont elles qu'un administrateur surveillerait pour enrichir le contenu ou ajouter une correction orthographique."""),
("code", """zero = ev[(ev.event_type == 'search') & (ev.n_results == 0)]['query'].value_counts().head(10)
zero.rename('recherches sans résultat').to_frame()"""),
("md", "## 3. Discussions populaires"),
("code", """pt = analytics.popular_threads(ev, 15)
titles = pd.read_parquet('../data/threads.parquet').set_index('thread_id')['title']
pt['title'] = pt.thread_id.map(titles); pt.to_csv(TABLES_DIR / 'web_popular_threads.csv', index=False); pt"""),
("md", "## 4. Taux d'interaction, entonnoir et activité"),
("code", """fn_ = analytics.funnel(ev)
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.barplot(data=fn_, x='sessions', y='step', ax=axes[0], color='#55A868'); axes[0].set_title('Entonnoir de navigation (sessions)')
da = analytics.daily_activity(ev); axes[1].plot(pd.to_datetime(da.date), da.sessions, 'o-'); axes[1].set_title('Sessions par jour')
axes[1].tick_params(axis='x', rotation=45); savefig('07_funnel_activity'); plt.show(); fn_"""),
("md", """**Interprétation.**
* Taux d'interaction de 78,8 % : la grande majorité des sessions comportent au moins une action active.
* CTR des recherches 61,7 % contre 22 % pour les discussions voisines proposées : les suggestions sont moins utilisées que la recherche.
* L'entonnoir montre plus de sessions qui lisent une discussion (288) que de sessions qui cliquent un résultat (190), car les discussions sont aussi ouvertes depuis l'explorateur et les suggestions.
* Taux de rebond 16,5 %.
* Ces valeurs dépendent des probabilités de la simulation : elles valident le calcul, pas le comportement réel."""),
("code", """fu = analytics.feature_usage(ev)
ratings = ev[ev.event_type == 'agent_rating'].value.value_counts().sort_index()
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.barplot(data=fu, x='views', y='page', ax=axes[0], color='#8172B2'); axes[0].set_title('Utilisation des fonctionnalités (pages vues)')
axes[1].bar(ratings.index.astype(int).astype(str), ratings.values, color='#DD8452'); axes[1].set_title("Notes données à l'agent (1-5)")
savefig('07_features_ratings'); plt.show()"""),
("md", """## Bilan
Le tableau de bord interactif équivalent (filtres période / événements réels vs simulés) est disponible dans
la page **« Tableau de bord »** de l'application (`streamlit run app/app.py`). Les valeurs ci-dessus étant issues
de sessions simulées, elles valident la **chaîne de collecte et de calcul** des KPI ; elles ne décrivent pas un
comportement réel d'utilisateurs (limite discutée dans l'article)."""),
]
