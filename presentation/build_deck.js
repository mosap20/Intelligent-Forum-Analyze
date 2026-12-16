// Génère presentation/Soutenance_Intelligent_Forum_Analyzer.pptx
// Usage : python -m scripts.export_deck_data  puis  node presentation/build_deck.js
// (NODE_PATH doit pointer vers un dossier node_modules contenant pptxgenjs, react-icons, react, react-dom, sharp)
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");

const ROOT = path.resolve(__dirname, "..");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const FIG = (f) => path.join(ROOT, "results", "figures", f);
const SHOT = (f) => path.join(__dirname, "screenshots", f);
const OUT = path.join(__dirname, "Soutenance_Intelligent_Forum_Analyzer.pptx");

const THEME = {
  name: "Forum Ink",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A41", lt1: "FFFFFF", dk2: "2E4057", lt2: "F3F5F8",
    accent1: "F2A541", accent2: "3E8E7E", accent3: "C8553D", accent4: "6C8EAD",
    accent5: "8E7DBE", accent6: "A3B18A", hlink: "3E8E7E", folHlink: "6C8EAD",
  },
};
const HEX = THEME.colors;
const INK = HEX.dk1, AMBER = HEX.accent1, TEAL = HEX.accent2, RUST = HEX.accent3, SLATE = HEX.accent4;

const AGENT_NOTE = "Le LLM seul ne cite aucune source vérifiable et ne refuse aucune demande hors sujet.";
const CONCLUSION_LINE = "Les modèles classiques restent les plus précis et les moins coûteux pour classer ; le LLM apporte le plus quand il est guidé par ces modèles via des outils.";
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Intelligent Forum Analyzer";
pres.author = "Groupe 6 — H. Elasi, A. Drissi, M. Sadki";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "DARK",
  background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 11.7, h: 1.6, fontSize: 40,
        bold: true, color: C.background1, fontFace: "Cambria", valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.05, w: 11.7, h: 1.6, fontSize: 18,
        color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 30,
        bold: true, color: C.text1, fontFace: "Cambria", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Intelligent Forum Analyzer · Groupe 6", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10,
        color: SLATE, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: SLATE, align: "right" },
});

async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

const fr = (t) => String(t).replace(".", ",");
const f3 = (x) => (x === null || x === undefined ? "–" : fr(Number(x).toFixed(3)));
const pct = (x, d = 0) => (x === null || x === undefined ? "–" : fr((100 * Number(x)).toFixed(d)) + " %");

function card(slide, x, y, w, h, fill = "F3F5F8") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill },
    line: { color: fill }, objectName: "card" });
}

function stat(slide, x, y, w, value, label, color = INK) {
  slide.addText(value, { x, y, w, h: 0.8, fontSize: 36, bold: true, color, fontFace: "Cambria", margin: 0, isTextBox: true });
  slide.addText(label, { x, y: y + 0.8, w, h: 0.6, fontSize: 13, color: "4A5568", margin: 0, valign: "top", isTextBox: true });
}

async function iconRow(slide, x, y, w, Comp, head, body, circle = AMBER) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.6, h: 0.6, fill: { color: circle }, line: { color: circle } });
  slide.addImage({ data: await icon(Comp, "FFFFFF"), x: x + 0.14, y: y + 0.14, w: 0.32, h: 0.32 });
  slide.addText([{ text: head, options: { bold: true, fontSize: 16, color: INK, breakLine: true } },
                 { text: body, options: { fontSize: 14, color: "4A5568" } }],
    { x: x + 0.8, y: y - 0.05, w: w - 0.8, h: 0.95, margin: 0, valign: "top", isTextBox: true });
}

const chartBase = () => ({
  catAxisLabelColor: "4A5568", valAxisLabelColor: "4A5568", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  dataLabelFontSize: 10, titleFontSize: 13, titleColor: "1B2A41", valGridLine: { color: "E2E8F0", size: 0.5 },
  catGridLine: { style: "none" }, showValue: true, dataLabelColor: "1B2A41",
});

(async () => {
  let s;
  // ---------------------------------------------------------------- 1. Titre
  pres.addSection({ title: "Introduction" });
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
  s.addText("Intelligent Forum Analyzer", { placeholder: "title" });
  s.addText([{ text: "Plateforme intelligente d'exploration des discussions thématiques — 20 Newsgroups", options: { breakLine: true } },
             { text: "Hajar Elasi · Ali Drissi · Mossaab Sadki   |   IRSI 3 · NLP & Web Analytics · FST Marrakech · Encadrante : Dr. Zineb Bousbaa", options: { fontSize: 14, color: AMBER } }],
    { placeholder: "body" });
  s.addImage({ data: await icon(fa.FaComments, AMBER), x: 0.8, y: 1.0, w: 1.0, h: 1.0 });
  s.addNotes("Présentation du projet du groupe 6 : organiser et explorer automatiquement des discussions de forums.");

  // ---------------------------------------------------------------- 2. Problématique
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("Problématique et objectifs", { placeholder: "title" });
  card(s, 0.6, 1.5, 5.6, 5.1, "F3F5F8");
  s.addText("Le problème", { x: 0.9, y: 1.7, w: 5, h: 0.5, fontSize: 20, bold: true, color: INK, fontFace: "Cambria", margin: 0, isTextBox: true });
  s.addText([
    { text: "Messages postés au mauvais endroit, sujets dispersés", options: { bullet: true, breakLine: true } },
    { text: "Fils longs et fastidieux à lire", options: { bullet: true, breakLine: true } },
    { text: "Modèles classiques rapides mais limités ; LLM puissants mais coûteux et sujets aux hallucinations", options: { bullet: true } }],
    { x: 0.9, y: 2.3, w: 5.0, h: 3.8, fontSize: 18, color: "2D3748", paraSpaceAfter: 18, valign: "top", margin: 0, isTextBox: true });
  await iconRow(s, 6.8, 1.6, 5.9, fa.FaTags, "Organiser", "classer les discussions (NB, KNN) et découvrir les sujets (K-means, CAH)");
  await iconRow(s, 6.8, 2.85, 5.9, fa.FaSearch, "Explorer", "recherche lexicale et sémantique, discussions voisines, RAG");
  await iconRow(s, 6.8, 4.1, 5.9, fa.FaRobot, "Synthétiser", "agent LLM local qui retrouve, classe, résume et recommande", TEAL);
  await iconRow(s, 6.8, 5.35, 5.9, fa.FaChartLine, "Mesurer", "Web Analytics : événements, KPI, tableau de bord", TEAL);

  // ---------------------------------------------------------------- 3. Corpus
  pres.addSection({ title: "Données et NLP" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Données et NLP" });
  s.addText("Corpus : 20 Newsgroups, nettoyé et anonymisé", { placeholder: "title" });
  const cs = D.corpus;
  stat(s, 0.6, 1.5, 2.6, cs.messages_retenus.toLocaleString("fr-FR"), "messages retenus (sur " + cs.messages_bruts.toLocaleString("fr-FR") + ")");
  stat(s, 0.6, 3.0, 2.6, cs.discussions.toLocaleString("fr-FR"), "discussions reconstituées (sujet sans « Re: »)", TEAL);
  stat(s, 0.6, 4.5, 2.6, "20 / 7", "thématiques / familles — anglais", INK);
  stat(s, 3.3, 1.5, 2.4, cs.train.toLocaleString("fr-FR"), "messages d'entraînement / " + cs.test.toLocaleString("fr-FR") + " de test (découpage d'origine)");
  stat(s, 3.3, 3.0, 2.4, "-" + cs["reduction_taille_nettoyage_%"] + " %", "de volume après retrait en-têtes, citations, signatures", RUST);
  stat(s, 3.3, 4.5, 2.4, fr(cs.ratio_classe_max_min), "ratio classe max / min : quasi équilibré");
  const pc = D.per_class.slice().sort((a, b) => a.total - b.total);
  s.addChart(pres.charts.BAR, [{ name: "Messages", labels: pc.map((r) => r.newsgroup), values: pc.map((r) => r.total) }],
    { ...chartBase(), x: 6.0, y: 1.3, w: 6.8, h: 5.6, barDir: "bar", chartColors: [SLATE], showLegend: false,
      showTitle: true, title: "Messages par thématique", catAxisLabelFontSize: 9, dataLabelFontSize: 8, valAxisHidden: true, valGridLine: { style: "none" } });
  s.addNotes("E-mails, URL, téléphones masqués ; auteur non conservé. Les en-têtes sont retirés pour éviter la fuite d'information.");

  // ---------------------------------------------------------------- 4. Pipeline
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Données et NLP" });
  s.addText("Une chaîne de traitement intégrée", { placeholder: "title" });
  s.addNotes("Les 4 chapitres de l'énoncé forment une seule chaîne : chaque brique est réutilisée par la suivante (le classifieur du chapitre 02 devient un outil de l'agent).");
  const steps = [
    ["01 NLP", "nettoyage, lemmes, BoW, TF-IDF, Word2Vec, mots-clés, similarité", fa.FaFilter, SLATE],
    ["02 Text Mining", "Naïve Bayes, KNN, K-means, CAH", fa.FaProjectDiagram, TEAL],
    ["03 LLMs", "Ollama + Qwen2.5, prompts, températures, RAG, agent", fa.FaBrain, AMBER],
    ["04 Web Analytics", "événements SQLite, KPI, tableau de bord", fa.FaChartBar, RUST],
  ];
  for (let i = 0; i < steps.length; i++) {
    const x = 0.6 + i * 3.1;
    card(s, x, 1.9, 2.8, 3.3, "F3F5F8");
    s.addShape(pres.shapes.OVAL, { x: x + 1.0, y: 2.15, w: 0.8, h: 0.8, fill: { color: steps[i][3] }, line: { color: steps[i][3] } });
    s.addImage({ data: await icon(steps[i][2], "FFFFFF"), x: x + 1.2, y: 2.35, w: 0.4, h: 0.4 });
    s.addText(steps[i][0], { x: x + 0.2, y: 3.15, w: 2.4, h: 0.5, fontSize: 18, bold: true, color: INK, align: "center", fontFace: "Cambria", margin: 0, isTextBox: true });
    s.addText(steps[i][1], { x: x + 0.2, y: 3.7, w: 2.4, h: 1.3, fontSize: 14, color: "4A5568", align: "center", valign: "top", margin: 0, isTextBox: true });
    if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.83, y: 3.35, w: 0.25, h: 0.4, fill: { color: "CBD5E0" }, line: { color: "CBD5E0" } });
  }
  card(s, 0.6, 5.55, 12.1, 1.1, INK);
  s.addText("Produit final : application Streamlit (8 pages) — explorer, rechercher, classer, clusters, assistant RAG, agent, tableau de bord. 100 % local.",
    { x: 0.9, y: 5.6, w: 11.5, h: 1.0, fontSize: 16, color: "FFFFFF", valign: "middle", margin: 0, isTextBox: true });

  // ---------------------------------------------------------------- 5. État de l'art (groupe)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Données et NLP" });
  s.addText("État de l'art (20 articles Q1–Q3)", { placeholder: "title" });
  s.addNotes("Partie rédigée par le groupe à partir de la grille d'extraction (state_of_the_art/grille_extraction.xlsx).");
  card(s, 0.6, 1.5, 12.1, 5.1, "FFF6E5");
  s.addImage({ data: await icon(fa.FaBookOpen, AMBER), x: 0.9, y: 1.8, w: 0.7, h: 0.7 });
  s.addText([
    { text: "À compléter par le groupe à partir de la grille d'extraction :", options: { bold: true, breakLine: true } },
    { text: "requête booléenne et nombre d'articles trouvés / écartés / retenus", options: { bullet: true, breakLine: true } },
    { text: "3 catégories : approches classiques · clustering et sujets · LLM, RAG et agents", options: { bullet: true, breakLine: true } },
    { text: "tableau comparatif résumé (corpus, méthodes, meilleur score)", options: { bullet: true, breakLine: true } },
    { text: "lacunes qui justifient notre contribution", options: { bullet: true } }],
    { x: 1.9, y: 1.8, w: 10.4, h: 4.5, fontSize: 18, color: "2D3748", paraSpaceAfter: 12, valign: "top", margin: 0, isTextBox: true });

  // ---------------------------------------------------------------- 6. Représentations
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Données et NLP" });
  s.addText("Représentations : TF-IDF et Word2Vec", { placeholder: "title" });
  s.addNotes("P@10 : parmi les 10 plus proches voisins d'un message de test, proportion de même thématique. Word2Vec pondéré IDF classe aussi bien que TF-IDF, mais ses similarités sont toutes élevées : difficile de fixer un seuil.");
  const rep = D.representations;
  s.addChart(pres.charts.BAR, [
      { name: "P@10 thématique", labels: rep.map((r) => r["représentation"].replace(" (moyenne pondérée IDF)", " (IDF)").replace(" (moyenne)", " (moy.)")), values: rep.map((r) => r["P@10 thématique"]) },
      { name: "P@10 famille", labels: rep.map((r) => r["représentation"]), values: rep.map((r) => r["P@10 famille"]) }],
    { ...chartBase(), x: 0.6, y: 1.4, w: 7.4, h: 5.3, barDir: "col", chartColors: [SLATE, AMBER], showLegend: true, legendPos: "b",
      legendFontFace: "+mn-lt", legendFontSize: 11, showTitle: true, title: "Voisins de même thématique / famille (1 000 requêtes)", valAxisMaxVal: 1, valAxisMinVal: 0, dataLabelFormatCode: "0.00" });
  card(s, 8.4, 1.5, 4.3, 5.1, "F3F5F8");
  s.addText([
    { text: "Lemmatisation", options: { bold: true, breakLine: true } },
    { text: "-19 % de vocabulaire (63k → 51k)", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "TF-IDF ≫ BoW", options: { bold: true, breakLine: true } },
    { text: "l'IDF atténue les mots fréquents peu discriminants", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Word2Vec", options: { bold: true, breakLine: true } },
    { text: "bon classement des voisins, mais similarités toutes proches (ratio intra/inter ≈ 1,2) : seuil difficile", options: {} }],
    { x: 8.7, y: 1.7, w: 3.8, h: 4.7, fontSize: 15, color: "2D3748", valign: "top", margin: 0, isTextBox: true });

  // ---------------------------------------------------------------- 7. Classification
  pres.addSection({ title: "Text Mining" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Text Mining" });
  s.addText("Classification : Naïve Bayes + TF-IDF en tête", { placeholder: "title" });
  s.addNotes("Hyperparamètres choisis par validation croisée à 5 plis sur le train (F1 macro). NB est meilleur et beaucoup plus rapide : c'est lui qui est utilisé dans l'application et par l'agent.");
  const sup = D.supervised;
  s.addChart(pres.charts.BAR, [
      { name: "Accuracy", labels: sup.map((r) => r["modèle"].replace("NB multinomial", "NB mult.").replace("NB gaussien", "NB gauss.")), values: sup.map((r) => r.accuracy) },
      { name: "F1 macro", labels: sup.map((r) => r["modèle"]), values: sup.map((r) => r["F1 (macro)"]) }],
    { ...chartBase(), x: 0.6, y: 1.4, w: 7.6, h: 5.3, barDir: "bar", chartColors: [INK, AMBER], showLegend: true, legendPos: "b",
      legendFontFace: "+mn-lt", legendFontSize: 11, showTitle: true, title: "Jeu de test — 7 407 messages, 20 classes", valAxisMaxVal: 1, valAxisMinVal: 0.5, dataLabelFormatCode: "0.000", catAxisOrientation: "maxMin" });
  stat(s, 8.6, 1.5, 4.1, f3(sup[0].accuracy), "accuracy NB + TF-IDF (F1 macro " + f3(sup[0]["F1 (macro)"]) + "), α = 0,1 par validation croisée", TEAL);
  stat(s, 8.6, 3.1, 4.1, "0,01 s", "pour prédire les 7 407 messages avec NB, contre " + fr(sup[1]["prédiction (s)"]) + " s pour KNN (k = 10, cosinus)");
  s.addText("Confusions entre thématiques proches : politics.misc → guns, religion.misc → christian, comp.* entre eux.",
    { x: 8.6, y: 4.8, w: 4.1, h: 1.5, fontSize: 14, color: "4A5568", valign: "top", margin: 0, isTextBox: true });

  // ---------------------------------------------------------------- 8. Rigueur : fuite + ablation
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Text Mining" });
  s.addText("Rigueur expérimentale : fuite et rôle du sujet", { placeholder: "title" });
  s.addNotes("Les en-têtes contiennent le nom du groupe : sans nettoyage, le score est artificiellement élevé. Le sujet aide même sur les discussions jamais vues à l'entraînement.");
  s.addImage({ path: FIG("03_confusion_matrices.png"), x: 0.6, y: 1.4, w: 7.2, h: 2.92 });
  s.addText("Matrices de confusion normalisées (NB à gauche, KNN à droite)", { x: 0.6, y: 4.35, w: 7.2, h: 0.3, fontSize: 11, color: SLATE, margin: 0, isTextBox: true });
  const lk = D.leakage, ab = D.ablation;
  card(s, 8.2, 1.4, 4.5, 2.5, "FDECE8");
  s.addText([{ text: "Fuite par les en-têtes", options: { bold: true, fontSize: 16, breakLine: true } },
             { text: f3(lk[0].accuracy) + " → " + f3(lk[1].accuracy), options: { bold: true, fontSize: 30, color: RUST, fontFace: "Cambria", breakLine: true } },
             { text: "accuracy brute vs nettoyée : les scores sur le corpus brut mesurent surtout les métadonnées", options: { fontSize: 13 } }],
    { x: 8.45, y: 1.55, w: 4.0, h: 2.25, color: "2D3748", valign: "top", margin: 0, isTextBox: true });
  card(s, 8.2, 4.15, 4.5, 2.5, "E6F2EF");
  s.addText([{ text: "Apport du sujet (discussions nouvelles)", options: { bold: true, fontSize: 16, breakLine: true } },
             { text: f3(ab[0]["accuracy (discussions nouvelles)"]) + " → " + f3(ab[1]["accuracy (discussions nouvelles)"]), options: { bold: true, fontSize: 30, color: TEAL, fontFace: "Cambria", breakLine: true } },
             { text: "le gain persiste hors chevauchement train/test : le sujet résume la discussion", options: { fontSize: 13 } }],
    { x: 8.45, y: 4.3, w: 4.0, h: 2.25, color: "2D3748", valign: "top", margin: 0, isTextBox: true });
  s.addText("31,5 % des messages de test appartiennent à une discussion déjà vue à l'entraînement : contrôle indispensable.",
    { x: 0.6, y: 4.9, w: 7.2, h: 1.0, fontSize: 15, color: "2D3748", valign: "top", margin: 0, isTextBox: true });

  // ---------------------------------------------------------------- 9. Clustering
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Text Mining" });
  s.addText("Découverte de sujets : K-means, CAH et un sujet caché", { placeholder: "title" });
  s.addNotes("Les étiquettes ne servent qu'à évaluer. Le cluster Waco montre que le clustering trouve des sujets que les 20 étiquettes ne contiennent pas.");
  s.addImage({ path: FIG("04_tsne_clusters.png"), x: 0.6, y: 1.4, w: 7.4, h: 3.0 });
  const ks = D.ksel;
  s.addChart(pres.charts.LINE, [{ name: "ARI", labels: ks.map((r) => String(r.k)), values: ks.map((r) => r.ARI) },
                                { name: "NMI", labels: ks.map((r) => String(r.k)), values: ks.map((r) => r.NMI) }],
    { ...chartBase(), x: 0.6, y: 4.5, w: 7.4, h: 2.3, chartColors: [AMBER, SLATE], showValue: false, showLegend: true, legendPos: "r",
      legendFontFace: "+mn-lt", legendFontSize: 11, lineSize: 2, lineDataSymbolSize: 6, showTitle: true, title: "Accord avec les 20 thématiques selon k (max ARI à k = 20)", valAxisMinVal: 0 });
  const cr = D.clust_rep, cah = D.cah;
  await iconRow(s, 8.4, 1.5, 4.4, fa.FaLayerGroup, "K-means k = 20", "ARI " + f3(cr[0].ARI) + " (TF-IDF+LSA) → " + f3(cr[1].ARI) + " avec Word2Vec");
  await iconRow(s, 8.4, 2.8, 4.4, fa.FaSitemap, "CAH Ward (2 000 msg)", "ARI " + f3(cah[0]["ARI (20)"]) + " < K-means " + f3(cah[4]["ARI (20)"]) + " ; lien simple : effet de chaîne", TEAL);
  await iconRow(s, 8.4, 4.1, 4.4, fa.FaLightbulb, "Sujet découvert", "un cluster isole l'affaire de Waco (fbi, batf, koresh) : absent des étiquettes", RUST);
  await iconRow(s, 8.4, 5.4, 4.4, fa.FaExclamationTriangle, "Limite", "2 clusters « fourre-tout » de messages courts et génériques", SLATE);

  // ---------------------------------------------------------------- 10. LLM vs classique
  pres.addSection({ title: "LLMs et agent" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "LLMs et agent" });
  s.addText("Classique vs LLM vs hybride", { placeholder: "title" });
  s.addNotes('Même échantillon de 200 messages pour toutes les méthodes, température 0. Résultat négatif assumé : le few-shot dégrade un modèle 3B.');
  if (D.llm) {
    const L = D.llm;
    s.addChart(pres.charts.BAR, [{ name: "Accuracy", labels: L.map((r) => r["méthode"].replace("zero-shot + descriptions", "+ descriptions").replace("Hybride NB top-3 + LLM", "Hybride NB top-3 → LLM").replace(" (TF-IDF)", "")), values: L.map((r) => r.accuracy) }],
      { ...chartBase(), x: 0.6, y: 1.4, w: 7.6, h: 5.3, barDir: "bar", chartColors: [SLATE, SLATE, AMBER, AMBER, AMBER, TEAL], showLegend: false,
        showTitle: true, title: "Accuracy sur 200 messages du test (10 par classe) — Qwen2.5-3B, T = 0", valAxisMaxVal: 1, valAxisMinVal: 0, dataLabelFormatCode: "0.00", catAxisOrientation: "maxMin" });
  }
  s.addText([
    { text: "Le petit LLM ne remplace pas un classifieur supervisé", options: { bold: true, breakLine: true } },
    { text: "Zero-shot 0,36 ; descriptions 0,395", options: { bullet: true, breakLine: true } },
    { text: "Few-shot 0,23 : prompt trop long pour un modèle 3B (31 réponses invalides)", options: { bullet: true, breakLine: true } },
    { text: "Hybride 0,58 : restreindre aux 3 choix de NB aide beaucoup… mais reste sous NB seul", options: { bullet: true, breakLine: true } },
    { text: "Le LLM sert plutôt à résumer, expliquer et dialoguer", options: { bullet: true, color: TEAL } }], { x: 8.6, y: 1.5, w: 4.1, h: 5.1, fontSize: 15, color: "2D3748", valign: "top", margin: 0, isTextBox: true, objectName: "llm_comment" });

  // ---------------------------------------------------------------- 11. Température + RAG
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "LLMs et agent" });
  s.addText("Températures et RAG", { placeholder: "title" });
  s.addNotes("T = 0 pour tout ce qui doit être reproductible ; RAG : le LLM ne répond qu'à partir des messages retrouvés.");
  if (D.temperature) {
    const Tt = D.temperature;
    s.addChart(pres.charts.LINE, [
        { name: "Stabilité (Jaccard)", labels: Tt.map((r) => String(r.T)), values: Tt.map((r) => r["stabilité (Jaccard)"]) },
        { name: "Couverture mots-clés", labels: Tt.map((r) => String(r.T)), values: Tt.map((r) => r["couverture mots-clés"]) },
        { name: "Fidélité thématique", labels: Tt.map((r) => String(r.T)), values: Tt.map((r) => r["fidélité thématique"]) }],
      { ...chartBase(), x: 0.6, y: 1.4, w: 6.2, h: 5.2, chartColors: [INK, AMBER, TEAL], showValue: false, showLegend: true, legendPos: "b",
        legendFontFace: "+mn-lt", legendFontSize: 11, lineSize: 2, lineDataSymbolSize: 7, showTitle: true, title: "Résumés de 6 discussions × 3 exécutions par température", valAxisMinVal: 0, valAxisMaxVal: 1 });
  }
  if (D.retrieval) {
    const R = D.retrieval;
    s.addChart(pres.charts.BAR, [{ name: "P@5", labels: R.map((r) => r.index.replace(" (lexical)", "").replace(" (moy. IDF)", "").replace("Embeddings nomic (sémantique)", "nomic-embed").replace("Hybride RRF (TF-IDF + nomic)", "Hybride RRF")), values: R.map((r) => r["P@5 (thématique)"]) }],
      { ...chartBase(), x: 7.1, y: 1.4, w: 5.6, h: 3.2, barDir: "col", chartColors: [SLATE, SLATE, AMBER, TEAL], showLegend: false,
        showTitle: true, title: "Recherche pour le RAG : P@5 (requête = sujet)", valAxisMaxVal: 1, valAxisMinVal: 0, dataLabelFormatCode: "0.00" });
  }
  s.addText([
    { text: "T = 0 retenu : stabilité 0,79 → 0,21 et fidélité 0,89 → 0,67 quand T monte", options: { bullet: true, breakLine: true } },
    { text: "RAG : sources toujours de la bonne thématique, aucun identifiant inventé", options: { bullet: true } }], { x: 7.1, y: 4.8, w: 5.6, h: 1.9, fontSize: 14, color: "2D3748", valign: "top", margin: 0, isTextBox: true });

  // ---------------------------------------------------------------- 12. Agent architecture
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "LLMs et agent" });
  s.addText("Agent de synthèse de discussions", { placeholder: "title" });
  s.addNotes('Le LLM décide lui-même des outils ; le code vérifie les identifiants et complète si besoin. Les appels forcés sont marqués comme tels dans le journal.');
  const ag = [["Garde-fous", "règles + LLM : hors périmètre, données personnelles", fa.FaShieldAlt, RUST],
              ["Planification", "le LLM écrit un plan d'appels", fa.FaMap, SLATE],
              ["Action", "le LLM choisit outils et arguments (LangChain bind_tools)", fa.FaTools, AMBER],
              ["Vérification", "résultats produits ? ids réellement retrouvés ? sinon relance / appel forcé", fa.FaCheckCircle, TEAL],
              ["Réponse", "fiche sourcée : thème, résumé, sources, discussions voisines", fa.FaFileAlt, INK]];
  for (let i = 0; i < ag.length; i++) {
    const y = 1.45 + i * 1.08;
    s.addShape(pres.shapes.OVAL, { x: 0.6, y, w: 0.75, h: 0.75, fill: { color: ag[i][3] }, line: { color: ag[i][3] } });
    s.addImage({ data: await icon(ag[i][2], "FFFFFF"), x: 0.78, y: y + 0.18, w: 0.39, h: 0.39 });
    s.addText([{ text: (i + 1) + ". " + ag[i][0], options: { bold: true, fontSize: 16, color: INK, breakLine: true } },
               { text: ag[i][1], options: { fontSize: 14, color: "4A5568" } }],
      { x: 1.55, y: y - 0.05, w: 5.4, h: 0.95, valign: "top", margin: 0, isTextBox: true });
  }
  card(s, 7.3, 1.45, 5.4, 5.2, "F3F5F8");
  s.addText("5 outils issus du projet", { x: 7.6, y: 1.6, w: 4.9, h: 0.5, fontSize: 18, bold: true, color: INK, fontFace: "Cambria", margin: 0, isTextBox: true });
  s.addText([
    { text: "search_messages — TF-IDF + embeddings fusionnés (RRF)", options: { bullet: true, breakLine: true } },
    { text: "classify_topic — Naïve Bayes / KNN du chapitre 02", options: { bullet: true, breakLine: true } },
    { text: "summarize_messages — résumé par Qwen2.5", options: { bullet: true, breakLine: true } },
    { text: "find_similar_discussions — similarité des fils", options: { bullet: true, breakLine: true } },
    { text: "get_topic_overview — statistiques du corpus", options: { bullet: true, breakLine: true } },
    { text: "Chaque étape est journalisée en JSON (arguments, sortie, durée, autonome ou forcé) et affichée en direct dans l'application.", options: { breakLine: false, color: TEAL } }],
    { x: 7.6, y: 2.2, w: 4.9, h: 4.3, fontSize: 14, color: "2D3748", paraSpaceAfter: 8, valign: "top", margin: 0, isTextBox: true });

  // ---------------------------------------------------------------- 13. Agent eval
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "LLMs et agent" });
  s.addText("Évaluation de l'agent : 16 scénarios", { placeholder: "title" });
  s.addNotes("Un bug trouvé pendant l'évaluation (sources vides après relance) a été corrigé puis l'évaluation relancée. Limite principale : moins de la moitié des appels autonomes sont valides.");
  if (D.agent) {
    const A = D.agent; const g = (k) => A.find((r) => r.index === k) || {};
    const rows = [["taux de réussite global", "Réussite globale"], ["réussite — dans le périmètre", "Réussite (13 sujets)"],
                  ["refus correct — hors périmètre", "Refus corrects (3)"], ["thème correct (20 classes)", "Thème correct"]];
    s.addChart(pres.charts.BAR, [
        { name: "Agent (outils)", labels: rows.map((r) => r[1]), values: rows.map((r) => Number(g(r[0])["Agent (outils)"] || 0)) },
        { name: "LLM seul", labels: rows.map((r) => r[1]), values: rows.map((r) => Number(g(r[0])["Sans agent (LLM seul)"] || 0)) }],
      { ...chartBase(), x: 0.6, y: 1.4, w: 7.4, h: 5.3, barDir: "col", chartColors: [TEAL, "CBD5E0"], showLegend: true, legendPos: "b",
        legendFontFace: "+mn-lt", legendFontSize: 11, showTitle: true, title: "Agent vs même LLM sans outils", valAxisMaxVal: 1.15, valAxisMinVal: 0, valAxisHidden: true, valGridLine: { style: "none" }, dataLabelFormatCode: "0%" });
    stat(s, 8.4, 1.5, 4.3, pct(g("rappel des outils (autonome)")["Agent (outils)"]), "rappel des outils requis appelés de façon autonome", AMBER);
    stat(s, 8.4, 3.0, 4.3, fr(Number(g("sources vérifiables / réponse")["Agent (outils)"]).toFixed(1)) + " vs " + fr(Number(g("sources vérifiables / réponse")["Sans agent (LLM seul)"]).toFixed(1)), "sources vérifiables par réponse (agent vs LLM seul)", TEAL);
    stat(s, 8.4, 4.5, 4.3, Number(g("temps moyen (s)")["Agent (outils)"]).toFixed(0) + " s", "temps moyen par scénario (GPU RTX 4050)");
  }
  s.addText(AGENT_NOTE, { x: 8.4, y: 6.0, w: 4.3, h: 0.9, fontSize: 12, color: "4A5568", valign: "top", margin: 0, isTextBox: true });

  // ---------------------------------------------------------------- 14. Application
  pres.addSection({ title: "Application et Web Analytics" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Application et Web Analytics" });
  s.addText("L'application : 8 pages, 100 % locale", { placeholder: "title" });
  s.addNotes("Passer à la démonstration : recherche, ouverture d'une discussion, agent, tableau de bord.");
  const shots = ["explorer.jpg", "agent.jpg"].filter((f) => fs.existsSync(SHOT(f)));
  shots.forEach((f, i) => {
    s.addImage({ path: SHOT(f), x: 0.6 + i * 6.15, y: 1.45, w: 5.95, h: 3.72, sizing: { type: "contain", w: 5.95, h: 3.72 } });
  });
  s.addText([{ text: "Explorer · Rechercher (lexical / sémantique) · Classer (NB, KNN, LLM, hybride) · Clusters · Assistant RAG · Agent (journal en direct, note) · Tableau de bord", options: {} }],
    { x: 0.6, y: 5.45, w: 12.1, h: 0.6, fontSize: 15, color: "2D3748", margin: 0, isTextBox: true });
  s.addText("Chaque action génère un événement anonyme (SQLite) : page_view, search, click_result, thread_view, click_suggestion, classify, agent_launch, tool_call, agent_rating…",
    { x: 0.6, y: 6.05, w: 12.1, h: 0.7, fontSize: 13, color: SLATE, margin: 0, isTextBox: true });

  // ---------------------------------------------------------------- 15. Web Analytics
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Application et Web Analytics" });
  s.addText("Web Analytics : indicateurs d'usage", { placeholder: "title" });
  s.addNotes('Insister sur le fait que les données sont simulées : on valide la chaîne de calcul, pas un comportement réel.');
  if (D.kpis) {
    const K = D.kpis;
    stat(s, 0.6, 1.5, 2.9, pct(K.interaction_rate, 1), "taux d'interaction (sessions avec ≥ 1 action active)", TEAL);
    stat(s, 3.6, 1.5, 2.9, pct(K.search_ctr, 1), "CTR des recherches", INK);
    stat(s, 0.6, 3.1, 2.9, pct(K.suggestion_ctr, 1), "CTR des discussions voisines", AMBER);
    stat(s, 3.6, 3.1, 2.9, pct(K.zero_result_rate, 1), "recherches sans résultat", RUST);
    stat(s, 0.6, 4.7, 2.9, fr(K.agent_avg_rating) + " / 5", "note moyenne de l'agent", INK);
    stat(s, 3.6, 4.7, 2.9, String(K.sessions), "sessions : 400 simulées sur 30 jours + 5 réelles", SLATE);
    const tt = D.top_topics.slice().reverse();
    s.addChart(pres.charts.BAR, [{ name: "Vues", labels: tt.map((r) => r.topic), values: tt.map((r) => r.views) }],
      { ...chartBase(), x: 6.8, y: 1.4, w: 5.9, h: 4.6, barDir: "bar", chartColors: [SLATE], showLegend: false,
        showTitle: true, title: "Thématiques les plus consultées", valAxisHidden: true, valGridLine: { style: "none" } });
    s.addText("Données simulées : elles valident la chaîne collecte → KPI, pas un comportement réel. Les statistiques du corpus sont séparées des indicateurs d'usage.",
      { x: 6.8, y: 6.1, w: 5.9, h: 0.8, fontSize: 12, color: SLATE, valign: "top", margin: 0, isTextBox: true });
  }

  // ---------------------------------------------------------------- 16. Conclusion
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
  s.addText("Conclusion et perspectives", { placeholder: "title" });
  s.addNotes('Trois messages : prétraitement rigoureux, LLM utile quand il est guidé par des outils, Web Analytics opérationnel.');
  s.addText([
    { text: CONCLUSION_LINE, options: { breakLine: true } },
    { text: "Perspectives : modèle plus grand, anonymisation des noms propres, vrais utilisateurs, BERTopic, forums modernes.", options: { color: AMBER, fontSize: 16 } }],
    { placeholder: "body" });
  [["0,781", "accuracy Naïve Bayes (20 classes)"], ["15 / 16", "scénarios réussis par l'agent"], ["100 %", "local : Ollama, aucune donnée envoyée"]].forEach((k, i) => {
    s.addText(k[0], { x: 0.8 + i * 3.9, y: 5.35, w: 3.6, h: 0.6, fontSize: 30, bold: true, color: AMBER, fontFace: "Cambria", margin: 0, isTextBox: true });
    s.addText(k[1], { x: 0.8 + i * 3.9, y: 5.95, w: 3.6, h: 0.4, fontSize: 14, color: "FFFFFF", margin: 0, isTextBox: true });
  });
  s.addText("Démonstration de l'application →", { x: 0.8, y: 6.65, w: 11.7, h: 0.4, fontSize: 16, color: "FFFFFF", italic: true, margin: 0, isTextBox: true });

  await pres.writeFile({ fileName: OUT });
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(OUT, THEME);
  console.log("écrit", OUT);
})();
