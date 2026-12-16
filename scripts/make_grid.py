"""Crée le modèle de grille d'extraction des 20 articles (state_of_the_art/grille_extraction.xlsx)."""
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

OUT = Path(__file__).resolve().parents[1] / "state_of_the_art" / "grille_extraction.xlsx"
HEAD = PatternFill("solid", fgColor="0B4F7C")
SUB = PatternFill("solid", fgColor="E8F1F8")
WHITE = Font(color="FFFFFF", bold=True)
THIN = Border(*(Side(style="thin", color="B7C9D6"),) * 4)
WRAP = Alignment(wrap_text=True, vertical="top")


def header(ws, cols, widths):
    for j, (c, w) in enumerate(zip(cols, widths), 1):
        cell = ws.cell(row=1, column=j, value=c)
        cell.fill, cell.font, cell.alignment, cell.border = HEAD, WHITE, WRAP, THIN
        ws.column_dimensions[cell.column_letter].width = w
    ws.freeze_panes = "B2"
    ws.row_dimensions[1].height = 34


wb = Workbook()

# 1. Grille d'extraction
ws = wb.active
ws.title = "Grille d'extraction"
cols = ["N°", "Référence complète (APA/IEEE)", "Revue", "Quartile (SJR)", "Année", "DOI / lien",
        "Base de données", "Catégorie (classique / DL / LLM…)", "Objectif",
        "Corpus utilisé (source, taille, langue, structure, classes)",
        "Algorithmes (prétraitement, représentation, modèles)",
        "Résultats et performances (métrique = valeur par algorithme)", "Innovation", "Limitations",
        "Lien avec notre projet"]
header(ws, cols, [5, 45, 25, 10, 8, 25, 16, 20, 40, 45, 45, 45, 40, 40, 35])
for i in range(1, 21):
    ws.cell(row=i + 1, column=1, value=i)
    for j in range(1, len(cols) + 1):
        c = ws.cell(row=i + 1, column=j)
        c.alignment, c.border = WRAP, THIN
        if i % 2 == 0:
            c.fill = SUB
    ws.row_dimensions[i + 1].height = 60
dv = DataValidation(type="list", formula1='"Q1,Q2,Q3"', allow_blank=True)
ws.add_data_validation(dv)
dv.add("D2:D21")
dv2 = DataValidation(type="whole", operator="between", formula1="2017", formula2="2026")
ws.add_data_validation(dv2)
dv2.add("E2:E21")

# 2. Journal de sélection
ws2 = wb.create_sheet("Journal de sélection")
header(ws2, ["Base de données", "Date", "Requête exacte", "Filtres (années, type, langue)",
             "Résultats trouvés", "Après lecture titre/résumé", "Écartés", "Motifs d'exclusion",
             "Retenus"], [18, 12, 60, 30, 12, 14, 10, 40, 10])
for r in range(2, 10):
    for j in range(1, 10):
        ws2.cell(row=r, column=j).border = THIN
ws2.cell(row=11, column=1, value="TOTAL").font = Font(bold=True)
for col in "EFGI":
    ws2[f"{col}11"] = f"=SUM({col}2:{col}10)"

# 3. Mots-clés
ws3 = wb.create_sheet("Mots-clés et requête")
header(ws3, ["Axe", "Mot-clé principal", "Synonymes / variantes (anglais)"], [16, 30, 80])
rows = [
    ("Tâche", "text classification", '"document classification", "topic classification", "text categorization"'),
    ("Tâche", "topic discovery", '"topic modeling", "topic modelling", "topic detection", "topic extraction"'),
    ("Tâche", "document clustering", '"text clustering", "k-means", "hierarchical clustering"'),
    ("Tâche", "discussion summarization", '"thread summarization", "forum summarization", "conversation summarization"'),
    ("Données", "20 Newsgroups", '"20newsgroups", "20NG", "newsgroup"'),
    ("Données", "online forums", '"online discussion", "discussion forum", "discussion thread", "Usenet", "community question answering"'),
    ("Méthodes", "classical ML", '"naive Bayes", "k-nearest neighbors", "KNN", "TF-IDF", "Word2Vec", "word embeddings"'),
    ("Méthodes", "LLM", '"large language model", "LLM", "retrieval-augmented generation", "RAG", "LLM agent", "tool use"'),
    ("Application", "exploration platform", '"recommendation", "information retrieval", "semantic search", "web analytics"'),
]
for i, r in enumerate(rows, 2):
    for j, v in enumerate(r, 1):
        c = ws3.cell(row=i, column=j, value=v)
        c.alignment, c.border = WRAP, THIN
ws3.cell(row=13, column=1, value="Requête finale :").font = Font(bold=True)
ws3.cell(row=14, column=1, value="(à recopier ici après test dans les bases, voir requete_recherche.md)")

OUT.parent.mkdir(exist_ok=True)
wb.save(OUT)
print("écrit :", OUT)
