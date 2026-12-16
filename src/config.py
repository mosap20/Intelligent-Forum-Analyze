"""Configuration centrale du projet Intelligent Forum Analyzer (Groupe 6)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
AGENT_LOG_DIR = RESULTS_DIR / "agent_logs"

CORPUS_PATH = DATA_DIR / "corpus.parquet"          # messages nettoyés + anonymisés
THREADS_PATH = DATA_DIR / "threads.parquet"        # discussions (fils) reconstituées
ANALYTICS_DB = DATA_DIR / "analytics.db"           # événements Web Analytics (SQLite)


for _d in (DATA_DIR, MODELS_DIR, FIG_DIR, TABLES_DIR, AGENT_LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- LLM (Ollama, exécution 100 % locale) ---------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

RANDOM_STATE = 42

# --- Thématiques ------------------------------------------------------------
NEWSGROUPS = [
    "alt.atheism", "comp.graphics", "comp.os.ms-windows.misc",
    "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware", "comp.windows.x",
    "misc.forsale", "rec.autos", "rec.motorcycles", "rec.sport.baseball",
    "rec.sport.hockey", "sci.crypt", "sci.electronics", "sci.med", "sci.space",
    "soc.religion.christian", "talk.politics.guns", "talk.politics.mideast",
    "talk.politics.misc", "talk.religion.misc",
]

# Description lisible de chaque thématique (utilisée par l'app et les prompts LLM)
TOPIC_DESCRIPTIONS = {
    "alt.atheism": "atheism, arguments about the existence of God, morality without religion",
    "comp.graphics": "computer graphics, image formats, 3D rendering, graphics software",
    "comp.os.ms-windows.misc": "Microsoft Windows operating system, drivers, configuration",
    "comp.sys.ibm.pc.hardware": "IBM PC hardware, IDE/SCSI disks, motherboards, controllers",
    "comp.sys.mac.hardware": "Apple Macintosh hardware, monitors, upgrades",
    "comp.windows.x": "X Window System, X11, Motif, widgets, Unix GUI programming",
    "misc.forsale": "items for sale, offers, prices, shipping",
    "rec.autos": "cars, automobiles, engines, dealers, driving",
    "rec.motorcycles": "motorcycles, bikes, riding, helmets",
    "rec.sport.baseball": "baseball, teams, players, games, pitching",
    "rec.sport.hockey": "ice hockey, NHL, teams, playoffs",
    "sci.crypt": "cryptography, encryption, Clipper chip, keys, privacy",
    "sci.electronics": "electronics, circuits, components, voltage",
    "sci.med": "medicine, diseases, treatments, doctors, health",
    "sci.space": "space exploration, NASA, orbit, launches, satellites",
    "soc.religion.christian": "Christianity, the Bible, church, faith",
    "talk.politics.guns": "gun control, firearms, the Second Amendment",
    "talk.politics.mideast": "Middle East politics, Israel, Arabs, Armenians, Turkey",
    "talk.politics.misc": "general US politics, government, taxes, the President",
    "talk.religion.misc": "miscellaneous religion debates, cults, morality",
}

# Regroupement en grandes familles (utile pour le clustering et le tableau de bord)
FAMILIES = {
    "comp.graphics": "Informatique", "comp.os.ms-windows.misc": "Informatique",
    "comp.sys.ibm.pc.hardware": "Informatique", "comp.sys.mac.hardware": "Informatique",
    "comp.windows.x": "Informatique",
    "rec.autos": "Loisirs", "rec.motorcycles": "Loisirs",
    "rec.sport.baseball": "Sport", "rec.sport.hockey": "Sport",
    "sci.crypt": "Sciences", "sci.electronics": "Sciences", "sci.med": "Sciences",
    "sci.space": "Sciences",
    "talk.politics.guns": "Politique", "talk.politics.mideast": "Politique",
    "talk.politics.misc": "Politique",
    "alt.atheism": "Religion", "soc.religion.christian": "Religion",
    "talk.religion.misc": "Religion",
    "misc.forsale": "Petites annonces",
}
