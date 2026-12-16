"""Génère les notebooks dans notebooks/ (et les exécute avec --execute).

Usage : python -m scripts.make_notebooks [--execute] [--only 01,02]
"""
import argparse
import time
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

from scripts.nb_01_02 import NB01, NB02
from scripts.nb_03_04 import NB03, NB04
from scripts.nb_05_07 import NB05, NB06, NB07

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS = {
    "01": ("01_corpus_presentation.ipynb", NB01),
    "02": ("02_nlp_preprocessing_vectorization.ipynb", NB02),
    "03": ("03_supervised_classification.ipynb", NB03),
    "04": ("04_clustering_topic_discovery.ipynb", NB04),
    "05": ("05_llm_prompting_rag.ipynb", NB05),
    "06": ("06_agent_evaluation.ipynb", NB06),
    "07": ("07_web_analytics.ipynb", NB07),
}


def build(cells):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(s) if k == "md" else nbformat.v4.new_code_cell(s)
                for k, s in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    keys = args.only.split(",") if args.only else list(NOTEBOOKS)
    for k in keys:
        name, cells = NOTEBOOKS[k]
        nb = build(cells)
        path = NB_DIR / name
        if args.execute:
            t0 = time.time()
            ExecutePreprocessor(timeout=7200, kernel_name="python3").preprocess(
                nb, {"metadata": {"path": str(NB_DIR)}})
            print(f"{name} exécuté en {time.time() - t0:.0f}s")
        nbformat.write(nb, path)
        print("écrit :", path.name)
