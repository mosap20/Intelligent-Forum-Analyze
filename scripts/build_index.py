"""Construit l'index sémantique ChromaDB de tout le corpus (RAG + recherche de l'agent).

Usage : python -m scripts.build_index
"""
import time

from src.data_loader import load_corpus
from src.rag import build_index, index_size

if __name__ == "__main__":
    t0 = time.time()
    df = load_corpus()
    build_index(df, batch=64)
    print(f"Index : {index_size()} messages en {time.time() - t0:.0f}s")
