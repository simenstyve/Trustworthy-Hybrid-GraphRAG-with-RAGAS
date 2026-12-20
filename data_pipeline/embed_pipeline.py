"""
OBJECTIF :
Pipeline d'embedding modulaire et réutilisable.
Ce module permet de générer les embeddings soit :
1. à partir de chunks déjà calculés (option propre pour l'orchestration),
2. soit directement à partir du CSV préparé.

Il sauvegarde :
- data/processed/embeddings.npy
- data/processed/embeddings_meta.pkl
"""

# services/embed_pipeline.py
from __future__ import annotations
from data_pipeline.text_builder import ProjectTextBuilder


import os
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from data_pipeline.chunker import ProjectChunker


def run_embeddings_from_chunks(
    all_chunks: list[str],
    metadata: list[dict],
    resume: bool = True,
    embeddings_path: str = "data/processed/embeddings.npy",
    meta_path: str = "data/processed/embeddings_meta.pkl",
    model_name = "paraphrase-multilingual-MiniLM-L12-v2",
) -> np.ndarray:
    """Génère les embeddings à partir de chunks déjà construits."""

    print(f"🔄 Embedding avec {model_name}...")
    os.makedirs("data/processed/checkpoints", exist_ok=True)

    # Si embeddings déjà présents et resume=True
    if resume and os.path.exists(embeddings_path):
        print("📍 Checkpoint trouvé, chargement embeddings existants...")
        embeddings = np.load(embeddings_path)
        print(f"✅ Embeddings chargés : {embeddings.shape}")
        return embeddings

    # Chargement du modèle
    model = SentenceTransformer(model_name)

    # Génération des embeddings
    embeddings = model.encode(
        all_chunks,
        batch_size=64,          # ⚡ gros gain
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True  # 🔥 très important pour similarity
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    # Sauvegarde embeddings
    np.save(embeddings_path, embeddings)

    # Sauvegarde métadonnées embedding
    full_meta = {
        "embeddings_shape": embeddings.shape,
        "total_chunks": len(all_chunks),
        "dimension": embeddings.shape[1],
        "model": model_name,
        "metadata": metadata,
        "all_chunks": all_chunks,
        "sample_chunks": all_chunks[:3],
    }
    with open(meta_path, "wb") as f:
        pickle.dump(full_meta, f)

    print("🎉 EMBEDDINGS SAVED !")
    print(f"📁 {embeddings_path} : {embeddings.shape}")
    print(f"📁 {meta_path} : {len(metadata)} métadonnées")
    return embeddings


def full_pipeline(
    csv_path: str = "data/processed/aiddata_processed_ppd.csv",
    resume: bool = True,
) -> np.ndarray:
    """Pipeline complet local : CSV → chunking → embeddings."""



    print("🧱 Construction of documents...")
    builder = ProjectTextBuilder()
    docs = builder.build_all(df, show_progress=False)

    print("✂️ Chunking with ProjectChunker...")
    chunker = ProjectChunker(chunk_size=450, chunk_overlap=70)
    all_chunks, metadata = chunker.chunk_documents(docs)
    print(f"✅ {len(all_chunks)} chunks")

    return run_embeddings_from_chunks(
        all_chunks=all_chunks,
        metadata=metadata,
        resume=resume,
    )


if __name__ == "__main__":
    full_pipeline()