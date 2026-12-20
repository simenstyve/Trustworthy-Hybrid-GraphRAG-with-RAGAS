"""
OBJECTIF :
Pipeline d'ingestion PPD2 complet et modulaire.

CSV brut
→ CSV préparé
→ TextBuilder
→ Chunker
→ Neo4j ingestion
→ Risk/Evidence graph
→ Evidence export
→ Evidence embeddings
→ Evidence FAISS

Artifacts produits :
- data/processed/aiddata_processed_ppd.csv
- data/processed/docstore.pkl
- data/processed/faiss_index.bin
- data/processed/embeddings.npy
- data/processed/chunks.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import re

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from data_pipeline.csv_loader import PPD2DataPrep
from data_pipeline.text_builder import ProjectTextBuilder
from data_pipeline.chunker import ProjectChunker
from data_pipeline.index_builder import FAISSIndexBuilder
from data_pipeline.embed_pipeline import run_embeddings_from_chunks





def normalize_year(value):
    if pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        year = int(value)
        return year if 1950 <= year <= 2035 else None

    value = str(value).strip()

    try:
        dt = pd.to_datetime(value, errors="coerce")
        if pd.notna(dt):
            year = int(dt.year)
            if 1950 <= year <= 2035:
                return year
    except:
        pass

    match = re.search(r"\b(19|20)\d{2}\b", value)

    if match:
        year = int(match.group(0))
        if 1950 <= year <= 2035:
            return year

    return None


# =========================================================
# PIPELINE STATS
# =========================================================

@dataclass
class PipelineStats:
    n_projects: int
    n_chunks: int
    n_vectors: int
    duration_seconds: float


# =========================================================
# MAIN PIPELINE
# =========================================================

def run_ingestion_pipeline(
    raw_csv_path: str = "data/raw/aiddata_ppd_v2.0.csv",
    processed_csv_path: str = "data/processed/aiddata_processed_ppd.csv",
    output_dir: str = "output",
    resume: bool = True,
    dry_run: int | None = None,
    use_preprocessed: bool = False,
    trigger_neo4j: bool = True,
) -> PipelineStats:

    t0 = time.time()

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_dir = Path("data/processed")
    processed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("🚀 FULL RAG PIPELINE: Vectors + KG")
    print("=" * 70)

    # =====================================================
    # STEP 1 — DATA PREPARATION
    # =====================================================

    print("\n📥 [1/7] Data preparation...")

    processed_csv = Path(processed_csv_path)

    prepper = PPD2DataPrep(
        raw_path=Path(raw_csv_path),
        processed_path=processed_csv,
    )

    # =====================================================
    # LOAD DATA
    # =====================================================

    if use_preprocessed and processed_csv.exists():

        print(f"📄 Loading preprocessed CSV: {processed_csv}")

        aiddata_processed_ppd = pd.read_csv(
            processed_csv
        )

    else:

        print(f"🧱 Loading raw CSV: {raw_csv_path}")

        aiddata_processed_ppd = prepper.prepare()

    print("\n📄 DATAFRAME COLUMNS:")
    print(sorted(aiddata_processed_ppd.columns.tolist()))


    # =====================================================
    # TEMPORAL COLUMN NORMALIZATION
    # =====================================================

    column_aliases = {

        "eval_year": [
            "eval_year",
            "evalyear",
            "evaluation_year",
            "evaluationyear",
            "evaluation_date",
        ],

        "start_year": [
            "start_year",
            "startyear",
            "start_date",
            "project_start_date",
        ],
    }

    for target_col, aliases in column_aliases.items():

        source_col = next(
            (
                col
                for col in aliases
                if col in aiddata_processed_ppd.columns
            ),
            None,
        )

        if source_col:

            aiddata_processed_ppd[target_col] = (
                aiddata_processed_ppd[source_col]
                .apply(normalize_year)
            )

        else:

            aiddata_processed_ppd[target_col] = None


    total_projects = len(aiddata_processed_ppd)

    print(
        "📅 Temporal coverage | "
        f"start_year={aiddata_processed_ppd['start_year'].notna().sum():,} "
        f"({aiddata_processed_ppd['start_year'].notna().mean():.1%}) | "
        f"eval_year={aiddata_processed_ppd['eval_year'].notna().sum():,} "
        f"({aiddata_processed_ppd['eval_year'].notna().mean():.1%})"
    )

    print(
        f"✅ {total_projects:,} projects ready"
    )

    # =====================================================
    # STEP 2 — STRUCTURED TEXT BUILDING
    # =====================================================

    print("\n📄 [2/7] Structured text building...")

    text_builder = ProjectTextBuilder()

    docs = text_builder.build_all(
        aiddata_processed_ppd
    )

    print(f"✅ {len(docs):,} structured documents")

    # =====================================================
    # STEP 3 — SEMANTIC CHUNKING
    # =====================================================

    print("\n✂️ [3/7] Semantic chunking...")

    chunker = ProjectChunker(
        chunk_size=800,
        chunk_overlap=120,
    )

    # IMPORTANT:
    # We now chunk structured semantic documents
    # instead of raw dataframe rows.
    all_chunks, metadata = chunker.chunk_documents(
        docs
    )

    print(f"✅ {len(all_chunks):,} chunks created")

    # =====================================================
    # STEP 4 — EMBEDDINGS
    # =====================================================

    print("\n🔢 [4/7] Embedding generation...")

    embeddings = run_embeddings_from_chunks(
        all_chunks=all_chunks,
        metadata=metadata,
        resume=resume,
    )

    print(
        f"✅ Embeddings shape: {embeddings.shape}"
    )

    # =====================================================
    # STEP 5 — FAISS INDEX + ARTIFACTS
    # =====================================================
    print("\n🔍 [5/7] FAISS indexing + artifact export...")

    chunks_json_path = processed_dir / "chunks.json"
    projects_csv_path = processed_dir / "aiddata_processed_ppd.csv"

    # Save Cleaned CSV
    prepper.save(aiddata_processed_ppd)

    # FIX 1: Build and save the PRIMARY FAISS Index from memory chunks
    # This prevents your retriever from running blind on standard project contexts
    primary_index_path = processed_dir / "faiss_index.bin"
    primary_docstore_path = processed_dir / "docstore.pkl"

    print("   🧱 Building Primary FAISS index for document store...")
    primary_builder = FAISSIndexBuilder(dimension=embeddings.shape[1])
    primary_builder.build_and_save_from_memory(
        embeddings=embeddings,
        all_chunks=all_chunks,
        metadata=metadata,
        index_path=str(primary_index_path),
        docstore_path=str(primary_docstore_path),
    )

    # Export chunks for Neo4j consumption JSON
    chunks_export = []
    for idx, (chunk, meta) in enumerate(zip(all_chunks, metadata)):
        raw_project_id = meta.get("project_id")
        try:
            clean_project_id = str(int(float(raw_project_id)))
        except Exception:
            clean_project_id = str(raw_project_id)

        chunks_export.append({
            "chunk_id": f"chunk_{idx}",
            "chunk_index": meta.get("chunk_index", idx),
            "project_id": clean_project_id,
            "title": str(meta.get("project_title", "")),
            "text": str(chunk),
            "country": str(meta.get("country", "Unknown")),
            "sector": str(meta.get("sector", "Unknown")),
            "donor": str(meta.get("donor", "Unknown")),
            "rating": float(meta.get("rating", 0) or 0),
            "start_year": meta.get("start_year"),
            "eval_year": meta.get("eval_year"), # Aligned key property
        })

    with open(chunks_json_path, "w", encoding="utf-8") as f:
        json.dump(chunks_export, f, ensure_ascii=False, indent=2)

    print("\n✅ Primary Artifacts exported:")
    print(f"   📄 CSV           : {projects_csv_path}")
    print(f"   📦 Chunks JSON   : {chunks_json_path}")
    print(f"   🧠 Primary FAISS : {primary_index_path}")
    print(f"   🧱 Primary Store : {primary_docstore_path}")

    # =====================================================
    # STEP 6 — NEO4J INGESTION
    # =====================================================
    if trigger_neo4j:
        print("\n🔗 [6/7] Triggering Neo4j ingestion...")
        try:
            project_root = Path(__file__).resolve().parent.parent
            env = os.environ.copy()
            env["PYTHONPATH"] = str(project_root)

            subprocess.run(
                [
                    sys.executable,
                    "graph_pipeline/neo4j_ingester.py",
                    "--csv-path", str(projects_csv_path),
                    "--chunks-json", str(chunks_json_path),
                ],
                cwd=project_root,
                env=env,
                capture_output=False,
                text=True,
                timeout=300,
                check=True,
            )
            print("✅ Neo4j KG ingestion complete!")

            # =====================================================
            # STEP 7 — EVIDENCE VECTOR INDEX
            # =====================================================
            print("\n🧠 [7/7] Building Evidence FAISS index...")
            evidence_json_path = processed_dir / "evidence_chunks.json"

            if evidence_json_path.exists():
                with open(evidence_json_path, "r", encoding="utf-8") as f:
                    evidence_rows = json.load(f)

                all_evidence = [row["text"] for row in evidence_rows]
                evidence_metadata = [row["metadata"] for row in evidence_rows]

                evidence_embeddings = run_embeddings_from_chunks(
                    all_chunks=all_evidence,
                    metadata=evidence_metadata,
                    resume=False,
                    embeddings_path="data/processed/evidence_embeddings.npy",
                    meta_path="data/processed/evidence_embeddings_meta.pkl",
                )

                evidence_index_path = processed_dir / "evidence_faiss.bin"
                evidence_docstore_path = processed_dir / "evidence_docstore.pkl"

                evidence_index_builder = FAISSIndexBuilder(dimension=evidence_embeddings.shape[1])
                evidence_index_builder.build_and_save_from_memory(
                    embeddings=evidence_embeddings,
                    all_chunks=all_evidence,
                    metadata=evidence_metadata,
                    index_path=str(evidence_index_path),
                    docstore_path=str(evidence_docstore_path),
                )

                print("✅ Evidence vector DB successfully synchronized.")

        except subprocess.CalledProcessError as e:
            print(f"❌ Neo4j failed:\n{e.stderr}")

    # =====================================================
    # FINAL STATS
    # =====================================================

    duration = time.time() - t0

    stats = PipelineStats(
        n_projects=len(aiddata_processed_ppd),
        n_chunks=len(all_chunks),
        n_vectors=embeddings.shape[0],
        duration_seconds=duration,
    )

    print("\n🎉 FULL PIPELINE DONE!")

    print(
        f"📊 Projects: {stats.n_projects:,}"
    )

    print(
        f"📊 Chunks  : {stats.n_chunks:,}"
    )

    print(
        f"📊 Time    : {duration:.1f}s"
    )

    return stats


# =========================================================
# CLI
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Full Hybrid RAG Pipeline"
    )

    parser.add_argument(
        "--no-neo4j",
        action="store_true",
        help="Skip Neo4j ingestion",
    )

    args = parser.parse_args()

    run_ingestion_pipeline(
        trigger_neo4j=not args.no_neo4j
    )