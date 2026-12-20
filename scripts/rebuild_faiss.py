from data_pipeline.index_builder import FAISSIndexBuilder


def main():
    builder = FAISSIndexBuilder(
        dimension=384,
        batch_size=5000,
        hnsw_m=32,
        ef_construction=200,
        ef_search=64,
    )

    builder.build_and_save_from_files(
        embeddings_path="data/processed/evidence_embeddings.npy",
        meta_path="data/processed/evidence_embeddings_meta.pkl",
        index_path="data/processed/evidence_faiss.bin",
        docstore_path="data/processed/evidence_docstore.pkl",
    )


if __name__ == "__main__":
    main()
