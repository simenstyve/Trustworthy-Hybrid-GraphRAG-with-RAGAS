"""
OBJECTIF :
Construire et sauvegarder un index FAISS HNSW persistant à partir
des embeddings déjà générés, sans refaire le chargement CSV,
le chunking ni les embeddings.

Pourquoi HNSW ?
---------------
IndexFlatIP effectue une recherche exacte en comparant la requête
avec tous les vecteurs.

HNSW (Hierarchical Navigable Small World) utilise un graphe
de proximité pour effectuer une recherche ANN
(Approximate Nearest Neighbour).

Avantages :
- Latence plus faible lorsque le nombre de vecteurs augmente
- Très bon recall
- Pas de phase de training contrairement à IVF
- Bon choix pour un système RAG interactif

Trade-off :
- Recherche approximative
- Consomme davantage de mémoire RAM que Flat
- Nécessite le tuning de M, efConstruction et efSearch

Les embeddings sont normalisés.

Donc :

    cosine_similarity(a, b)
        ==
    inner_product(a, b)

Fichiers produits :
- data/processed/faiss_index.bin
- data/processed/docstore.pkl

Ce module peut fonctionner :

1. directement avec :
       embeddings
       chunks
       metadata

2. à partir de :
       embeddings.npy
       embeddings_meta.pkl
"""

from __future__ import annotations

import gc
import os
import pickle

from pathlib import Path
from typing import Any

import faiss
import numpy as np


# =============================================================================
# FAISS HNSW INDEX BUILDER
# =============================================================================

class FAISSIndexBuilder:
    """
    Construit et persiste un index FAISS HNSW
    utilisant la cosine similarity.

    Les embeddings sont normalisés puis comparés
    avec Inner Product.

    Architecture :

        Documents
            ↓
        Chunks
            ↓
        Embeddings normalisés
            ↓
        FAISS HNSW
            ↓
        ANN Search
            ↓
        Top-K candidates
            ↓
        Reranking
            ↓
        RAG
    """

    # =========================================================================
    # INITIALISATION
    # =========================================================================

    def __init__(
        self,
        dimension: int = 384,
        batch_size: int = 5000,

        # -----------------------------------------------------
        # HNSW CONFIGURATION
        # -----------------------------------------------------

        hnsw_m: int = 32,

        ef_construction: int = 200,

        ef_search: int = 64,
    ):
        """
        Parameters
        ----------

        dimension:
            Dimension des embeddings.

        batch_size:
            Nombre de vecteurs ajoutés à FAISS
            par batch.

        hnsw_m:
            Nombre approximatif de connexions
            par nœud dans le graphe HNSW.

            Plus M est élevé :
                recall ↑
                mémoire ↑
                construction plus lente

            Valeur courante :
                16 - 48

            Ici :
                32

        ef_construction:
            Nombre de candidats explorés pendant
            la construction du graphe.

            Plus la valeur est élevée :
                qualité du graphe ↑
                temps d'indexation ↑

            Ici :
                200

        ef_search:
            Nombre de candidats explorés pendant
            la recherche.

            Plus la valeur est élevée :
                recall ↑
                latency ↑

            Ici :
                64
        """

        self.dimension = dimension

        self.batch_size = batch_size

        self.hnsw_m = hnsw_m

        self.ef_construction = (
            ef_construction
        )

        self.ef_search = (
            ef_search
        )


    # =========================================================================
    # VECTOR PREPARATION
    # =========================================================================

    def _prepare_vectors(
        self,
        embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Force un format compatible FAISS :

        - float32
        - tableau 2D
        - C-contiguous
        - dimension correcte
        """

        vectors = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        # ---------------------------------------------------------------------
        # CHECK DIMENSIONS
        # ---------------------------------------------------------------------

        if vectors.ndim != 2:

            raise ValueError(
                (
                    "Embeddings invalides : "
                    "attendu tableau 2D, "
                    f"reçu shape={vectors.shape}"
                )
            )

        # ---------------------------------------------------------------------
        # CHECK EMBEDDING SIZE
        # ---------------------------------------------------------------------

        if vectors.shape[1] != self.dimension:

            raise ValueError(
                (
                    "Dimension incohérente : "
                    f"attendu {self.dimension}, "
                    f"reçu {vectors.shape[1]}"
                )
            )

        # ---------------------------------------------------------------------
        # FAISS EXPECTS CONTIGUOUS FLOAT32
        # ---------------------------------------------------------------------

        vectors = np.ascontiguousarray(
            vectors,
            dtype=np.float32,
        )

        return vectors


    # =========================================================================
    # BUILD HNSW INDEX
    # =========================================================================

    def build_index(
        self,
        embeddings: np.ndarray,
    ) -> faiss.Index:
        """
        Construit un index FAISS HNSW
        utilisant Inner Product.

        Comme les embeddings sont normalisés :

            Inner Product ~= Cosine Similarity
        """

        # ---------------------------------------------------------------------
        # PREPARE VECTORS
        # ---------------------------------------------------------------------

        vectors = self._prepare_vectors(
            embeddings
        ).copy()

        n_total = len(
            vectors
        )

        if n_total == 0:

            raise ValueError(
                "Impossible de construire un index avec 0 vecteur."
            )


        # =====================================================================
        # NORMALIZE EMBEDDINGS
        # =====================================================================
        #
        # Même si embed_pipeline utilise déjà :
        #
        #     normalize_embeddings=True
        #
        # on normalise une seconde fois ici pour garantir
        # que l'index est cohérent.
        #
        # =====================================================================

        print(
            "📐 Normalisation L2 des embeddings..."
        )

        faiss.normalize_L2(
            vectors
        )


        # =====================================================================
        # CREATE HNSW INDEX
        # =====================================================================
        #
        # IndexHNSWFlat :
        #
        # - HNSW graph
        # - vecteurs non compressés
        # - recherche ANN
        #
        # METRIC_INNER_PRODUCT :
        #
        # avec embeddings normalisés
        # -> cosine similarity
        #
        # =====================================================================

        print(
            "🏗️ Création index FAISS HNSW..."
        )

        index = faiss.IndexHNSWFlat(
            self.dimension,
            self.hnsw_m,
            faiss.METRIC_INNER_PRODUCT,
        )


        # =====================================================================
        # HNSW CONSTRUCTION CONFIG
        # =====================================================================

        index.hnsw.efConstruction = (
            self.ef_construction
        )


        # =====================================================================
        # HNSW SEARCH CONFIG
        # =====================================================================

        index.hnsw.efSearch = (
            self.ef_search
        )


        # =====================================================================
        # INDEX INFORMATION
        # =====================================================================

        print(
            "🔄 Indexation FAISS HNSW progressive"
        )

        print(
            f"📊 Vecteurs        : {n_total:,}"
        )

        print(
            f"📊 Dimension       : {self.dimension}"
        )

        print(
            f"📊 HNSW M          : {self.hnsw_m}"
        )

        print(
            (
                f"📊 efConstruction  : "
                f"{self.ef_construction}"
            )
        )

        print(
            (
                f"📊 efSearch        : "
                f"{self.ef_search}"
            )
        )

        print(
            (
                f"📊 Batch size      : "
                f"{self.batch_size:,}"
            )
        )


        # =====================================================================
        # ADD VECTORS BY BATCH
        # =====================================================================

        for start in range(
            0,
            n_total,
            self.batch_size,
        ):

            end = min(
                start + self.batch_size,
                n_total,
            )

            batch = vectors[
                start:end
            ]

            # -----------------------------------------------------------------
            # Safety normalization
            # -----------------------------------------------------------------

            faiss.normalize_L2(
                batch
            )

            # -----------------------------------------------------------------
            # Add vectors
            # -----------------------------------------------------------------

            index.add(
                batch
            )

            print(
                (
                    "  ✅ Batch ajouté : "
                    f"{start:,} → "
                    f"{end:,} / "
                    f"{n_total:,}"
                )
            )

            gc.collect()


        # =====================================================================
        # VALIDATION
        # =====================================================================

        if index.ntotal != n_total:

            raise RuntimeError(
                (
                    "Nombre de vecteurs FAISS incorrect : "
                    f"expected={n_total}, "
                    f"actual={index.ntotal}"
                )
            )


        # =====================================================================
        # SUCCESS
        # =====================================================================

        print(
            "✅ Index FAISS HNSW construit"
        )

        print(
            f"📊 Nombre de vecteurs : {index.ntotal:,}"
        )

        print(
            f"📊 Dimension          : {self.dimension}"
        )

        print(
            f"📊 HNSW M             : {self.hnsw_m}"
        )

        print(
            (
                f"📊 efConstruction     : "
                f"{self.ef_construction}"
            )
        )

        print(
            (
                f"📊 efSearch           : "
                f"{self.ef_search}"
            )
        )

        return index


    # =========================================================================
    # SAVE INDEX + DOCSTORE
    # =========================================================================

    def save_index_and_docstore(
        self,
        index: faiss.Index,
        all_chunks: list[str],
        metadata: list[dict[str, Any]],
        index_path: str = (
            "data/processed/faiss_index.bin"
        ),
        docstore_path: str = (
            "data/processed/docstore.pkl"
        ),
    ) -> tuple[str, str]:
        """
        Sauvegarde :

        1. l'index FAISS HNSW
        2. le docstore texte + metadata

        IMPORTANT :

        L'ordre du docstore doit correspondre
        exactement à l'ordre des vecteurs dans FAISS.

        FAISS index ID 0
            ↕
        docstore[0]

        FAISS index ID 1
            ↕
        docstore[1]

        etc.
        """

        # ---------------------------------------------------------------------
        # VALIDATE DATA SIZE
        # ---------------------------------------------------------------------

        if len(all_chunks) != len(metadata):

            raise ValueError(
                (
                    "Incohérence chunks/metadata : "
                    f"chunks={len(all_chunks)}, "
                    f"metadata={len(metadata)}"
                )
            )

        if index.ntotal != len(
            all_chunks
        ):

            raise ValueError(
                (
                    "Incohérence index/docstore : "
                    f"vectors={index.ntotal}, "
                    f"chunks={len(all_chunks)}"
                )
            )


        # ---------------------------------------------------------------------
        # CREATE DIRECTORIES
        # ---------------------------------------------------------------------

        index_dir = os.path.dirname(
            index_path
        )

        docstore_dir = os.path.dirname(
            docstore_path
        )

        if index_dir:

            os.makedirs(
                index_dir,
                exist_ok=True,
            )

        if docstore_dir:

            os.makedirs(
                docstore_dir,
                exist_ok=True,
            )


        # =====================================================================
        # SAVE FAISS INDEX
        # =====================================================================

        print(
            "💾 Sauvegarde de l'index FAISS HNSW..."
        )

        faiss.write_index(
            index,
            index_path,
        )


        # =====================================================================
        # BUILD DOCSTORE
        # =====================================================================

        print(
            "🧱 Construction du docstore..."
        )

        docstore = [

            {
                "content": chunk,
                "metadata": meta,
            }

            for chunk, meta
            in zip(
                all_chunks,
                metadata,
            )
        ]


        # =====================================================================
        # SAVE DOCSTORE
        # =====================================================================

        print(
            "💾 Sauvegarde du docstore..."
        )

        with open(
            docstore_path,
            "wb",
        ) as f:

            pickle.dump(
                docstore,
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )


        # =====================================================================
        # SUCCESS
        # =====================================================================

        print(
            "🎉 INDEX HNSW ET DOCSTORE SAUVEGARDÉS !"
        )

        print(
            f"📁 {index_path}"
        )

        print(
            (
                f"📁 {docstore_path} "
                f"({len(docstore):,} documents)"
            )
        )

        return (
            index_path,
            docstore_path,
        )


    # =========================================================================
    # BUILD FROM MEMORY
    # =========================================================================

    def build_and_save_from_memory(
        self,
        embeddings: np.ndarray,
        all_chunks: list[str],
        metadata: list[dict[str, Any]],
        index_path: str = (
            "data/processed/faiss_index.bin"
        ),
        docstore_path: str = (
            "data/processed/docstore.pkl"
        ),
    ) -> tuple[str, str]:
        """
        Construit et sauvegarde :

            embeddings
                ↓
            HNSW
                ↓
            persistent index

        directement depuis les objets déjà
        présents en mémoire.
        """

        # ---------------------------------------------------------------------
        # LENGTH CHECK
        # ---------------------------------------------------------------------

        if (
            len(embeddings)
            != len(all_chunks)
            or
            len(all_chunks)
            != len(metadata)
        ):

            raise ValueError(
                (
                    "Incohérence tailles : "
                    f"embeddings={len(embeddings)}, "
                    f"chunks={len(all_chunks)}, "
                    f"metadata={len(metadata)}"
                )
            )


        # ---------------------------------------------------------------------
        # BUILD HNSW
        # ---------------------------------------------------------------------

        index = self.build_index(
            embeddings
        )


        # ---------------------------------------------------------------------
        # SAVE
        # ---------------------------------------------------------------------

        return (
            self.save_index_and_docstore(
                index=index,
                all_chunks=all_chunks,
                metadata=metadata,
                index_path=index_path,
                docstore_path=docstore_path,
            )
        )


    # =========================================================================
    # BUILD FROM FILES
    # =========================================================================

    def build_and_save_from_files(
        self,
        embeddings_path: str = (
            "data/processed/embeddings.npy"
        ),
        meta_path: str = (
            "data/processed/embeddings_meta.pkl"
        ),
        index_path: str = (
            "data/processed/faiss_index.bin"
        ),
        docstore_path: str = (
            "data/processed/docstore.pkl"
        ),
    ) -> tuple[str, str]:
        """
        Construit et sauvegarde HNSW à partir de :

            embeddings.npy
            embeddings_meta.pkl
        """

        # =====================================================================
        # CHECK INPUT FILES
        # =====================================================================

        if not Path(
            embeddings_path
        ).exists():

            raise FileNotFoundError(
                (
                    "Embeddings introuvables : "
                    f"{embeddings_path}"
                )
            )

        if not Path(
            meta_path
        ).exists():

            raise FileNotFoundError(
                (
                    "Metadata introuvable : "
                    f"{meta_path}"
                )
            )


        # =====================================================================
        # LOAD EMBEDDINGS
        # =====================================================================

        print(
            "📥 Chargement embeddings..."
        )

        embeddings = np.load(
            embeddings_path
        )

        embeddings = (
            self._prepare_vectors(
                embeddings
            )
        )


        # =====================================================================
        # LOAD METADATA
        # =====================================================================

        print(
            "📥 Chargement métadonnées embedding..."
        )

        with open(
            meta_path,
            "rb",
        ) as f:

            meta = pickle.load(
                f
            )


        # =====================================================================
        # VALIDATE METADATA STRUCTURE
        # =====================================================================

        if not isinstance(
            meta,
            dict,
        ):

            raise ValueError(
                (
                    "Le fichier embeddings_meta.pkl "
                    "doit être un dictionnaire exploitable."
                )
            )


        metadata = meta.get(
            "metadata",
            [],
        )


        # =====================================================================
        # LOAD CHUNKS
        # =====================================================================

        if "all_chunks" in meta:

            all_chunks = (
                meta["all_chunks"]
            )

        elif (
            "sample_chunks" in meta
            and
            len(
                meta["sample_chunks"]
            ) == len(metadata)
        ):

            all_chunks = (
                meta["sample_chunks"]
            )

        else:

            raise ValueError(
                (
                    "Le fichier embeddings_meta.pkl "
                    "ne contient pas 'all_chunks'. "
                    "Utilisez "
                    "build_and_save_from_memory(...) "
                    "ou sauvegardez les chunks complets."
                )
            )


        # =====================================================================
        # VALIDATE METADATA
        # =====================================================================

        if not metadata:

            raise ValueError(
                (
                    "Le fichier embeddings_meta.pkl "
                    "ne contient pas de clé "
                    "'metadata' exploitable."
                )
            )


        # =====================================================================
        # VALIDATE PIPELINE CONSISTENCY
        # =====================================================================

        if (
            len(all_chunks)
            != len(metadata)
            or
            len(metadata)
            != len(embeddings)
        ):

            raise ValueError(
                (
                    "Incohérence pipeline : "
                    f"chunks={len(all_chunks)}, "
                    f"metadata={len(metadata)}, "
                    f"embeddings={len(embeddings)}"
                )
            )


        # =====================================================================
        # BUILD + SAVE
        # =====================================================================

        return (
            self.build_and_save_from_memory(
                embeddings=embeddings,
                all_chunks=all_chunks,
                metadata=metadata,
                index_path=index_path,
                docstore_path=docstore_path,
            )
        )


    # =========================================================================
    # LOAD INDEX
    # =========================================================================

    def load(
        self,
        index_path: str = (
            "data/processed/faiss_index.bin"
        ),
        docstore_path: str = (
            "data/processed/docstore.pkl"
        ),
    ) -> tuple[
        faiss.Index,
        list[dict[str, Any]],
    ]:
        """
        Charge :

        - FAISS HNSW
        - docstore

        puis restaure le paramètre runtime efSearch.
        """

        # ---------------------------------------------------------------------
        # CHECK FILES
        # ---------------------------------------------------------------------

        if not Path(
            index_path
        ).exists():

            raise FileNotFoundError(
                (
                    "Index introuvable : "
                    f"{index_path}"
                )
            )

        if not Path(
            docstore_path
        ).exists():

            raise FileNotFoundError(
                (
                    "Docstore introuvable : "
                    f"{docstore_path}"
                )
            )


        # =====================================================================
        # LOAD FAISS
        # =====================================================================

        print(
            "📥 Chargement index FAISS HNSW..."
        )

        index = faiss.read_index(
            index_path
        )


        # =====================================================================
        # RESTORE SEARCH PARAMETER
        # =====================================================================
        #
        # efSearch peut être ajusté au runtime
        # sans reconstruire l'index.
        #
        # =====================================================================

        if hasattr(
            index,
            "hnsw",
        ):

            index.hnsw.efSearch = (
                self.ef_search
            )


        # =====================================================================
        # LOAD DOCSTORE
        # =====================================================================

        print(
            "📥 Chargement docstore..."
        )

        with open(
            docstore_path,
            "rb",
        ) as f:

            docstore = pickle.load(
                f
            )


        # =====================================================================
        # CONSISTENCY CHECK
        # =====================================================================

        if index.ntotal != len(
            docstore
        ):

            raise ValueError(
                (
                    "Index/docstore incohérents : "
                    f"vectors={index.ntotal}, "
                    f"documents={len(docstore)}"
                )
            )


        # =====================================================================
        # SUCCESS
        # =====================================================================

        print(
            "✅ Index HNSW et docstore chargés"
        )

        print(
            f"📊 Vecteurs : {index.ntotal:,}"
        )

        print(
            f"📊 Documents: {len(docstore):,}"
        )

        if hasattr(
            index,
            "hnsw",
        ):

            print(
                (
                    "📊 efSearch: "
                    f"{index.hnsw.efSearch}"
                )
            )

        return (
            index,
            docstore,
        )


# =============================================================================
# LOCAL EXECUTION
# =============================================================================

if __name__ == "__main__":

    print(
        "⚠️ Ce module est prévu surtout "
        "pour être appelé depuis le pipeline global."
    )

    print(
        "👉 Utilisez plutôt : "
        "python -m data_pipeline.run_pipeline"
    )