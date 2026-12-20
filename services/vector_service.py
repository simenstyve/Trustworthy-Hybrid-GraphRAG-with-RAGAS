# Interface FAISS

# =============================================================================
# 🧐 POURQUOI CETTE STRUCTURE EST "STRONG PRODUCTION READY" ?
# =============================================================================
#
# 1. Découplage de la Logique de Recherche :
#    - L'agent Retriever n'a pas besoin de savoir comment charger un fichier
#      .bin ou .pkl. Il appelle simplement 'vector_service.search()'.
#
# 2. Gestion de la Mémoire (Efficiency) :
#    - L'index et le docstore sont chargés UNE SEULE FOIS lors de
#      l'initialisation du service. Cela évite de relire des fichiers lourds
#      sur le disque à chaque question de l'utilisateur.
#
# 3. Standardisation MiniLM :
#    - En centralisant le modèle 'all-MiniLM-L6-v2' ici, on garantit que la
#      recherche utilise exactement la même logique mathématique que le cache
#      et l'ingestion, évitant ainsi des résultats incohérents.
# =============================================================================

import faiss
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer

class VectorService:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        index_path: str = "data/processed/faiss_index.bin",
        docstore_path: str = "data/processed/docstore.pkl"
    ):
        # 1. Chargement du modèle d'embedding (doit être identique à celui de l'ingestion)
        self.model = SentenceTransformer(model_name)

        # 2. Chargement de l'index FAISS (Recherche de voisinage)
        if Path(index_path).exists():
            self.index = faiss.read_index(str(index_path))
        else:
            raise FileNotFoundError(f"Index FAISS introuvable à {index_path}")

        # 3. Chargement du Docstore (Contenu textuel brut)
        if Path(docstore_path).exists():
            with open(docstore_path, "rb") as f:
                self.docstore = pickle.load(f)
        else:
            raise FileNotFoundError(f"Docstore introuvable à {docstore_path}")

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Exécute une recherche sémantique :
        Vecteur de question -> Recherche FAISS -> Récupération Docstore
        """
        # Conversion de la question en vecteur
        query_vec = self.model.encode([query]).astype('float32')

        # Recherche des K plus proches voisins (distances et indices)
        distances, indices = self.index.search(query_vec, k)

        results = []
        for i in indices[0]:
            if i != -1 and i < len(self.docstore):
                results.append({
                    "content": self.docstore[i]["text"],
                    "metadata": self.docstore[i]["metadata"],
                    "source": "FAISS (Vector Search)"
                })

        return results