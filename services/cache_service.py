# Interface Redis

# =============================================================================
# 🧐 POURQUOI CETTE STRUCTURE EST "STRONG PRODUCTION READY" ?
# =============================================================================
#
# 1. Abstraction Technique :
#    - Le reste de l'application (Agents, API) ne sait pas comment Redis
#      fonctionne. Si tu décides de passer de Redis à Qdrant ou Pinecone,
#      tu ne modifies que ce fichier 'service'.
#
# 2. Performance Vectorielle (HNSW) :
#    - L'utilisation de l'algorithme HNSW (Hierarchical Navigable Small World)
#      permet une recherche de voisinage ultra-rapide même avec des dizaines
#      de milliers de questions cachées.
#
# 3. Intégrité des Données :
#    - Le hachage SHA-256 pour les clés évite les collisions et les problèmes
#      de caractères spéciaux dans les URLs/Clés Redis, assurant une
#      persistance fiable et prévisible.
# =============================================================================

import numpy as np
import hashlib
from typing import Optional, Dict, Any
import json
from redis.commands.search.query import Query

# On ne fait plus d'imports complexes ici pour éviter l'erreur Pylance
# On utilisera les chaînes de caractères directes dans la configuration

class CacheService:
    def __init__(self, model, redis_client):
        self.r = redis_client
        self.model = model
        self.index_name = "idx:cache"
        self.prefix = "cache:"
        self.init_index()

    def init_index(self):
        """Initialise l'index Redis Vector Search via des commandes brutes pour éviter les erreurs d'import."""
        try:
            # Vérifie si l'index existe déjà
            self.r.ft(self.index_name).info()
        except Exception:
            try:
                # Création de l'index via la commande 'ft.create' directe (très robuste)
                # Cela contourne complètement les problèmes d'objets IndexDefinition
                self.r.execute_command(
                    "FT.CREATE", self.index_name,
                    "ON", "HASH",
                    "PREFIX", "1", self.prefix,
                    "SCHEMA",
                    "question", "TEXT",
                    "answer", "TEXT",
                    "vector", "VECTOR", "HNSW", "6",
                    "TYPE", "FLOAT32", "DIM", "384", "DISTANCE_METRIC", "COSINE"
                )
                print(f"🚀 Index {self.index_name} créé avec succès via commande directe.")
            except Exception as e:
                print(f"❌ Erreur critique création index : {e}")

    def get_semantic_match(self, query_text: str, threshold: float = 0.1):
        """Recherche une question similaire dans le cache."""
        try:
            vector = self.model.encode(query_text, normalize_embeddings=True).astype(np.float32).tobytes()

            # Utilisation du dialect 2 pour le support vectoriel
            q = (
                Query("*=>[KNN 1 @vector $vec AS score]")
                .sort_by("score")
                .return_fields("question", "answer", "score")
                .dialect(2)
            )

            results = self.r.ft(self.index_name).search(q, {"vec": vector})

            if results.docs:
                doc = results.docs[0]
                score = float(doc.score)
                if score <= threshold:
                    return {
                        "answer": doc.answer,
                        "matched_question": doc.question,
                        "score": score
                    }
        except Exception as e:
            print(f"❌ Cache Get Error: {e}")
        return None

    def store(self, query_text: str, answer: str, ttl: int = 86400):
        """Sauvegarde une nouvelle réponse dans le cache."""
        try:
            vector = self.model.encode(query_text, normalize_embeddings=True).astype(np.float32).tobytes()
            key = f"{self.prefix}{hashlib.sha256(query_text.encode()).hexdigest()}"

            self.r.hset(key, mapping={
                "question": query_text,
                "answer": answer,
                "vector": vector
            })
            self.r.expire(key, ttl)
        except Exception as e:
            print(f"❌ Cache Store Error: {e}")