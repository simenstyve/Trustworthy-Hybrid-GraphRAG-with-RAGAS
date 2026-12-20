import os
import json
import time
import hashlib
import numpy as np
import redis

from redisvl.index import SearchIndex
from redisvl.schema import IndexSchema

from redisvl.query import VectorQuery

# ================================
# CONFIG
# ================================

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

EMBEDDING_DIM = 384
SIMILARITY_THRESHOLD = 0.97

CURRENT_PROMPT_VERSION = "v1"
CURRENT_DATA_VERSION = "v1"

# ================================
# REDIS CLIENT
# ================================

r = redis.from_url(REDIS_URL)

# ================================
# EMBEDDING CACHE (KV)
# ================================

def hash_query(query: str):
    return hashlib.sha256(query.strip().lower().encode()).hexdigest()


def get_embedding_cache(query):
    key = f"emb:{hash_query(query)}"
    data = r.get(key)

    if data:
        return np.array(json.loads(data))

    return None


def set_embedding_cache(query, embedding):
    key = f"emb:{hash_query(query)}"
    r.set(key, json.dumps(embedding.tolist()), ex=86400) #durée de vie des réponses 24h


# ================================
# VECTOR INDEX (RedisVL)
# ================================

schema = IndexSchema.from_dict({
    "index": {
        "name": "semantic_cache",
        "prefix": "cache:"
    },
    "fields": [
        {"name": "embedding", "type": "vector", "attrs": {
            "dims": EMBEDDING_DIM,
            "distance_metric": "cosine",
            "algorithm": "hnsw"
        }},
        {"name": "response", "type": "text"},
        {"name": "filters", "type": "text"},
        {"name": "prompt_version", "type": "tag"},
        {"name": "data_version", "type": "tag"}
    ]
})

index = SearchIndex(schema, redis_url=REDIS_URL)
index.create(overwrite=False)


# ================================
# CACHE LOOKUP (FAST)
# ================================

def semantic_cache_lookup(query_embedding, filters):
    # La nouvelle signature ne prend pas 'vector_field' mais attend
    # que l'on passe l'embedding directement comme premier argument.
    query = VectorQuery(
        vector=query_embedding.tolist(),
        vector_field_name="embedding",  # Note le changement: 'vector_field_name' au lieu de 'vector_field'
        return_fields=["response", "filters", "prompt_version", "data_version"],
        num_results=3
    )

    # Exécution
    results = index.query(query)

    for r in results:
        # Dans les versions récentes, 'r' peut être un objet ou un dict
        # On accède aux metadata
        data = r

        # Validation stricte (Prompt / Data / Filters)
        if data.get("filters") != json.dumps(filters):
            continue
        if data.get("prompt_version") != CURRENT_PROMPT_VERSION:
            continue
        if data.get("data_version") != CURRENT_DATA_VERSION:
            continue

        # Gestion du score (distance cosinus : 0 est parfait, 1 est opposé)
        # RedisVL renvoie souvent 'vector_distance'
        distance = float(data.get("vector_distance", 1.0))
        similarity = 1 - distance

        if similarity < SIMILARITY_THRESHOLD:
            continue

        print(f"🎯 Semantic Cache HIT (Similarity: {similarity:.4f})")
        return data["response"]

    return None


# ================================
# STORE CACHE
# ================================

def store_cache(query, embedding, response, filters):
    # Assurons-nous que l'embedding est au format float32 (standard Redis vector)
    # et convertissons-le en bytes si nécessaire, mais RedisVL.load()
    # préfère généralement le type numpy array directement.

    doc = {
        "embedding": embedding.astype(np.float32).tobytes(), # Conversion en bytes pour la compatibilité totale
        "response": str(response),
        "filters": json.dumps(filters),
        "prompt_version": CURRENT_PROMPT_VERSION,
        "data_version": CURRENT_DATA_VERSION
    }

    try:
        index.load([doc])
        print("💾 Réponse sauvegardée dans le cache sémantique Redis.")
    except Exception as e:
        print(f"⚠️ Erreur lors du stockage Redis: {e}")


# ================================
# POLICY
# ================================

def should_bypass(query):
    keywords = ["why", "how", "impact", "analysis", "compare"]
    q = query.lower()
    return any(k in q for k in keywords)


# ================================
# MAIN PIPELINE
# ================================

def handle_query(
    query,
    filters,
    compute_embedding_fn,
    retrieve_qdrant_fn,
    retrieve_neo4j_fn,
    llm_fn
):

    # -------- 1. embedding cache --------
    embedding = get_embedding_cache(query)

    if embedding is None:
        print("🔄 computing embedding")
        embedding = compute_embedding_fn(query)
        set_embedding_cache(query, embedding)
    else:
        print("⚡ embedding cache HIT")

    # -------- 2. semantic cache --------
    if not should_bypass(query):
        cached = semantic_cache_lookup(embedding, filters)

        if cached:
            print("⚡ semantic cache HIT (Redis HNSW)")
            return cached

    # -------- 3. retrieval --------
    docs = retrieve_qdrant_fn(query)
    graph = retrieve_neo4j_fn(query)

    # -------- 4. LLM --------
    response = llm_fn(query, docs, graph)

    # -------- 5. store --------
    if not should_bypass(query):
        store_cache(query, embedding, response, filters)

    return response