# Injection de dépendances (Clients Neo4j, Redis, LLM)

#    Sécurité (Best Practices) :
#    - Les clés API et les mots de passe ne sont plus écrits "en dur" dans
#      le code source.
#    - Ils sont extraits proprement via 'os.getenv' dans le module
#      'dependencies.py', permettant une configuration facile via un
#      fichier .env ou des variables d'environnement système.


import os
import redis
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from sentence_transformers import SentenceTransformer


# --- SINGLETONS (Mémoire partagée) ---
_graph_instance = None
_redis_client = None
_neo4j_driver = None

def get_redis():
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", 6379)),
            decode_responses=True
        )
    return _redis_client

def get_neo4j():
    global _neo4j_driver
    if _neo4j_driver is None:
        _neo4j_driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "neo4j://localhost:7687"),
            auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "password"))
        )
    return _neo4j_driver

def get_agent_graph():
    """
    Initialise et compile le graphe LangGraph.
    Une seule instance est conservée pour toutes les requêtes.
    """
    global _graph_instance
    if _graph_instance is None:
        # On passe les outils/modèles nécessaires au constructeur
        from orchestration.graph_builder import compile_workflow
        _graph_instance = compile_workflow()
    return _graph_instance