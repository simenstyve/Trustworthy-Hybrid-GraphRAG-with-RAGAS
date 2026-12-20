import os
import sys
import argparse
import pickle
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# 1. Configuration des chemins et environnement
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv()

# Imports de tes modules locaux
from graph_pipeline.neo4j_retriever import Neo4jRetriever, parse_query
from cache_system.redis_vector_cache import handle_query


# ========================================================
# 1. ORCHESTRATEUR RAG
# ========================================================

class RAGOrchestrator:
    def __init__(self):
        # Initialisation Neo4j
        self.neo4j_retriever = Neo4jRetriever()

        # Initialisation du modèle d'embedding (MiniLM-L6 pour matcher ton cache)
        print("💡 Loading Embedding Model...")
        self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")

        # Chemins des artifacts FAISS
        self.docstore_path = Path("data/processed/docstore.pkl")
        self.docstore = []
        if self.docstore_path.exists():
            with open(self.docstore_path, "rb") as f:
                self.docstore = pickle.load(f)

    def compute_embedding(self, query: str):
        """Requis par handle_query pour le cache Redis"""
        return self.embed_model.encode(query)

    def retrieve_vector_docs(self, query: str):
        """
        Ici, tu peux soit appeler ton index FAISS chargé en mémoire,
        soit retourner une simulation si tu n'as pas encore fini l'index_searcher.
        """
        # Simulation simplifiée pour l'instant (à connecter à ton faiss_index.search)
        return "Contenu extrait des documents AidData (FAISS)..."

    def retrieve_graph_context(self, query: str, manual_country: str = None):
        """Utilise Neo4j pour le contexte relationnel"""
        filters = parse_query(query)

        # 🌟 FIX: Si l'utilisateur a passé --country dans le terminal, on l'utilise !
        if manual_country:
            filters["country"] = manual_country

        print(f"🔍 Graph Filters identified: {filters}")

        if filters.get("project_id"):
            # Rappel : on gère le "1.0" vs "1" ici si besoin
            p_id = filters["project_id"]
            return self.neo4j_retriever.get_project_relations(p_id)

        if filters.get("country"):
            return self.neo4j_retriever.search_projects_by_country(filters["country"], limit=3)

        return self.neo4j_retriever.search_projects(filters.get("keyword"), limit=3)


    def my_llm_fn(self, query, docs, graph_context):
        """Appel réel à OpenAI GPT-4o"""
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        if not os.getenv("OPENAI_API_KEY"):
            return "❌ Erreur : OPENAI_API_KEY non trouvée dans le .env"

        prompt = f"""Tu es un analyste expert de l'aide internationale (AidData).
Réponds à la question de l'utilisateur en utilisant les contextes ci-dessous.

--- CONTEXTE TEXTUEL (Vecteurs) ---
{docs}

--- CONTEXTE RELATIONNEL (Graphe Neo4j) ---
{graph_context}

--- QUESTION ---
{query}

Consignes :
1. Sois précis et factuel.
2. Si l'information manque, dis-le.
3. Réponds en Français.
"""
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "Tu es un assistant expert en analyse de projets de développement."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"❌ Erreur OpenAI : {str(e)}"

# ========================================================
# 2. POINT D'ENTRÉE (CLI)
# ========================================================

def main():
    parser = argparse.ArgumentParser(description="AidData Hybrid RAG Query Engine")
    parser.add_argument("query", type=str, help="La question à poser")
    parser.add_argument("--country", type=str, default=None, help="Filtre pays")
    args = parser.parse_args()

    # Initialisation
    orchestrator = RAGOrchestrator()

    # Configuration du cache Redis
    current_filters = {
        "country": args.country,
        "mode": "production_v1"
    }

    print(f"\n🚀 Processing: {args.query}")

    # Exécution via handle_query (avec gestion Redis intégrée)
    # Note : llm_fn=orchestrator.my_llm_fn passe bien la méthode liée (self inclus)
    response = handle_query(
        query=args.query,
        filters=current_filters,
        compute_embedding_fn=orchestrator.compute_embedding,
        retrieve_qdrant_fn=orchestrator.retrieve_vector_docs,
        retrieve_neo4j_fn=orchestrator.retrieve_graph_context,
        llm_fn=orchestrator.my_llm_fn
    )

    print("\n" + "="*50)
    print("🤖 RÉPONSE FINALE :")
    print(response)
    print("="*50 + "\n")

if __name__ == "__main__":
    main()