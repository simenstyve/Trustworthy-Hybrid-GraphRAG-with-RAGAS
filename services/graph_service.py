# Interface Neo4j

# =============================================================================
# 🧐 POURQUOI CETTE STRUCTURE EST "STRONG PRODUCTION READY" ?
# =============================================================================
#
# 1. Requêtes Paramétrées (Sécurité) :
#    - L'utilisation de variables ($pid, $country) au lieu de f-strings
#      empêche les injections Cypher, protégeant ta base de données contre
#      des requêtes malveillantes.
#
# 2. Sessions de Courte Durée :
#    - L'utilisation du contexte 'with self.driver.session()' garantit que
#      chaque connexion est rendue au "pool" immédiatement après l'exécution,
#      évitant les fuites de mémoire et les blocages de base de données.
#
# 3. Données Structurées vs Sémantiques :
#    - Ce service complète FAISS en fournissant des faits indiscutables
#      (ex: "Le projet X appartient au secteur Santé") là où le vecteur
#      pourrait être flou. C'est la clé d'un RAG hybride fiable.
# =============================================================================

from neo4j import GraphDatabase
import os
from typing import List, Dict, Any
from api_gateway.dependencies import get_neo4j

class GraphService:
    def __init__(self):
        # On récupère le driver injecté par les dépendances
        self.driver = get_neo4j()
        self.database = os.getenv("NEO4J_DATABASE", "neo4j")

    def get_project_details(self, project_id: str) -> Dict[str, Any]:
        """Récupère toutes les relations directes d'un projet spécifique."""
        query = """
        MATCH (p:Project {project_id: $pid})
        OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
        OPTIONAL MATCH (p)-[:BELONGS_TO]->(s:Sector)
        OPTIONAL MATCH (d:Donor)-[:FUNDS]->(p)
        RETURN p.project_id AS id,
               p.title AS title,
               p.rating AS rating,
               collect(DISTINCT c.name) AS countries,
               collect(DISTINCT s.name) AS sectors,
               collect(DISTINCT d.name) AS donors
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query, pid=project_id)
            record = result.single()
            return record.data() if record else {}

    def search_by_context(self, country: str = None, sector: str = None, limit: int = 5) -> List[Dict[str, Any]]:
        """Recherche de projets basée sur des filtres de graphe (Pays/Secteur)."""
        query = """
        MATCH (p:Project)-[:LOCATED_IN]->(c:Country)
        MATCH (p)-[:BELONGS_TO]->(s:Sector)
        WHERE ($country IS NULL OR c.name = $country)
          AND ($sector IS NULL OR s.name = $sector)
        RETURN p.project_id AS id, p.title AS title, p.rating AS rating, c.name AS country
        ORDER BY p.rating DESC
        LIMIT $limit
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query, country=country, sector=sector, limit=limit)
            return [record.data() for record in result]