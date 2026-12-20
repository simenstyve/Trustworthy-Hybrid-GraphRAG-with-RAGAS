# Format de la réponse structurée

# =============================================================================
# 🧐 POURQUOI CETTE STRUCTURE EST "STRONG PRODUCTION READY" ?
# =============================================================================
#
# 1. Contrat d'Interface (API Contract) :
#    - En définissant strictement les types (int, float, bool), tu garantis que
#      le frontend ne plantera pas à cause d'une valeur inattendue (ex: un
#      score de risque renvoyé sous forme de texte au lieu d'un entier).
#
# 2. Documentation Auto-Générée :
#    - Ces classes Pydantic sont utilisées par FastAPI pour générer le
#      Swagger UI (/docs). Cela permet à d'autres développeurs de comprendre
#      exactement quoi attendre de ton API sans lire le code source.
#
# 3. Validation de Sortie :
#    - Si ton agent Analyste renvoie par erreur un score de 10/5, Pydantic
#      lèvera une erreur de validation interne. Cela t'aide à détecter des
#      bugs de logique avant que la donnée erronée n'atteigne l'utilisateur.
# =============================================================================

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class SourceMetadata(BaseModel):
    """Détails sur une source de données spécifique."""
    source: str = Field(..., example="Neo4j (Knowledge Graph)")
    project_id: Optional[str] = None
    relevance_score: Optional[float] = None

class QueryResponse(BaseModel):
    """Schéma de réponse principal pour l'utilisateur final."""
    query: str = Field(..., description="La question originale traitée")
    final_report: str = Field(..., description="Le rapport structuré généré par l'agent Reporter")
    risk_score: Optional[int] = Field(None, ge=1, le=5, description="Score de risque global (1-5)")

    # Métadonnées de performance et traçabilité
    cache_hit: bool = Field(default=False, description="Indique si la réponse provient du cache sémantique")
    execution_time: float = Field(..., description="Temps total de traitement en secondes")
    sources: List[str] = Field(default=[], description="Liste des sources consultées (FAISS, Neo4j, etc.)")

    # Informations additionnelles pour le frontend
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Données techniques supplémentaires (focus_area, etc.)")

class AdminStatsResponse(BaseModel):
    """Schéma pour les statistiques d'administration."""
    total_projects_in_graph: int
    total_cached_queries: int
    system_mode: str
    uptime_status: str = "operational"

class HealthResponse(BaseModel):
    """Schéma pour le check de santé du système."""
    status: str
    timestamp: float
    services: Dict[str, str] # ex: {"redis": "up", "neo4j": "up"}