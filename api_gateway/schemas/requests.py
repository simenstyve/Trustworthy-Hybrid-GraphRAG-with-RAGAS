# =============================================================================
# FORMAT DES ENTRÉES / SORTIES API
# =============================================================================

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


# =============================================================================
# QUERY REQUEST
# =============================================================================

class QueryRequest(BaseModel):
    """
    Schéma de la requête entrante.

    MEMORY IDENTIFIERS:

    request_id
        -> généré par main.py
        -> identifie une requête HTTP

    thread_id
        -> identifie une conversation
        -> utilisé pour la Short-Term Memory

    user_id
        -> identifie un utilisateur
        -> utilisé pour la Long-Term Memory
    """

    # -------------------------------------------------------------------------
    # USER QUERY
    # -------------------------------------------------------------------------

    prompt: str = Field(
        ...,
        description="La question posée par l'utilisateur"
    )

    # -------------------------------------------------------------------------
    # RETRIEVAL CONFIGURATION
    # -------------------------------------------------------------------------

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Nombre de documents à récupérer"
    )


    # =========================================================================
    # SHORT-TERM MEMORY
    # =========================================================================
    #
    # Le thread_id identifie UNE CONVERSATION.
    #
    # Exemple:
    #
    # user_id   = user-42
    # thread_id = conversation-001
    #
    # Question 1:
    #     thread_id = conversation-001
    #
    # Question 2:
    #     thread_id = conversation-001
    #
    # Question 3:
    #     thread_id = conversation-001
    #
    # LangGraph utilise ce thread_id avec le Checkpointer
    # pour retrouver les checkpoints de cette conversation.
    #
    # =========================================================================

    thread_id: Optional[str] = Field(
        default=None,
        description=(
            "Identifiant de conversation utilisé par "
            "LangGraph pour la short-term memory"
        )
    )


    # =========================================================================
    # LONG-TERM MEMORY
    # =========================================================================
    #
    # Le user_id identifie UN UTILISATEUR.
    #
    # Contrairement au thread_id, il reste identique
    # entre plusieurs conversations.
    #
    # Exemple:
    #
    # Lundi:
    #
    #     user_id   = user-42
    #     thread_id = conversation-001
    #
    # Mardi:
    #
    #     user_id   = user-42
    #     thread_id = conversation-002
    #
    # Vendredi:
    #
    #     user_id   = user-42
    #     thread_id = conversation-003
    #
    # La Long-Term Memory utilise user_id pour retrouver
    # les informations persistantes de cet utilisateur.
    #
    # IMPORTANT:
    #
    # Le user_id ne doit PAS être généré à chaque requête.
    #
    # Dans une vraie application, il viendrait généralement
    # du système d'authentification.
    #
    # =========================================================================

    user_id: Optional[str] = Field(
        default=None,
        description=(
            "Identifiant stable de l'utilisateur utilisé "
            "pour la long-term memory"
        )
    )




class GraphRetrievalRequest(BaseModel):
    """
    Requête dédiée au Graph Retrieval exposé à Dify.
    """

    query: str = Field(
        ...,
        min_length=1,
        description="Question relationnelle à exécuter sur le Knowledge Graph",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Nombre maximum de résultats Graph à retourner",
    )




# =============================================================================
# QUERY RESPONSE
# =============================================================================

class QueryResponse(BaseModel):
    """
    Schéma de la réponse finale structurée.
    """

    query: str

    final_report: str

    risk_score: Optional[int] = None

    sources: List[str] = Field(
        default_factory=list
    )

    cache_hit: bool = False

    metadata: Dict[str, Any] = Field(
        default_factory=dict
    )


# =============================================================================
# ANALYSIS DETAILS
# =============================================================================

class AnalysisDetail(BaseModel):
    """
    Détails techniques du processus.

    Utilisé pour:
    - debugging
    - observabilité
    - dashboard
    """

    plan: List[str]

    focus_area: str

    use_graph: bool

    use_vector: bool

    current_step: str


# =============================================================================
# ONLINE EVALUATION FEEDBACK
# =============================================================================

class FeedbackRequest(BaseModel):
    """
    Feedback utilisateur pour l'évaluation online.
    """

    query_id: str

    is_positive: bool

    comment: Optional[str] = None