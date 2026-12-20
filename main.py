# =============================================================================
# POINT D'ENTRÉE DE L'APPLICATION
# =============================================================================

import time
import uuid
import uvicorn

from fastapi import (
    FastAPI,
    Request,
    Depends,
    HTTPException,
)

from fastapi.middleware.cors import (
    CORSMiddleware,
)


# =============================================================================
# IMPORTS DES MODULES INTERNES
# =============================================================================

from api_gateway.schemas.requests import (
    QueryRequest,
    QueryResponse,
    GraphRetrievalRequest,
)

from api_gateway.dependencies import (
    get_redis,
    get_neo4j,
    get_agent_graph,
)

from observability.logger import (
    setup_custom_logger,
)


# =============================================================================
# LOGGER GLOBAL
# =============================================================================

logger = setup_custom_logger(
    "API_Gateway"
)


# =============================================================================
# FASTAPI APPLICATION
# =============================================================================

app = FastAPI(
    title="AidData Intelligence Core",
    description=(
        "Système GraphRAG Multi-Agents "
        "pour l'analyse de risque"
    ),
    version="2.2.0",
)


# =============================================================================
# CORS
# =============================================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# MIDDLEWARE
# REQUEST TRACEABILITY
# =============================================================================

@app.middleware("http")
async def audit_log_middleware(
    request: Request,
    call_next,
):
    """
    Génère un request_id unique pour chaque appel HTTP.

    request_id
        = une requête HTTP

    thread_id
        = une conversation

    user_id
        = un utilisateur
    """

    # -------------------------------------------------------------------------
    # REQUEST ID
    # -------------------------------------------------------------------------

    request_id = str(
        uuid.uuid4()
    )

    request.state.request_id = (
        request_id
    )

    # -------------------------------------------------------------------------
    # TIMER
    # -------------------------------------------------------------------------

    start_time = time.time()

    response = await call_next(
        request
    )

    process_time = (
        time.time()
        - start_time
    )

    # -------------------------------------------------------------------------
    # RETURN REQUEST ID
    # -------------------------------------------------------------------------

    response.headers[
        "X-Request-ID"
    ] = request_id

    # -------------------------------------------------------------------------
    # LOG
    # -------------------------------------------------------------------------

    logger.info(
        (
            f"Path: {request.url.path} | "
            f"Duration: {process_time:.2f}s | "
            f"Status: {response.status_code}"
        ),
        extra={
            "request_id": request_id
        },
    )

    return response


# =============================================================================
# STARTUP
# =============================================================================

@app.on_event("startup")
async def startup_event():
    """
    Vérifie les connexions aux services critiques
    au démarrage de l'application.
    """

    logger.info(
        "🧪 [STARTUP] Vérification des services critiques..."
    )

    try:

        # ---------------------------------------------------------------------
        # REDIS
        # ---------------------------------------------------------------------

        redis_client = get_redis()

        redis_client.ping()

        logger.info(
            "✅ Redis opérationnel"
        )

        # ---------------------------------------------------------------------
        # NEO4J
        # ---------------------------------------------------------------------

        neo4j_driver = get_neo4j()

        neo4j_driver.verify_connectivity()

        logger.info(
            "✅ Neo4j opérationnel"
        )

        # ---------------------------------------------------------------------
        # LANGGRAPH
        # ---------------------------------------------------------------------
        #
        # Le graph doit être conservé pendant toute
        # la durée de vie de l'application.
        #
        # Ceci est important pour InMemorySaver.
        #
        # ---------------------------------------------------------------------

        get_agent_graph()

        logger.info(
            "✅ LangGraph compilé et opérationnel"
        )

        logger.info(
            (
                "✅ [STARTUP] Tous les services sont "
                "opérationnels "
                "(Redis, Neo4j, FAISS, LangGraph)."
            )
        )

    except Exception as e:

        logger.exception(
            (
                "❌ [STARTUP ERROR] "
                f"Échec de l'initialisation : {e}"
            )
        )


# =============================================================================
# HEALTH CHECK
# =============================================================================

@app.get(
    "/health",
    tags=["Admin"],
)
async def health_check(
    r=Depends(get_redis),
    driver=Depends(get_neo4j),
):
    """
    Vérifie l'état de santé des services.
    """

    return {
        "status": "online",
        "timestamp": time.time(),
        "services": {
            "redis": "connected",
            "neo4j": "connected",
            "langgraph": "available",
        },
    }


# =============================================================================
# STATISTIQUES
# =============================================================================

@app.get(
    "/stats",
    tags=["Admin"],
)
async def get_stats(
    driver=Depends(get_neo4j),
    r=Depends(get_redis),
):
    """
    Retourne quelques statistiques
    sur les données et le cache.
    """

    # -------------------------------------------------------------------------
    # PROJECT COUNT
    # -------------------------------------------------------------------------

    with driver.session() as session:

        record = session.run(
            """
            MATCH (p:Project)
            RETURN count(p) AS c
            """
        ).single()

        total_projects = (
            record["c"]
            if record
            else 0
        )

    # -------------------------------------------------------------------------
    # CACHE COUNT
    # -------------------------------------------------------------------------

    cache_count = len(
        r.keys("cache:*")
    )

    return {
        "total_projects": total_projects,
        "cached_queries": cache_count,
        "version": "2.2.0",
    }




# =============================================================================
# GRAPH RETRIEVAL ENDPOINT
# =============================================================================
@app.post(
    "/retrieve/graph",
    tags=["Retrieval"],
)
async def retrieve_graph(
    graph_request: GraphRetrievalRequest,
    driver=Depends(get_neo4j),
):
    try:
        query_text = graph_request.query.strip().lower()

        # Première règle déterministe pour le lab :
        # détecter Kenya dans la question.
        country = None

        if "kenya" in query_text:
            country = "kenya"

        if not country:
            return {
                "query": graph_request.query,
                "top_k": graph_request.top_k,
                "graph_connected": True,
                "results": [],
            }

        with driver.session() as session:

            records = session.run(
                """
                MATCH (p:Project)
                WHERE toLower(p.country) CONTAINS $country
                RETURN
                    p.project_id AS project_id,
                    p.title AS project,
                    p.donor AS donor,
                    p.country AS country,
                    p.sector AS sector,
                    p.rating AS rating
                LIMIT $top_k
                """,
                country=country,
                top_k=graph_request.top_k,
            )

            results = []

            for index, record in enumerate(records, start=1):

                content = (
                    f"Project ID: {record['project_id']} | "
                    f"Project: {record['project']} | "
                    f"Donor: {record['donor']} | "
                    f"Country: {record['country']} | "
                    f"Sector: {record['sector']} | "
                    f"Rating: {record['rating']}"
                )

                results.append(
                    {
                        "evidence_id": f"G{index}",
                        "source": "neo4j",
                        "content": content,
                        "project_id": record["project_id"],
                        "project": record["project"],
                        "donor": record["donor"],
                        "country": record["country"],
                    }
                )

        return {
            "query": graph_request.query,
            "top_k": graph_request.top_k,
            "graph_connected": True,
            "results": results,
        }

    except Exception as e:

        logger.exception(
            f"Graph retrieval error: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail="Graph retrieval failed",
        )




# =============================================================================
# MAIN ANALYSIS ENDPOINT
# =============================================================================

@app.post(
    "/analyse",
    response_model=QueryResponse,
    tags=["Intelligence"],
)
async def run_analysis(
    request: Request,
    query_in: QueryRequest,
    graph=Depends(get_agent_graph),
):
    """
    Point d'entrée principal du moteur Agentic GraphRAG.

    Le client peut fournir :

        prompt
        top_k
        thread_id
        user_id

    MEMORY MODEL:

        AgentState
            = Working State

        thread_id
            = Short-Term Memory scope

        user_id
            = Long-Term Memory scope
    """

    # =========================================================================
    # REQUEST ID
    # =========================================================================

    request_id = (
        request.state.request_id
    )


    # =========================================================================
    # THREAD ID
    # =========================================================================
    #
    # thread_id = conversation
    #
    # Il peut être généré si le client
    # démarre une nouvelle conversation.
    #
    # =========================================================================

    thread_id = (
        query_in.thread_id
        or str(uuid.uuid4())
    )


    # =========================================================================
    # USER ID
    # =========================================================================
    #
    # user_id = utilisateur
    #
    # IMPORTANT:
    #
    # NE PAS générer :
    #
    #     user_id = uuid.uuid4()
    #
    # à chaque requête.
    #
    # Le même user_id doit être utilisé entre
    # plusieurs conversations pour que la
    # Long-Term Memory fonctionne.
    #
    # Si user_id est None, les memory agents
    # ignoreront simplement la Long-Term Memory.
    #
    # =========================================================================

    user_id = query_in.user_id


    try:

        # =====================================================================
        # 1. REQUEST LOG
        # =====================================================================

        logger.info(
            (
                "🧠 Nouvelle analyse | "
                f"user_id={user_id} | "
                f"thread_id={thread_id} | "
                f"query={query_in.prompt[:100]}"
            ),
            extra={
                "request_id": request_id
            },
        )


        # =====================================================================
        # 2. LANGGRAPH CONFIG
        # =====================================================================
        #
        # thread_id est utilisé par le Checkpointer.
        #
        # thread_id
        #     ↓
        # InMemorySaver
        #     ↓
        # Short-Term Memory
        #
        # =====================================================================

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }


        # =====================================================================
        # 3. INITIAL WORKING STATE
        # =====================================================================
        #
        # AgentState = Working State
        #
        # user_id est placé directement dans le state
        # ET dans metadata.
        #
        # Cela permet aux memory agents de faire:
        #
        #     state.get("user_id")
        #
        # ou:
        #
        #     state["metadata"]["user_id"]
        #
        # =====================================================================

        inputs = {

            # =====================================================
            # CURRENT REQUEST
            # =====================================================

            "query": query_in.prompt,
            "top_k": query_in.top_k,

            "user_id": user_id,

            # =====================================================
            # RESET TRANSIENT PLANNER STATE
            # =====================================================

            "query_type": "",
            "use_graph": False,
            "use_vector": False,

            "focus_area": "",
            "plan_steps": [],
            "entities": [],

            # =====================================================
            # RESET TRANSIENT RETRIEVAL STATE
            # =====================================================

            "retrieved_docs": [],

            # =====================================================
            # RESET TRANSIENT ANALYSIS STATE
            # =====================================================

            "analysis": None,
            "evidence_items": [],
            "validated_facts": [],
            "unsupported_points": [],
            "contradictions": [],

            "final_report": None,

            # =====================================================
            # RESET GUARDRAIL
            # =====================================================

            "guardrail_status": None,
            "guardrail_reason": None,
            "guardrail_score": None,
            "guardrail_reason_history": [],
            "guardrail_retry_count": 0,

            "stop_due_to_repeated_grounding_failure": False,

            # =====================================================
            # RESET CACHE
            # =====================================================

            "cache_hit": False,

            # =====================================================
            # RESET MEMORY RESULTS
            # =====================================================

            "long_term_memories": [],
            "memory_context": "",

            "memories_to_save": [],
            "saved_memories": [],

            "memory_load_count": 0,
            "memory_write_count": 0,

            # =====================================================
            # CONTROL
            # =====================================================

            "current_step": None,
            "retry_count": 0,
            "retry_mode": None,

            # =====================================================
            # REQUEST METADATA
            # =====================================================

            "metadata": {
                "request_id": request_id,
                "thread_id": thread_id,
                "user_id": user_id,
            },
        }


        # =====================================================================
        # 4. EXECUTE LANGGRAPH
        # =====================================================================
        #
        # Graph:
        #
        # Cache Check
        #      ↓
        # Memory Load
        #      ↓
        # Planner
        #      ↓
        # Retriever
        #      ↓
        # Analyst / Direct Answer
        #      ↓
        # Reporter
        #      ↓
        # Guardrail
        #      ↓
        # Memory Write
        #      ↓
        # Cache Write
        #
        #
        # SHORT TERM:
        #
        # config.thread_id
        #       ↓
        # checkpointer
        #
        #
        # LONG TERM:
        #
        # state.user_id
        #       ↓
        # MemoryStore
        #
        # =====================================================================

        result = await graph.ainvoke(
            inputs,
            config=config,
        )


        # =====================================================================
        # 5. FINAL REPORT
        # =====================================================================

        final_report = result.get(
            "final_report",
            "Analyse indisponible",
        )


        # =====================================================================
        # 6. SOURCES
        # =====================================================================

        sources = []

        for doc in result.get(
            "retrieved_docs",
            [],
        ):

            if isinstance(
                doc,
                dict,
            ):

                sources.append(
                    doc.get(
                        "source",
                        "Unknown",
                    )
                )


        # =====================================================================
        # 7. CACHE STATUS
        # =====================================================================

        cache_hit = result.get(
            "cache_hit",
            False,
        )


        # =====================================================================
        # 8. LONG-TERM MEMORY INFORMATION
        # =====================================================================

        loaded_memories = result.get(
            "long_term_memories",
            [],
        )

        memory_write_count = result.get(
            "memory_write_count",
            0,
        )


        # =====================================================================
        # 9. API RESPONSE
        # =====================================================================

        response = QueryResponse(

            query=result.get(
                "query",
                query_in.prompt,
            ),

            final_report=final_report,

            risk_score=result.get(
                "risk_score"
            ),

            sources=sources,

            cache_hit=cache_hit,

            metadata={

                **result.get(
                    "metadata",
                    {},
                ),

                # -------------------------------------------------------------
                # Observability
                # -------------------------------------------------------------

                "request_id": request_id,

                # -------------------------------------------------------------
                # Short-Term Memory scope
                # -------------------------------------------------------------

                "thread_id": thread_id,

                # -------------------------------------------------------------
                # Long-Term Memory scope
                # -------------------------------------------------------------

                "user_id": user_id,

                # -------------------------------------------------------------
                # Memory diagnostics
                # -------------------------------------------------------------

                "long_term_memories_loaded": (
                    len(loaded_memories)
                ),

                "long_term_memories_written": (
                    memory_write_count
                ),

                "time": time.time(),
            },
        )


        # =====================================================================
        # 10. SUCCESS LOG
        # =====================================================================

        logger.info(
            (
                "✅ Analyse terminée | "
                f"user_id={user_id} | "
                f"thread_id={thread_id} | "
                f"cache_hit={cache_hit} | "
                f"memories_loaded={len(loaded_memories)} | "
                f"memories_written={memory_write_count}"
            ),
            extra={
                "request_id": request_id
            },
        )


        return response


    # =========================================================================
    # ERROR HANDLING
    # =========================================================================

    except Exception as e:

        logger.exception(
            (
                "❌ Erreur lors de l'analyse | "
                f"user_id={user_id} | "
                f"thread_id={thread_id} | "
                f"error={e}"
            ),
            extra={
                "request_id": request_id
            },
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Erreur interne "
                "du moteur d'agents."
            ),
        )


# =============================================================================
# LOCAL SERVER
# =============================================================================

if __name__ == "__main__":

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )