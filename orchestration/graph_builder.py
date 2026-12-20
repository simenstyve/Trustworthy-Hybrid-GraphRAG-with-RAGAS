"""
LangGraph workflow orchestration.

Architecture
------------
Working state:
    AgentState

Short-term memory:
    LangGraph Checkpointer + thread_id

Long-term memory:
    Dedicated Memory Store + user_id

Enterprise knowledge:
    Neo4j + FAISS/BM25 retrieval

Semantic cache:
    Redis semantic cache

Important design principle
--------------------------
User-memory questions are resolved BEFORE the enterprise RAG
pipeline and BEFORE the semantic response cache.

This avoids:
- sending personal-memory questions to AidData retrieval
- returning an enterprise RAG answer for a personal question
- semantic-cache collisions across user-memory queries
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver

from orchestration.state import AgentState
from orchestration.experiment_config import CONFIG

from agents.cache import (
    cache_check_agent,
    cache_write_agent,
)

from agents.planner import planner_agent
from agents.retriever import retrieval_agent
from agents.analyst import risk_analysis_agent

from agents.reporter import (
    report_generator_agent,
)

from agents.direct_answer import (
    direct_graph_answer_agent,
)

from orchestration.evaluator_node import (
    online_guardrail_node,
)

from agents.memory.long_term_memory import (
    memory_load_agent,
    memory_write_agent,
    memory_answer_agent,
)


# =========================================================
# SHORT-TERM MEMORY / CHECKPOINTER
# =========================================================
#
# Working State:
#     AgentState
#
# Short-Term Memory:
#     Checkpointer + thread_id
#
# Long-Term Memory:
#     Memory Store + user_id
#
# InMemorySaver is appropriate for development / learning.
#
# IMPORTANT:
#     It is lost when the application process restarts.
#
# Production:
#     Replace with a persistent checkpointer such as
#     PostgreSQL.
#
# =========================================================

checkpointer = InMemorySaver()


# =========================================================
# LONG-TERM MEMORY LOOKUP PATTERNS
# =========================================================
#
# These patterns identify explicit questions about information
# stored in the user's Long-Term Memory.
#
# Routing remains deterministic.
#
# The LLM does NOT decide whether enterprise RAG should run.
#
# =========================================================

MEMORY_LOOKUP_PATTERNS = (

    # -----------------------------------------------------
    # Preferred region
    # -----------------------------------------------------

    "quelle est ma région préférée",
    "quelle est ma region preferee",
    "quelle est ma région favorite",
    "quelle est ma region favorite",

    "what is my preferred region",
    "what's my preferred region",
    "what is my favorite region",
    "what's my favorite region",

    # -----------------------------------------------------
    # Preferred language
    # -----------------------------------------------------

    "quelle est ma langue préférée",
    "quelle est ma langue preferee",

    "what is my preferred language",
    "what's my preferred language",

    # -----------------------------------------------------
    # Generic preferences
    # -----------------------------------------------------

    "qu'est-ce que je préfère",
    "qu est-ce que je préfère",
    "qu'est ce que je préfère",
    "que préfères-tu pour moi",

    "what do i prefer",
    "what are my preferences",

    # -----------------------------------------------------
    # Generic memory questions
    # -----------------------------------------------------

    "que sais-tu de moi",
    "que sais tu de moi",
    "qu'est-ce que tu sais de moi",
    "qu est ce que tu sais de moi",

    "what do you know about me",
    "what do you remember about me",
    "what do you remember",
)


# =========================================================
# LONG-TERM MEMORY ROUTER
# =========================================================

def route_after_memory_load(
    state: AgentState,
):
    """
    Decide whether the query should be answered from
    Long-Term Memory or continue through the normal
    enterprise workflow.

    Memory questions:
        memory_load
            -> memory_answer
            -> END

    Enterprise questions:
        memory_load
            -> cache_check
            -> planner
            -> retrieval
            -> ...

    This routing is deterministic.
    """

    query = (
        state.get("query")
        or ""
    )

    normalized_query = (
        query
        .strip()
        .lower()
    )

    # -----------------------------------------------------
    # MEMORY LOOKUP
    # -----------------------------------------------------

    if any(
        pattern in normalized_query
        for pattern in MEMORY_LOOKUP_PATTERNS
    ):
        return "memory_answer"

    # -----------------------------------------------------
    # NORMAL ENTERPRISE REQUEST
    # -----------------------------------------------------

    return "cache_check"


# =========================================================
# CACHE ROUTER
# =========================================================

def route_after_cache(
    state: AgentState,
):
    """
    Semantic cache routing.

    Cache HIT:
        -> END

    Cache MISS:
        -> Planner

    Long-Term Memory has already been loaded before this
    point.
    """

    if state.get("cache_hit"):
        return "end"

    return "planner"


# =========================================================
# PLANNER ROUTER
# =========================================================

def route_after_planner(
    state: AgentState,
):
    """
    Route according to deterministic planner decisions.

    Retrieval is used whenever graph or vector retrieval
    has been enabled by the planner.
    """

    if (
        state.get("use_graph")
        or state.get("use_vector")
    ):
        return "retrieval"

    return "report_generator"


# =========================================================
# RETRIEVAL ROUTER
# =========================================================

DIRECT_ANSWER_TYPES = {

    # -----------------------------------------------------
    # Aggregations
    # -----------------------------------------------------

    "aggregation",
    "count",
    "avg_rating",

    # -----------------------------------------------------
    # Rankings
    # -----------------------------------------------------

    "ranking",
    "top",

    # -----------------------------------------------------
    # Entity lookups
    # -----------------------------------------------------

    "entity_lookup",
    "donors",

    # -----------------------------------------------------
    # Neo4j grouped reasoning
    # -----------------------------------------------------

    "country_donor_risk",
}


def route_after_retrieval(
    state: AgentState,
):
    """
    Some graph queries are deterministic and can be answered
    directly from structured retrieval results.

    More analytical queries continue through the Analyst.
    """

    query_type = state.get(
        "query_type",
        "",
    )

    if query_type in DIRECT_ANSWER_TYPES:
        return "direct_answer"

    return "risk_analysis"


# =========================================================
# GUARDRAIL ROUTER
# =========================================================

def route_after_guardrail(
    state: AgentState,
):
    """
    Route according to groundedness / validation status.

    passed
        -> Long-Term Memory processing

    failed
        -> retry analysis

    retrieval_failure / failed_terminal
        -> END
    """

    status = state.get(
        "guardrail_status"
    )

    # -----------------------------------------------------
    # VALIDATION PASSED
    # -----------------------------------------------------
    #
    # Durable memory writes are allowed only after
    # successful validation for normal RAG responses.
    #
    # -----------------------------------------------------

    if status == "passed":
        return "memory_write"

    # -----------------------------------------------------
    # TERMINAL FAILURE
    # -----------------------------------------------------

    if status in (
        "retrieval_failure",
        "failed_terminal",
    ):
        return "end"

    # -----------------------------------------------------
    # RETRY
    # -----------------------------------------------------

    if status == "failed":
        return "risk_analysis"

    return "end"


# =========================================================
# MEMORY WRITE ROUTER
# =========================================================

def route_after_memory_write(
    state: AgentState,
):
    """
    Preserve the existing direct-answer cache behaviour.

    Normal agentic response:
        memory_write
            -> cache_write
            -> END

    Deterministic direct answer:
        memory_write
            -> END
    """

    query_type = state.get(
        "query_type",
        "",
    )

    if query_type in DIRECT_ANSWER_TYPES:
        return "end"

    return "cache_write"


# =========================================================
# GRAPH COMPILATION
# =========================================================

def compile_workflow():

    # =====================================================
    # CREATE GRAPH
    # =====================================================
    #
    # AgentState is the shared working state.
    #
    # Every node receives the current state and returns
    # state updates.
    #
    # =====================================================

    workflow = StateGraph(
        AgentState
    )

    # =====================================================
    # NODES
    # =====================================================

    # -----------------------------------------------------
    # LONG-TERM MEMORY READ
    # -----------------------------------------------------
    #
    # Inputs:
    #     user_id
    #     query
    #
    # Outputs:
    #     long_term_memories
    #     memory_context
    #
    # -----------------------------------------------------

    workflow.add_node(
        "memory_load",
        memory_load_agent,
    )

    # -----------------------------------------------------
    # LONG-TERM MEMORY ANSWER
    # -----------------------------------------------------
    #
    # Used for explicit questions about remembered user
    # information.
    #
    # Example:
    #
    #     Quelle est ma région préférée ?
    #
    # This node bypasses enterprise RAG.
    #
    # -----------------------------------------------------

    workflow.add_node(
        "memory_answer",
        memory_answer_agent,
    )

    # -----------------------------------------------------
    # SEMANTIC CACHE READ
    # -----------------------------------------------------

    workflow.add_node(
        "cache_check",
        cache_check_agent,
    )

    # -----------------------------------------------------
    # PLANNER
    # -----------------------------------------------------

    workflow.add_node(
        "planner",
        planner_agent,
    )

    # -----------------------------------------------------
    # ENTERPRISE RAG RETRIEVAL
    # -----------------------------------------------------

    workflow.add_node(
        "retrieval",
        retrieval_agent,
    )

    # -----------------------------------------------------
    # ANALYST
    # -----------------------------------------------------

    workflow.add_node(
        "risk_analysis",
        risk_analysis_agent,
    )

    # -----------------------------------------------------
    # REPORTER
    # -----------------------------------------------------

    workflow.add_node(
        "report_generator",
        report_generator_agent,
    )

    # -----------------------------------------------------
    # DETERMINISTIC GRAPH ANSWER
    # -----------------------------------------------------

    workflow.add_node(
        "direct_answer",
        direct_graph_answer_agent,
    )

    # -----------------------------------------------------
    # ONLINE GUARDRAIL
    # -----------------------------------------------------

    workflow.add_node(
        "guardrail",
        online_guardrail_node,
    )

    # -----------------------------------------------------
    # LONG-TERM MEMORY WRITE
    # -----------------------------------------------------
    #
    # Stores selected durable user information.
    #
    # -----------------------------------------------------

    workflow.add_node(
        "memory_write",
        memory_write_agent,
    )

    # -----------------------------------------------------
    # SEMANTIC CACHE WRITE
    # -----------------------------------------------------

    workflow.add_node(
        "cache_write",
        cache_write_agent,
    )

    # =====================================================
    # ENTRY POINT
    # =====================================================
    #
    # IMPORTANT:
    #
    # Long-Term Memory is checked BEFORE Redis semantic
    # cache.
    #
    # This prevents a query such as:
    #
    #     "Quelle est ma région préférée ?"
    #
    # from receiving an answer previously cached from the
    # enterprise RAG pipeline.
    #
    # =====================================================

    workflow.set_entry_point(
        "memory_load"
    )

    # =====================================================
    # LONG-TERM MEMORY ROUTING
    # =====================================================
    #
    # Personal-memory question:
    #
    #     memory_load
    #         -> memory_answer
    #         -> END
    #
    # Normal enterprise question:
    #
    #     memory_load
    #         -> cache_check
    #
    # =====================================================

    workflow.add_conditional_edges(

        "memory_load",

        route_after_memory_load,

        {
            "memory_answer": "memory_answer",
            "cache_check": "cache_check",
        },
    )

    # =====================================================
    # MEMORY ANSWER → END
    # =====================================================
    #
    # A memory lookup does not require:
    #
    #     Planner
    #     Neo4j
    #     FAISS enterprise retrieval
    #     BM25
    #     Analyst
    #     Reporter
    #     Guardrail
    #
    # The answer comes directly from the user-scoped
    # Long-Term Memory Store.
    #
    # =====================================================

    workflow.add_edge(
        "memory_answer",
        END,
    )

    # =====================================================
    # CACHE ROUTING
    # =====================================================
    #
    # HIT:
    #     -> END
    #
    # MISS:
    #     -> Planner
    #
    # =====================================================

    workflow.add_conditional_edges(

        "cache_check",

        route_after_cache,

        {
            "end": END,
            "planner": "planner",
        },
    )

    # =====================================================
    # PLANNER ROUTING
    # =====================================================

    workflow.add_conditional_edges(

        "planner",

        route_after_planner,

        {
            "retrieval": "retrieval",
            "report_generator": "report_generator",
        },
    )

    # =====================================================
    # RETRIEVAL ROUTING
    # =====================================================

    workflow.add_conditional_edges(

        "retrieval",

        route_after_retrieval,

        {
            "risk_analysis": "risk_analysis",
            "direct_answer": "direct_answer",
        },
    )

    # =====================================================
    # ANALYSIS → REPORT
    # =====================================================

    workflow.add_edge(
        "risk_analysis",
        "report_generator",
    )

    # =====================================================
    # REPORT → GUARDRAIL / MEMORY
    # =====================================================

    if CONFIG.enable_guardrail:

        workflow.add_edge(
            "report_generator",
            "guardrail",
        )

    else:

        # If guardrails are disabled, proceed directly
        # to memory processing.
        workflow.add_edge(
            "report_generator",
            "memory_write",
        )

    # =====================================================
    # GUARDRAIL ROUTING
    # =====================================================

    workflow.add_conditional_edges(

        "guardrail",

        route_after_guardrail,

        {
            # Retry analysis.
            "risk_analysis": "risk_analysis",

            # Successful validation.
            "memory_write": "memory_write",

            # Terminal failure.
            "end": END,
        },
    )

    # =====================================================
    # DIRECT ANSWER → MEMORY PROCESSING
    # =====================================================
    #
    # Deterministic direct answers may still perform
    # memory processing.
    #
    # They continue to bypass semantic cache persistence
    # through route_after_memory_write().
    #
    # =====================================================

    workflow.add_edge(
        "direct_answer",
        "memory_write",
    )

    # =====================================================
    # LONG-TERM MEMORY WRITE ROUTING
    # =====================================================

    workflow.add_conditional_edges(

        "memory_write",

        route_after_memory_write,

        {
            "cache_write": "cache_write",
            "end": END,
        },
    )

    # =====================================================
    # CACHE WRITE → END
    # =====================================================

    workflow.add_edge(
        "cache_write",
        END,
    )

    # =====================================================
    # COMPILE WITH SHORT-TERM MEMORY
    # =====================================================
    #
    # main.py must provide:
    #
    # config = {
    #     "configurable": {
    #         "thread_id": "conversation-123"
    #     }
    # }
    #
    #
    # thread_id
    #     ↓
    # LangGraph Checkpointer
    #     ↓
    # Thread-scoped Short-Term Memory
    #
    #
    # user_id
    #     ↓
    # Long-Term Memory Store
    #     ↓
    # Cross-thread persistent user memory
    #
    # =====================================================

    return workflow.compile(
        checkpointer=checkpointer
    )