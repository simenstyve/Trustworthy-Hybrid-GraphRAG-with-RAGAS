from typing import (
    TypedDict,
    List,
    Dict,
    Any,
    Optional,
)


class AgentState(TypedDict, total=False):
    """
    Global state shared across LangGraph agents.

    IMPORTANT:
    - Fields are replaced by default.
    - We intentionally do NOT use operator.add here.
    - This prevents token / document inflation during retries.

    Memory scopes:
    - thread_id -> LangGraph checkpointer / short-term memory
    - user_id   -> Long-Term Memory Store
    """

    # =====================================================
    # USER INPUT
    # =====================================================

    query: str
    top_k: int

    disable_cache: bool
    evaluation_mode: bool

    # =====================================================
    # USER IDENTITY / MEMORY SCOPE
    # =====================================================
    #
    # user_id:
    #     Stable identifier used by Long-Term Memory.
    #
    # thread_id is intentionally NOT duplicated here.
    # It is supplied through:
    #
    # config = {
    #     "configurable": {
    #         "thread_id": "..."
    #     }
    # }
    #
    # and may also be present in metadata for logging.
    #
    # =====================================================

    user_id: Optional[str]

    # =====================================================
    # LONG-TERM MEMORY
    # =====================================================
    #
    # long_term_memories:
    #     Relevant memories retrieved for this user/query.
    #
    # memory_context:
    #     Formatted version of retrieved memories that can
    #     be consumed by downstream reasoning agents.
    #
    # memories_to_save:
    #     Candidate durable memories proposed during the
    #     workflow.
    #
    # saved_memories:
    #     Memories actually persisted by memory_write_agent.
    #
    # memory_load_count / memory_write_count:
    #     Useful for API metadata and observability.
    #
    # =====================================================

    long_term_memories: List[
        Dict[str, Any]
    ]

    memory_context: Optional[str]

    memories_to_save: List[
        Dict[str, Any]
    ]

    saved_memories: List[
        Dict[str, Any]
    ]

    memory_load_count: int
    memory_write_count: int

    # =====================================================
    # PLANNER OUTPUT
    # =====================================================

    query_type: str

    use_graph: bool
    use_vector: bool

    focus_area: str

    plan_steps: List[str]
    entities: List[str]

    # =====================================================
    # RETRIEVAL
    # =====================================================
    #
    # No operator.add:
    #
    # If retrieval executes again during a retry, the new
    # retrieved document list replaces the previous one.
    #
    # =====================================================

    retrieved_docs: List[
        Dict[str, Any]
    ]

    # =====================================================
    # ANALYSIS / GENERATION
    # =====================================================
    #
    # These values are replaced each time the relevant
    # agent executes.
    #
    # =====================================================

    analysis: Optional[
        Dict[str, Any]
    ]

    evidence_items: Optional[
        List[
            Dict[str, Any]
        ]
    ]

    validated_facts: Optional[
        List[
            Dict[str, Any]
        ]
    ]

    unsupported_points: Optional[
        List[str]
    ]

    contradictions: Optional[
        List[
            Dict[str, Any]
        ]
    ]

    final_report: Optional[str]

    # =====================================================
    # GUARDRAIL
    # =====================================================

    guardrail_status: Optional[str]
    # possible values:
    # passed
    # failed
    # failed_terminal
    # retrieval_failure
    # skipped
    # error

    guardrail_reason: Optional[str]

    guardrail_score: Optional[float]

    guardrail_reason_history: Optional[
        List[str]
    ]

    guardrail_retry_count: Optional[int]

    stop_due_to_repeated_grounding_failure: Optional[
        bool
    ]

    # =====================================================
    # CACHE / METADATA
    # =====================================================

    cache_hit: Optional[bool]

    metadata: Dict[
        str,
        Any
    ]

    # =====================================================
    # CONTROL FLOW
    # =====================================================

    current_step: Optional[str]

    retry_count: int

    retry_mode: Optional[str]

    force_deterministic_reporter: Optional[
        bool
    ]

    disable_llm_formatter: Optional[
        bool
    ]

    strict_evidence_ids_only: Optional[
        bool
    ]