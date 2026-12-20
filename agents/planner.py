from typing import Dict, List, Any, Literal, Optional
import re

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

from orchestration.state import AgentState
from observability.logger import setup_custom_logger

from orchestration.experiment_config import CONFIG

logger = setup_custom_logger("PlannerAgent")


# =========================================================
# QUERY TYPES
# =========================================================

QUERY_TYPES = [
    # graph-only
    "count",
    "aggregation",
    "avg_rating",
    "entity_lookup",
    "ranking",
    "donors",
    "top",
    "country_donor_risk",

    # hybrid
    "comparison",
    "temporal_analysis",
    "risk_synthesis",
    "risk_extraction",
    "consistency_check",
    "summary",
    "hybrid_reasoning",

    # fallback
    "default",
]


GRAPH_ONLY_TYPES = {
    "count",
    "aggregation",
    "avg_rating",
    "entity_lookup",
    "ranking",
    "donors",
    "top",
}

HYBRID_TYPES = {
    "comparison",
    "temporal_analysis",
    "risk_synthesis",
    "risk_extraction",
    "consistency_check",
    "summary",
    "hybrid_reasoning",
    "default",
    "country_donor_risk"
}


# =========================================================
# STRUCTURED OUTPUT
# =========================================================

class RetrievalSubQuestion(BaseModel):
    sub_question: str = Field(
        ...,
        description="Atomic retrieval question"
    )
    answer_type: Literal[
        "fact",
        "list",
        "comparison",
        "summary",
        "trend",
    ] = "fact"
    retrieval_mode: Literal[
        "graph",
        "vector",
        "hybrid",
    ] = "hybrid"
    required_fields: List[str] = Field(default_factory=list)


class PlannerExtraction(BaseModel):
    user_intent: str = "grounded retrieval"
    answer_style: Literal[
        "direct",
        "bullet",
        "comparison",
        "summary",
    ] = "bullet"
    focus_area: str = "general"
    entities: List[str] = Field(default_factory=list)
    must_answer: List[str] = Field(default_factory=list)
    non_goals: List[str] = Field(default_factory=list)
    sub_questions: List[RetrievalSubQuestion] = Field(default_factory=list)


# =========================================================
# LLM
# =========================================================

def get_planner_llm():
    return ChatOpenAI(
        model="gpt-4o",
        temperature=0,
    )


# =========================================================
# HELPERS
# =========================================================

def normalize_query_type(qt: str) -> str:
    qt = (qt or "").lower().strip()
    return qt if qt in QUERY_TYPES else "default"


def sanitize_text(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def contains_any(q: str, terms: List[str]) -> bool:
    return any(term in q for term in terms)


def infer_answer_style(query_type: str) -> str:
    if query_type in {"comparison"}:
        return "comparison"
    if query_type in {"summary", "risk_synthesis"}:
        return "summary"
    if query_type in {"ranking", "entity_lookup", "donors", "count", "aggregation", "avg_rating", "country_donor_risk"}:
        return "bullet"
    return "bullet"


def choose_retrieval_strategy(query_type: str) -> str:
    if query_type in {"count", "aggregation", "avg_rating", "ranking", "top", "country_donor_risk"}:
        return "graph_aggregation"

    if query_type in {"entity_lookup", "donors"}:
        return "graph_entity_lookup"

    if query_type in {"temporal_analysis"}:
        return "temporal_grounded"

    if query_type in {
        "comparison",
        "risk_extraction",
        "consistency_check",
        "summary",
        "risk_synthesis",
        "hybrid_reasoning",
        "default",
    }:
        return "hybrid_grounded"

    return "chunk_grounded"


# this is for experiments only, to override routing globally without changing the rule-based classification
def enforce_routing_rules(query_type: str) -> Dict[str, bool]:

    if CONFIG.retrieval_mode == "vector":
        return {"use_graph": False, "use_vector": True}

    if CONFIG.retrieval_mode == "graph":
        return {"use_graph": True, "use_vector": False}

    # hybrid mode
    logger.info(
        f"ROUTING DEBUG query_type={query_type}"
    )
    if query_type in {
        "risk_extraction",
    }:

        logger.info(
            "ROUTING DEBUG -> hybrid retrieval"
        )

        return {
            "use_graph": True,
            "use_vector": True,
        }

    return {"use_graph": True, "use_vector": True}



def detect_query_type_rule_based(query: str) -> str:
    q = sanitize_text(query).lower()

    # -----------------------------------------------------
    # TERM SETS
    # -----------------------------------------------------

    comparison_terms = [
        "compare",
        "comparison",
        "versus",
        " vs ",
        "comparer",
    ]

    temporal_terms = [
        "across years",
        "over time",
        "change across",
        "trend",
        "trends",
        "evolution",
        "évolution",
        "temporal",
        "timeline",
        "chronology",
        "historical",
        "historic",
        "year by year",
        "through time",
        "approval year",
        "approval years",
        "completion year",
        "completion years",
        "evaluation year",
        "evaluation years",
        "over the years",
    ]

    summary_terms = [
        "summary",
        "summarize",
        "summarise",
        "lesson",
        "lessons learned",
        "key takeaway",
        "key takeaways",
    ]

    entity_lookup_terms = [
        "distinct donors",
        "unique donors",
        "list donors",
    ]

    donor_lookup_terms = [
        "donor",
        "funded by",
        "donateur",
    ]

    aggregation_terms = [
        "how many",
        "count",
        "total number",
        "combien",
    ]

    avg_terms = [
        "average",
        "avg",
        "moyen",
    ]

    ranking_terms = [
        "top",
        "highest",
        "highest rating",
        "highest ratings",
        "lowest",
        "best rated",
        "worst rated",
    ]

    # -----------------------------------------------------
    # RISK TERMS
    # Keep precise to avoid over-routing
    # -----------------------------------------------------

    risk_terms = [
        "risk",
        "risks",

        "implementation delay",
        "implementation delays",

        "procurement delay",
        "procurement delays",
        "procurement bottleneck",
        "procurement bottlenecks",
        "procurement risk",
        "procurement risks",

        "fiduciary risk",
        "fiduciary risks",

        "governance risk",
        "governance risks",

        "corruption risk",
        "corruption risks",

        "operational constraint",
        "operational constraints",

        "technical difficulty",
        "technical difficulties",

        "technical challenge",
        "technical challenges",

        "delivery challenge",
        "delivery challenges",

        "barrier",
        "barriers",
        "execution barrier",
        "execution barriers",
        "technical barrier",
        "technical barriers",
    ]

    explicit_text_terms = [
        "explicitly mention",
        "explicitly mentioned",
        "project text",
        "project texts",
        "project document",
        "project documents",
        "project description",
        "project descriptions",
        "source text",
        "verbatim",
    ]

    country_graph_terms = [
        # donor-country network analysis
        "countries with donor risks",
        "country donor relationships",
        "donor-country relationships",
        "risk network",
        "co-funding network",
        "cofunding network",
        "donor graph",
        "graph relationships",

        # aggregation/network intent
        "most donor risks",
        "highest donor risks",
        "countries most exposed",

        # graph connectivity
        "connected countries",
        "connected donors",
        "network of donors",
    ]

    # -----------------------------------------------------
    # SIGNALS
    # -----------------------------------------------------

    has_risk_signal = contains_any(q, risk_terms)

    has_temporal_signal = (
        contains_any(q, temporal_terms)
        or re.search(r"\b(19|20)\d{2}\b", q) is not None
        or ("year" in q and has_risk_signal)
    )

    has_comparison_signal = contains_any(q, comparison_terms)

    has_explicit_text_signal = contains_any(q, explicit_text_terms)

    has_high_rating_signal = contains_any(
        q,
        [
            "high rating",
            "high ratings",
            "highest rating",
            "highest ratings",
        ],
    )

    has_issue_signal = contains_any(
        q,
        [
            "risk",
            "risks",
            "constraint",
            "constraints",
            "challenge",
            "challenges",
            "delay",
            "delays",
        ],
    )

    # -----------------------------------------------------
    # CLASSIFICATION ORDER
    # MOST SPECIFIC -> MOST GENERAL
    # -----------------------------------------------------

    # -----------------------------------------------------
    # CONSISTENCY CHECK
    # -----------------------------------------------------

    if (
        "consistency" in q
        or "inconsistency" in q
        or "contradiction" in q
        or (has_high_rating_signal and has_issue_signal)
    ):
        return "consistency_check"

    # -----------------------------------------------------
    # COUNTRY / DONOR GRAPH ANALYSIS
    # -----------------------------------------------------

    if contains_any(q, country_graph_terms):
        return "country_donor_risk"

    # -----------------------------------------------------
    # TEMPORAL ANALYSIS
    # -----------------------------------------------------

    if has_temporal_signal and (
        has_risk_signal
        or has_explicit_text_signal
        or "trend" in q
        or "over time" in q
    ):
        return "temporal_analysis"

    # -----------------------------------------------------
    # COMPARISON
    # -----------------------------------------------------

    if has_comparison_signal:
        return "comparison"

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    if contains_any(q, summary_terms):
        if has_risk_signal:
            return "risk_synthesis"
        return "summary"

    # -----------------------------------------------------
    # AGGREGATION
    # -----------------------------------------------------

    if (
        contains_any(q, ["how many", "total number", "combien"])
        or re.search(r"\bcount\b", q)
    ):
        return "aggregation"

    # -----------------------------------------------------
    # AVERAGES
    # -----------------------------------------------------

    if contains_any(q, avg_terms):
        return "avg_rating"

    # -----------------------------------------------------
    # ENTITY LOOKUP
    # -----------------------------------------------------

    if contains_any(q, entity_lookup_terms):
        return "entity_lookup"

    # -----------------------------------------------------
    # DONOR LOOKUP
    # -----------------------------------------------------

    if (
        contains_any(q, donor_lookup_terms)
        and not has_comparison_signal
        and not has_risk_signal
    ):
        return "donors"

    # -----------------------------------------------------
    # PURE RANKING
    # Avoid routing evidence-seeking questions here
    # -----------------------------------------------------

    if (
        contains_any(q, ranking_terms)
        and not has_risk_signal
        and not has_explicit_text_signal
        and not has_temporal_signal
    ):
        return "ranking"

    # -----------------------------------------------------
    # RISK EXTRACTION
    # KEEP LATE — broad semantic bucket
    # -----------------------------------------------------

    if has_risk_signal or has_explicit_text_signal:
        return "risk_extraction"

    # -----------------------------------------------------
    # DEFAULT
    # -----------------------------------------------------

    return "default"


def build_default_non_goals(query_type: str) -> List[str]:
    base = [
        "Do not infer unsupported entities.",
        "Do not hallucinate countries, donors, years, or ratings.",
        "Do not synthesize unsupported risks.",
        "Do not broaden retrieval beyond the explicit query intent.",
    ]

    if query_type in {"ranking", "aggregation", "avg_rating", "entity_lookup", "donors", "count", "country_donor_risk"}:
        base.append("Do not introduce narrative claims that require chunk evidence.")
    else:
        base.append("Do not produce claims unless grounded in retrieved evidence.")

    return base


def dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        value = sanitize_text(item)
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def infer_retrieval_mode(use_graph: bool, use_vector: bool) -> str:
    if use_graph and use_vector:
        return "hybrid"
    if use_graph:
        return "graph"
    return "vector"


def build_fallback_sub_questions(
    query: str,
    query_type: str,
    retrieval_mode: str,
) -> List[Dict[str, Any]]:
    answer_type = "fact"

    if query_type in {"ranking", "entity_lookup", "donors", "aggregation", "count", "country_donor_risk"}:
        answer_type = "list"
    elif query_type == "comparison":
        answer_type = "comparison"
    elif query_type in {"summary", "risk_synthesis"}:
        answer_type = "summary"
    elif query_type == "temporal_analysis":
        answer_type = "trend"

    return [
        {
            "sub_question": query,
            "answer_type": answer_type,
            "retrieval_mode": retrieval_mode,
            "required_fields": [],
        }
    ]


def post_process_extraction(
    query: str,
    query_type: str,
    use_graph: bool,
    use_vector: bool,
    extraction: Optional[PlannerExtraction],
) -> Dict[str, Any]:
    retrieval_mode = infer_retrieval_mode(use_graph, use_vector)
    answer_style = infer_answer_style(query_type)

    if extraction is None:
        return {
            "user_intent": query,
            "answer_style": answer_style,
            "focus_area": "fallback",
            "entities": [],
            "must_answer": [query],
            "non_goals": build_default_non_goals(query_type),
            "sub_questions": build_fallback_sub_questions(query, query_type, retrieval_mode),
        }

    must_answer = dedupe_preserve_order(extraction.must_answer or [query])
    non_goals = dedupe_preserve_order(
        (extraction.non_goals or []) + build_default_non_goals(query_type)
    )
    entities = dedupe_preserve_order(extraction.entities or [])
    focus_area = sanitize_text(extraction.focus_area) or "general"

    sub_questions = []
    for sq in extraction.sub_questions or []:
        sq_text = sanitize_text(sq.sub_question)
        if not sq_text:
            continue

        sub_questions.append(
            {
                "sub_question": sq_text,
                "answer_type": sq.answer_type,
                "retrieval_mode": retrieval_mode,
                "required_fields": sq.required_fields or [],
            }
        )

    if not sub_questions:
        sub_questions = build_fallback_sub_questions(query, query_type, retrieval_mode)

    return {
        "user_intent": sanitize_text(extraction.user_intent) or query,
        "answer_style": extraction.answer_style or answer_style,
        "focus_area": focus_area,
        "entities": entities,
        "must_answer": must_answer if must_answer else [query],
        "non_goals": non_goals,
        "sub_questions": sub_questions,
    }


# =========================================================
# MAIN PLANNER
# =========================================================

async def planner_agent(state: AgentState) -> Dict[str, Any]:
    request_id = state.get("metadata", {}).get("request_id", "no_id")
    query = sanitize_text(state.get("query", ""))

    forced_query_type = detect_query_type_rule_based(query)
    query_type = normalize_query_type(forced_query_type)
    routing = enforce_routing_rules(query_type)
    retrieval_strategy = choose_retrieval_strategy(query_type)

    logger.info(
        f"Planner classification raw='{query}' forced_type={forced_query_type} normalized_type={query_type}",
        extra={"request_id": request_id},
    )

    system_prompt = """
You are a planning support agent for a STRICT grounded hybrid RAG system.

Return VALID JSON only.

Your role is NOT to decide routing.
Routing is already decided deterministically.

Your role is only to extract:
- user_intent
- answer_style
- focus_area
- entities
- must_answer
- non_goals
- sub_questions

STRICT RULES:
- Keep the plan narrow and faithful to the query.
- Do not broaden scope.
- Do not add entities not present in the user query unless they are obvious domain labels.
- For evidence-seeking questions, make sub_questions atomic and retrieval-friendly.
- Prefer literal phrasing such as "explicitly mentioned" when present in the query.
- Never invent countries, donors, ratings, years, sectors, or project names.
- If the query is already atomic, return one sub_question only.
"""

    user_prompt = f"""
Question: {query}

Deterministic query_type: {query_type}
Deterministic retrieval_strategy: {retrieval_strategy}
Deterministic use_graph: {routing["use_graph"]}
Deterministic use_vector: {routing["use_vector"]}

Return only the extraction fields.
"""

    extraction: Optional[PlannerExtraction] = None

    try:
        structured_llm = get_planner_llm().with_structured_output(
            PlannerExtraction
        )
        extraction = await structured_llm.ainvoke(
            [
                ("system", system_prompt),
                ("user", user_prompt),
            ]
        )
    except Exception as e:
        logger.error(
            f"Planner extraction error: {e}",
            extra={"request_id": request_id},
        )

    enriched = post_process_extraction(
        query=query,
        query_type=query_type,
        use_graph=routing["use_graph"],
        use_vector=routing["use_vector"],
        extraction=extraction,
    )

    logger.info(
        f"PLAN type={query_type} strategy={retrieval_strategy} graph={routing['use_graph']} vector={routing['use_vector']}",
        extra={"request_id": request_id},
    )

    return {
        "query": query,
        "query_type": query_type,
        "retrieval_strategy": retrieval_strategy,
        "user_intent": enriched["user_intent"],
        "answer_style": enriched["answer_style"],
        "use_graph": routing["use_graph"],
        "use_vector": routing["use_vector"],
        "focus_area": enriched["focus_area"],
        "entities": enriched["entities"],
        "must_answer": enriched["must_answer"],
        "non_goals": enriched["non_goals"],
        "sub_questions": enriched["sub_questions"],
        "current_step": "planning_complete" if extraction is not None else "planning_fallback",
    }