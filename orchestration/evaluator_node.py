from typing import Dict, Any, Literal, List
import json
import re

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

from orchestration.state import AgentState
from observability.logger import setup_custom_logger


logger = setup_custom_logger("GuardrailAgent")


# =========================================================
# STRUCTURED OUTPUT
# =========================================================

class GuardrailResult(BaseModel):
    score: float = Field(description="Groundedness score between 0 and 1.")
    verdict: Literal["PASS", "FAIL"] = Field(description="PASS if the report is supported by context.")
    reason: str = Field(description="Concise explanation of the verdict.")


# =========================================================
# LLM CONFIG
# =========================================================

llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    max_retries=3,
)


# =========================================================
# CONSTANTS
# =========================================================

RETRIEVAL_FAILURE_PATTERNS = [
    "no sufficient grounded evidence",
    "no grounded evidence",
    "insufficient grounded evidence",
    "no relevant evidence found",
    "no validated grounded facts",
]

HARD_GROUNDING_PATTERNS = [
    r"evidence id",
    r"not present in the provided contexts",
    r"not present in the provided contexts or validated_facts",
    r"not supported by the context",
    r"not supported by the context or validated facts",
    r"citation check failure",
]

SOFT_GROUNDING_PATTERNS = [
    r"partial grounding",
    r"incomplete grounding",
    r"fails to mention",
    r"does not address",
    r"does not align with the query",
    r"does not align with the context",
]


# =========================================================
# HELPERS
# =========================================================

def is_retrieval_failure(report: str) -> bool:
    normalized = (report or "").lower().strip()
    return any(pattern in normalized for pattern in RETRIEVAL_FAILURE_PATTERNS)


def normalize_reason(reason: str) -> str:
    return re.sub(r"\s+", " ", (reason or "").strip().lower())


def classify_guardrail_failure(reason: str) -> str:
    normalized = normalize_reason(reason)

    if any(re.search(pattern, normalized) for pattern in HARD_GROUNDING_PATTERNS):
        return "hard_grounding_failure"

    if any(re.search(pattern, normalized) for pattern in SOFT_GROUNDING_PATTERNS):
        return "soft_grounding_failure"

    return "other_failure"


def extract_context_parts(sources: List[Any], limit: int = 12) -> List[str]:
    context_parts: List[str] = []

    for item in sources[:limit]:
        if isinstance(item, dict):
            evidence_id = item.get("evidence_id", "")
            metadata = item.get("metadata", {}) or {}

            country = (
                item.get("country")
                or metadata.get("country")
            )

            donor = (
                item.get("donor")
                or metadata.get("donor")
            )

            sector = (
                item.get("sector")
                or metadata.get("sector")
            )

            eval_year = (
                item.get("evaluation_year")
                or item.get("eval_year")
                or metadata.get("eval_year")
                or metadata.get("evalyear")
                or metadata.get("evaluation_year")
                or metadata.get("year")
            )

            content = item.get("content", "") or item.get("text", "") or ""

            if content:
                snippet = content[:1500]

                context_parts.append(
                    f"[CONTEXT: EvidenceID={evidence_id} | "
                    f"Country={country} | "
                    f"Donor={donor} | "
                    f"Sector={sector} | "
                    f"EvalYear={eval_year}]\n"
                    f"{snippet}"
                )
        else:
            text = str(item or "")
            if text:
                context_parts.append(text[:1500])

    return context_parts



def build_validated_fact_context(facts: List[Any], limit: int = 12) -> List[str]:
    fact_parts: List[str] = []

    for fact in (facts or [])[:limit]:
        if not isinstance(fact, dict):
            continue

        metadata = fact.get("metadata", {}) or {}

        evidence_id = (
            fact.get("grounded_evidence_id")
            or ", ".join(fact.get("evidence_ids", []) or [])
        )

        year = (
            fact.get("grounded_year")
            or metadata.get("eval_year")
            or metadata.get("evalyear")
            or metadata.get("evaluation_year")
            or metadata.get("year")
        )

        fact_parts.append(
            f"[VALIDATED_FACT: EvidenceID={evidence_id} | "
            f"Country={metadata.get('country')} | "
            f"Donor={metadata.get('donor')} | "
            f"Sector={metadata.get('sector')} | "
            f"EvalYear={year}]\n"
            f"Fact: {fact.get('fact')}\n"
            f"Evidence: {fact.get('evidence')}"
        )

    return fact_parts



def get_valid_evidence_ids(evidence_items: List[Any]) -> set:
    return {
        item.get("evidence_id")
        for item in evidence_items
        if isinstance(item, dict) and item.get("evidence_id")
    }


def get_report_evidence_ids(final_report: str) -> set:
    return set(re.findall(r"\bE\d+\b", final_report or ""))


def update_guardrail_history(
    state: AgentState,
    status: str,
    reason: str,
    score: float,
) -> Dict[str, Any]:
    previous_history = list(state.get("guardrail_reason_history", []) or [])
    previous_count = int(state.get("guardrail_retry_count", 0) or 0)

    if status == "failed":
        previous_history.append(reason)
        previous_count += 1

    return {
        "guardrail_reason_history": previous_history,
        "guardrail_retry_count": previous_count,
        "metadata": {
            **state.get("metadata", {}),
            "guardrail_score": score,
            "guardrail_retry_count": previous_count,
        },
    }


def should_stop_after_failure(
    reason: str,
    retry_count: int,
    reason_history: List[str],
) -> bool:
    failure_class = classify_guardrail_failure(reason)
    normalized_reason = normalize_reason(reason)
    normalized_history = [normalize_reason(r) for r in reason_history]

    if failure_class == "hard_grounding_failure" and retry_count >= 1:
        return True

    repeated_same_reason = normalized_history.count(normalized_reason) >= 2
    if repeated_same_reason:
        return True

    if failure_class == "soft_grounding_failure" and retry_count >= 2:
        return True

    return False


def build_terminal_fallback_report(state: AgentState, reason: str) -> str:
    query = state.get("query", "") or ""
    validated_facts = state.get("validated_facts", []) or []

    if not validated_facts:
        return (
            "No sufficient grounded evidence was found to answer the query "
            "without introducing unsupported claims."
        )

    lines = [
        f"Query: {query}",
        "",
        "Grounded Findings:",
    ]

    for fact in validated_facts[:3]:
        fact_text = (fact.get("fact") or "").strip()
        evidence = (fact.get("evidence") or "").strip()
        evidence_ids = ", ".join(fact.get("evidence_ids", []) or [])

        if fact_text and evidence:
            lines.append(
                f"- {fact_text} (Evidence ID: {evidence_ids}) | Quote: \"{evidence}\""
            )

    if len(lines) == 3:
        return (
            "No sufficient grounded evidence was found to answer the query "
            "without introducing unsupported claims."
        )

    return "\n".join(lines)


# =========================================================
# MAIN GUARDRAIL NODE
# =========================================================

async def online_guardrail_node(state: AgentState) -> Dict[str, Any]:
    request_id = state.get("metadata", {}).get("request_id", "no_id")

    final_report = state.get("final_report", "") or ""
    validated_facts = state.get("validated_facts", []) or []
    evidence_items = state.get("evidence_items", []) or []
    retrieved_docs = state.get("retrieved_docs", []) or []
    sources = evidence_items if evidence_items else retrieved_docs

    if not final_report or not sources:
        logger.warning(
            "⚠️ Guardrail skipped: Missing report or context.",
            extra={"request_id": request_id},
        )
        return {
            "guardrail_status": "skipped",
            "guardrail_score": None,
            "guardrail_reason": "Missing report or context.",
        }

    if is_retrieval_failure(final_report):
        logger.warning(
            "⚠️ Retrieval failure detected - Skipping hallucination check.",
            extra={"request_id": request_id},
        )
        return {
            "guardrail_status": "retrieval_failure",
            "guardrail_score": 1.0,
            "guardrail_reason": "System correctly reported lack of evidence.",
            "guardrail_retry_count": state.get("guardrail_retry_count", 0),
            "guardrail_reason_history": state.get("guardrail_reason_history", []),
            "metadata": {
                **state.get("metadata", {}),
                "guardrail_score": 1.0,
            },
        }

    logger.info(
        "🛡️ Guardrail: Starting validation with ENRICHED context...",
        extra={"request_id": request_id},
    )

    context_parts = extract_context_parts(sources)

    validated_fact_parts = build_validated_fact_context(
        state.get("report_facts")
        or validated_facts
        or []
    )

    context_parts = validated_fact_parts + context_parts

    valid_evidence_ids = get_valid_evidence_ids(evidence_items)

    if not valid_evidence_ids:
        valid_evidence_ids = get_valid_evidence_ids(retrieved_docs)

    report_evidence_ids = get_report_evidence_ids(final_report)

    logger.info(
        "Guardrail context debug | "
        f"report_facts={len(state.get('report_facts', []))} | "
        f"validated_facts={len(validated_facts)} | "
        f"retrieved_docs={len(retrieved_docs)} | "
        f"has_cambodia={'Cambodia' in ' '.join(context_parts)} | "
        f"has_2007={'2007' in ' '.join(context_parts)} | "
        f"has_morocco={'Morocco' in ' '.join(context_parts)} | "
        f"has_uruguay={'Uruguay' in ' '.join(context_parts)}",
        extra={"request_id": request_id},
    )


    # -----------------------------------------------------
    # DETERMINISTIC PRE-CHECK
    # -----------------------------------------------------

    if report_evidence_ids and not report_evidence_ids.issubset(valid_evidence_ids):
        invalid_ids = sorted(report_evidence_ids - valid_evidence_ids)
        reason = f"Invalid Evidence IDs in report: {invalid_ids}"

        history_update = update_guardrail_history(
            state=state,
            status="failed",
            reason=reason,
            score=0.0,
        )

        retry_count = history_update["guardrail_retry_count"]
        reason_history = history_update["guardrail_reason_history"]

        logger.critical(
            f"🚨 FAIL (Score: 0.0): {reason}",
            extra={"request_id": request_id},
        )

        if should_stop_after_failure(reason, retry_count, reason_history):
            terminal_report = build_terminal_fallback_report(state, reason)
            return {
                "guardrail_status": "failed_terminal",
                "guardrail_score": 0.0,
                "guardrail_reason": reason,
                "final_report": terminal_report,
                "stop_due_to_repeated_grounding_failure": True,
                "current_step": "completed_with_grounding_fallback",
                **history_update,
            }

        return {
            "guardrail_status": "failed",
            "guardrail_score": 0.0,
            "guardrail_reason": reason,
            "retry_mode": "grounding_repair",
            "force_deterministic_reporter": True,
            "disable_llm_formatter": True,
            "strict_evidence_ids_only": True,
            **history_update,
        }

    # -----------------------------------------------------
    # LLM VALIDATION
    # -----------------------------------------------------

    system_prompt = """
You are a STERN Groundedness Validator for a RAG system.
Your goal is to ensure the Report ONLY contains information present in the Context.

EVALUATION RULES:
1. ENTITY CHECK: If the report mentions a Country, Year, Donor, rating, or project title not supported by the Context or validated_facts, Verdict = FAIL.
2. CITATION CHECK: A report passes citation check if every factual line references at least one Evidence ID that exists in validated_facts and that Evidence ID is present in the provided contexts.
3. NO EXTERNAL KNOWLEDGE: Ignore your own knowledge entirely.
4. SYNONYMS: Be flexible with minor synonyms such as WB for World Bank.
5. REPORT-FACT ALIGNMENT: If the report introduces a country, donor, year, project title, or rating absent from both validated_facts and contexts, Verdict = FAIL.
6. DO NOT PENALIZE FORMAT: Minor formatting differences are acceptable. Focus on unsupported entities, unsupported numbers, invalid evidence references, and missing alignment with the query.
7. PARTIAL GROUNDING: If the report is partly supported but misses a required part of the query, Verdict = FAIL with an explanatory reason.
8. QUERY_SECTOR: {extract_sector(query)}  # 'rural', 'agriculture', etc. Ignore facts from chunks sans matching sector dans [CONTEXT: Sector=...]

SCORING:
- 1.0: Perfect grounding.
- 0.7: Minor paraphrasing, all entities and references supported.
- 0.4: Partial grounding or incomplete coverage.
- 0.0: Hallucination, invalid evidence references, or contradiction.

VERDICT: PASS only if score >= 0.7.
"""

    user_input = json.dumps(
        {
            "contexts": context_parts,
            "report": final_report,
            "validated_facts": validated_facts,
            "query": state.get("query", ""),
        },
        ensure_ascii=False,
    )

    try:
        structured_llm = llm.with_structured_output(GuardrailResult)
        validation = await structured_llm.ainvoke(
            [
                ("system", system_prompt),
                ("user", f"Validate this input:\n\n{user_input}"),
            ]
        )

        if validation.verdict == "FAIL":
            history_update = update_guardrail_history(
                state=state,
                status="failed",
                reason=validation.reason,
                score=validation.score,
            )

            retry_count = history_update["guardrail_retry_count"]
            reason_history = history_update["guardrail_reason_history"]

            logger.critical(
                f"🚨 FAIL (Score: {validation.score}): {validation.reason}",
                extra={"request_id": request_id},
            )

            if should_stop_after_failure(validation.reason, retry_count, reason_history):
                terminal_report = build_terminal_fallback_report(state, validation.reason)
                return {
                    "guardrail_status": "failed_terminal",
                    "guardrail_score": validation.score,
                    "guardrail_reason": validation.reason,
                    "final_report": terminal_report,
                    "stop_due_to_repeated_grounding_failure": True,
                    "current_step": "completed_with_grounding_fallback",
                    **history_update,
                }

            return {
                "guardrail_status": "failed",
                "guardrail_score": validation.score,
                "guardrail_reason": validation.reason,
                "retry_mode": "grounding_repair",
                "force_deterministic_reporter": True,
                "disable_llm_formatter": True,
                "strict_evidence_ids_only": True,
                **history_update,
            }

        logger.info(
            f"✅ PASS (Score: {validation.score})",
            extra={"request_id": request_id},
        )

        return {
            "guardrail_status": "passed",
            "guardrail_score": validation.score,
            "guardrail_reason": validation.reason,
            "guardrail_retry_count": state.get("guardrail_retry_count", 0),
            "guardrail_reason_history": state.get("guardrail_reason_history", []),
            "metadata": {
                **state.get("metadata", {}),
                "guardrail_score": validation.score,
            },
        }

    except Exception as e:
        logger.error(
            f"❌ Guardrail error: {e}",
            extra={"request_id": request_id},
        )
        return {
            "guardrail_status": "error",
            "guardrail_reason": str(e),
        }