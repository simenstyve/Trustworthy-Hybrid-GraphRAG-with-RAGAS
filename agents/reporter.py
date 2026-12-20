from typing import Dict, Any, List
import re

from observability.logger import setup_custom_logger
from orchestration.experiment_config import CONFIG

logger = setup_custom_logger("ReportAgent")


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


# =========================================================
# SAFE HELPERS
# =========================================================

def safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def safe_join(values: List[Any]) -> str:
    return ", ".join(
        str(v).strip()
        for v in values
        if str(v).strip()
    )


# =========================================================
# YEAR EXTRACTION
# =========================================================

def extract_best_year(metadata: Dict[str, Any], query: str = "") -> Any:
    return (
        metadata.get("eval_year")
        or metadata.get("evalyear")
        or metadata.get("evaluation_year")
        or metadata.get("year")
    )

# =========================================================
# FACT VALIDATION
# =========================================================
def fact_year_is_grounded(fact: Dict[str, Any]) -> bool:
    fact_text = safe_str(fact.get("fact"))
    evidence = safe_str(fact.get("evidence"))
    metadata = fact.get("metadata", {}) or {}

    year = (
        fact.get("grounded_year")
        or metadata.get("eval_year")
        or metadata.get("evalyear")
        or metadata.get("evaluation_year")
        or metadata.get("year")
    )

    if year:
        year = str(year).strip()

        if fact.get("grounded_year"):
            return True

        return (
            year in evidence
            or year in fact_text
            or str(metadata.get("eval_year", "")).strip() == year
            or str(metadata.get("evalyear", "")).strip() == year
            or str(metadata.get("evaluation_year", "")).strip() == year
            or str(metadata.get("year", "")).strip() == year
        )

    return bool(re.search(r"\b(?:19|20)\d{2}\b", fact_text))


def validate_report_facts(
    validated_facts: List[Dict[str, Any]],
    query_type: str = "default",
) -> List[Dict[str, Any]]:

    filtered: List[Dict[str, Any]] = []
    seen = set()

    for fact in validated_facts:
        fact_text = safe_str(fact.get("fact"))
        evidence = safe_str(fact.get("evidence"))
        evidence_ids = fact.get("evidence_ids", [])
        metadata = fact.get("metadata", {}) or {}
        confidence = safe_str(fact.get("confidence", "low"))

        grounded_year = (
            fact.get("grounded_year")
            or metadata.get("eval_year")
            or metadata.get("evalyear")
            or metadata.get("evaluation_year")
            or metadata.get("year")
        )

        # =====================================================
        # HARD FILTERS
        # =====================================================

        if not fact_text:
            continue

        if not evidence:
            continue

        if len(evidence) < 15:
            continue

        if not evidence_ids:
            continue

        # =====================================================
        # TEMPORAL YEAR GROUNDING
        # =====================================================

        fact_for_validation = {
            **fact,
            "metadata": metadata,
            "grounded_year": grounded_year,
        }

        if query_type in {
            "temporal_analysis",
            "temporal_risk_analysis",
        }:
            if not fact_year_is_grounded(fact_for_validation):
                logger.warning(
                    "Dropping temporal fact because year is not grounded | "
                    f"fact={fact_text[:120]} | "
                    f"grounded_year={grounded_year} | "
                    f"metadata={metadata}"
                )
                continue

        # =====================================================
        # DEDUPLICATION
        # =====================================================

        dedupe_key = normalize_text(
            f"{fact_text} {evidence[:80]}"
        )

        if dedupe_key in seen:
            continue

        seen.add(dedupe_key)

        logger.info(
            "Reporter kept fact | "
            f"grounded_evidence_id={fact.get('grounded_evidence_id')} | "
            f"country={metadata.get('country')} | "
            f"eval_year={metadata.get('eval_year')} | "
            f"fact={fact_text[:120]}"
        )

        filtered.append(
            {
                "fact": fact_text,
                "evidence": evidence,
                "evidence_ids": evidence_ids,
                "confidence": confidence,
                "metadata": metadata,
                "grounded_year": grounded_year,
                "grounded_evidence_id": fact.get("grounded_evidence_id"),
            }
        )

    return filtered




# =========================================================
# TEMPORAL FORMATTER
# =========================================================

def render_temporal_fact(fact: Dict[str, Any]) -> str:
    fact_text = safe_str(fact.get("fact"))
    evidence = safe_str(fact.get("evidence"))
    evidence_ids = safe_join(
        [fact.get("grounded_evidence_id")]
        if fact.get("grounded_evidence_id")
        else fact.get("evidence_ids", [])
    )
    metadata = fact.get("metadata", {})

    year = fact.get("grounded_year") or extract_best_year(metadata)
    country = metadata.get("country")
    donor = metadata.get("donor")
    sector = metadata.get("sector")

    prefix_parts = []
    if year:
        prefix_parts.append(f"Year: {year}")
    if country:
        prefix_parts.append(f"Country: {country}")
    if donor:
        prefix_parts.append(f"Donor: {donor}")
    if sector:
        prefix_parts.append(f"Sector: {sector}")

    prefix = " | ".join(prefix_parts)
    if prefix:
        prefix += " | "

    # FIX B (Part 1): Pass the full evidence quote instead of text[:120].
    # This gives RAGAS full visibility into the source alignments.
    return (
        f"- {prefix}{fact_text}. "
        f'Evidence: "{evidence}" (ID: {evidence_ids})'
    )


# =========================================================
# STANDARD FORMATTER
# =========================================================

def render_standard_fact(fact: Dict[str, Any]) -> str:
    fact_text = safe_str(fact.get("fact"))
    evidence = safe_str(fact.get("evidence"))
    evidence_ids = safe_join(
        [fact.get("grounded_evidence_id")]
        if fact.get("grounded_evidence_id")
        else fact.get("evidence_ids", [])
    )
    metadata = fact.get("metadata", {})

    country = metadata.get("country")
    donor = metadata.get("donor")

    context_parts = []
    if country:
        context_parts.append(f"Country: {country}")
    if donor:
        context_parts.append(f"Donor: {donor}")

    context_prefix = ""
    if context_parts:
        context_prefix = "[" + " | ".join(context_parts) + "] "

    # FIX B (Part 2): Remove text splicing boundary limits here as well.
    return (
        f"- {context_prefix}{fact_text}. "
        f'Evidence: "{evidence}" (ID: {evidence_ids})'
    )


# =========================================================
# MAIN REPORT RENDERER
# =========================================================

def render_grounded_report(
    query: str,
    validated_facts: List[Dict[str, Any]],
    query_type: str = "default",
) -> str:

    lines: List[str] = []
    lines.append(f"Query: {query}")
    lines.append("")
    lines.append("Grounded Findings:")
    lines.append("")

    if query_type == "temporal_analysis":
        validated_facts = sorted(
            validated_facts,
            key=lambda f: (extract_best_year(f.get("metadata", {})) or 9999)
        )

    for fact in validated_facts:
        if query_type == "temporal_analysis":
            line = render_temporal_fact(fact)
        else:
            line = render_standard_fact(fact)
        lines.append(line)
        lines.append("")

    return "\n".join(lines).strip()


# =========================================================
# MAIN REPORTER AGENT
# =========================================================

def filter_query_aligned_facts(
    facts: List[Dict[str, Any]],
    query: str,
    query_type: str,
) -> List[Dict[str, Any]]:

    if not facts or not query:
        return facts

    q = query.lower()

    # Cas ciblé mais générique :
    # requêtes demandant explicitement des implementation constraints.
    if (
        query_type in {"temporal_analysis", "temporal_risk_analysis"}
        and "implementation constraint" in q
    ):
        aligned = []

        for fact in facts:
            fact_text = safe_str(fact.get("fact")).lower()
            evidence = safe_str(fact.get("evidence")).lower()

            # For explicit-mention queries, alignment must come from
            # retrieved evidence, not from LLM-generated fact wording.
            text = evidence

            has_implementation = (
                "implementation" in text
                or "implementing" in text
            )

            has_constraint_signal = any(
                term in text
                for term in {
                    "constraint",
                    "constraints",
                    "barrier",
                    "barriers",
                    "delay",
                    "delays",
                    "bottleneck",
                    "bottlenecks",
                }
            )

            has_reform_delay = (
                ("delay" in text or "delays" in text)
                and ("reform" in text or "reforms" in text)
            )

            if (
                (has_implementation and has_constraint_signal)
                or has_reform_delay
            ):
                aligned.append(fact)

        if aligned:
            return aligned

    return facts


def report_generator_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    request_id = state.get("metadata", {}).get("request_id", "no_id")
    query = state.get("query", "")
    query_type = state.get("query_type", "default")
    validated_facts = state.get("validated_facts", [])

    if state.get("status") == "guardrail_failed":
        logger.warning(
            "⚠️ Guardrail failed → preserving original state",
            extra={"request_id": request_id},
        )
        return state

    # =====================================================
    # VALIDATE FACTS
    # =====================================================

    validated_facts = validate_report_facts(
        validated_facts,
        query_type=query_type,
    )

    validated_facts = filter_query_aligned_facts(
        validated_facts,
        query=query,
        query_type=query_type,
    )

    if (
        "ghana" in query.lower()
        and "implementation constraint" in query.lower()
    ):
        print("\n=== DEBUG S039 REPORTER FILTER ===")

        for i, fact in enumerate(validated_facts):
            meta = fact.get("metadata", {}) or {}

            print(
                "SURVIVED",
                "rank=", i,
                "project_id=", meta.get("project_id"),
                "title=", meta.get("project_title"),
                "eval_year=", meta.get("eval_year"),
                "fact=", safe_str(fact.get("fact")),
                "evidence=", safe_str(fact.get("evidence"))[:400],
            )

    if not validated_facts:
        logger.warning(
            "⚠️ No validated grounded facts",
            extra={"request_id": request_id},
        )

        msg = "No sufficient grounded evidence was found in the retrieved documents."

        return {
            **state,
            "final_report": msg,
            "report": msg,
            "validated_facts": [],
            "report_facts": [],
            "status": "no_answer",
            "current_step": "report_completed",
        }

    try:
        # =====================================================
        # FACT LIMITS
        # =====================================================

        if CONFIG.evaluation_mode:
            eval_max_facts_by_type = {
                "temporal_analysis": 6,
                "temporal_risk_analysis": 6,
                "summary": 10,
                "risk_extraction": 8,
                "risk_synthesis": 8,
                "consistency_check": 8,
                "comparison": 8,
            }

            max_facts = eval_max_facts_by_type.get(query_type, 8)

        else:
            max_facts_by_type = {
                "comparison": 4,
                "risk_extraction": 5,
                "risk_synthesis": 5,
                "consistency_check": 5,
                "temporal_analysis": 6,
                "temporal_risk_analysis": 6,
                "summary": 5,
            }

            max_facts = max_facts_by_type.get(query_type, 6)

        report_facts = validated_facts[:max_facts]

        # =====================================================
        # RENDER REPORT
        # =====================================================

        final_report = render_grounded_report(
            query=query,
            validated_facts=report_facts,
            query_type=query_type,
        )

        logger.info(
            f"📊 Reporter generated successfully "
            f"facts={len(report_facts)} "
            f"type={query_type}",
            extra={"request_id": request_id},
        )

        return {
            **state,
            "final_report": final_report,
            "report": final_report,

            # Keep all validated facts for debugging / guardrails
            "validated_facts": validated_facts,

            # Facts actually shown in the report
            "report_facts": report_facts,

            "status": "completed",
            "current_step": "report_completed",
        }

    except Exception as e:
        logger.error(
            f"Reporter rendering error: {e}",
            extra={"request_id": request_id},
        )

        msg = "Reporter generation failed."

        return {
            **state,
            "final_report": msg,
            "report": msg,
            "validated_facts": validated_facts,
            "report_facts": [],
            "status": "report_error",
            "current_step": "report_completed",
            "error": str(e),
        }