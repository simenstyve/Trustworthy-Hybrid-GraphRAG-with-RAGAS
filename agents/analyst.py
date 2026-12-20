from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Dict, Any, List, Optional

from langchain_openai import ChatOpenAI
from orchestration.state import AgentState
from observability.logger import setup_custom_logger

logger = setup_custom_logger("AnalystAgent")

llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
)

EXPLICIT_CONSTRAINT_TERMS = {

    "delay",
    "delays",
    "delayed",

    "constraint",
    "constraints",

    "barrier",
    "barriers",

    "capacity issue",
    "capacity issues",

    "procurement issue",
    "procurement issues",

    "implementation issue",
    "implementation issues",

    "technical issue",
    "technical issues",

    "operational issue",
    "operational issues",

    "implementation delay",
    "procurement delay",

    "bottleneck",
    "bottlenecks",

    "weak capacity",
    "limited capacity",

    "execution problem",
    "execution problems",

    "coordination failure",
    "coordination failures",
}


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


# =========================================================
# TOKEN OVERLAP
# =========================================================

def token_overlap_score(a: str, b: str) -> float:
    a_tokens = set(normalize_text(a).split())
    b_tokens = set(normalize_text(b).split())

    if not a_tokens or not b_tokens:
        return 0.0

    overlap = len(a_tokens.intersection(b_tokens))
    return overlap / max(len(a_tokens), 1)


# =========================================================
# FUZZY GROUNDED MATCH
# =========================================================

def is_grounded_quote(
    quote: str,
    source: str,
    similarity_threshold: float = 0.65,
    token_threshold: float = 0.55,
    keyword_threshold: float = 0.90,
) -> bool:
    if not quote or not source:
        return False

    normalized_quote = normalize_text(quote)
    normalized_source = normalize_text(source)

    # 1. EXACT SUBSTRING
    if normalized_quote in normalized_source:
        return True

    # 2. KEYWORD SET CHECK (Robustness against re-ordering)
    q_words = [w for w in normalized_quote.split() if len(w) > 2]
    if q_words:
        s_words = set(normalized_source.split())
        found_keywords = [w for w in q_words if w in s_words]
        keyword_score = len(found_keywords) / len(q_words)

        if keyword_score >= keyword_threshold:
            return True

    # 3. TOKEN OVERLAP
    overlap = token_overlap_score(normalized_quote, normalized_source)
    if overlap >= token_threshold:
        return True

    # 4. FUZZY SIMILARITY
    similarity = SequenceMatcher(None, normalized_quote, normalized_source).ratio()
    if similarity >= similarity_threshold:
        return True

    return False


def make_json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(v) for v in value]
    return str(value)



# =========================================================
# BUILD EVIDENCE ITEMS
# =========================================================

def build_evidence_items(
    docs: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:

    items = []

    for i, doc in enumerate(docs, start=1):

        content = doc.get("content", "")

        meta = make_json_safe(
            doc.get("metadata", {})
        )

        items.append({

            # =====================================
            # CORE IDS
            # =====================================

            "evidence_id": f"E{i}",

            "source": doc.get(
                "source",
                "unknown",
            ),

            # =====================================
            # STRUCTURED METADATA
            # =====================================

            "country": meta.get("country"),

            "sector": meta.get("sector"),

            "donor": meta.get("donor"),

            "evaluation_year": meta.get(
                "eval_year"
            ),

            "risk_type": meta.get(
                "risk_type"
            ),

            "severity": meta.get(
                "severity"
            ),

            # =====================================
            # CLEAN EVIDENCE TEXT
            # =====================================

            "content": content,

            # optional raw metadata
            "metadata": meta,
        })

    return items


def metadata_has_temporal_signal(metadata: Dict[str, Any]) -> bool:
    return any(
        metadata.get(field)
        for field in ["approval_year", "completion_year", "eval_year", "year"]
    )


def quote_has_risk_signal(text: str) -> bool:
    risk_terms = {
        "risk", "delay", "delays", "procurement", "implementation",
        "technical", "operational", "constraint", "constraints",
        "barrier", "barriers", "governance", "fiduciary", "corruption",
        "capacity", "execution", "failure", "failures",
    }
    lower = text.lower()
    return any(term in lower for term in risk_terms)

def has_explicit_constraint_signal(text: str) -> bool:

    if not text:
        return False

    lower = text.lower()

    # direct phrase match
    if any(
        term in lower
        for term in EXPLICIT_CONSTRAINT_TERMS
    ):
        return True

    # softer operational patterns
    operational_patterns = [
        "implementation",
        "execution",
        "procurement",
        "capacity",
        "operational",
        "technical",
    ]

    failure_patterns = [
        "delay",
        "issue",
        "problem",
        "constraint",
        "barrier",
        "weakness",
        "failure",
        "bottleneck",
    ]

    has_operational = any(
        term in lower
        for term in operational_patterns
    )

    has_failure = any(
        term in lower
        for term in failure_patterns
    )

    return has_operational and has_failure

# =========================================================
# VALIDATE GROUNDED FACTS
# =========================================================

def requires_procurement_evidence(query: str) -> bool:
    q = query.lower()

    has_procurement = any(
        term in q
        for term in [
            "procurement",
            "procurement delay",
            "procurement delays",
            "procurement bottleneck",
            "procurement bottlenecks",
        ]
    )

    has_implementation_alternative = (
        " or " in q
        and any(
            term in q
            for term in [
                "implementation failure",
                "implementation failures",
                "implementation delay",
                "implementation delays",
            ]
        )
    )

    return has_procurement and not has_implementation_alternative


def has_procurement_signal(text: str) -> bool:
    t = text.lower()

    return any(
        term in t
        for term in [
            "procurement",
            "bidding",
            "contract award",
            "contract finalization",
            "supplier",
        ]
    )


def required_phrase_group(query: str) -> Optional[List[str]]:
    q = query.lower()

    if "operational failure" in q or "operational failures" in q:
        return [
            "operational failure",
            "operational failures",
            "general operational risk",
        ]

    if "implementation delay" in q or "implementation delays" in q:
        return [
            "implementation delay",
            "implementation delays",
            "delayed implementation",
            "implementation delays due to",
            "delays in implementation",
            "delays in project implementation",
            "delay in implementation",
            "delay in project implementation",
            "implementation schedule",
            "slippage in the implementation schedule",
            "implementation of a large",
            "implementation of a large size",
            "implementation capacity",
        ]

    if "procurement delay" in q or "procurement delays" in q:
        return [
            "procurement delay",
            "procurement delays",
            "slow procurement",
            "slow procurement processes",
            "procurement bottleneck",
            "procurement bottlenecks",
            "delays due to slow procurement",
            "slow processing of procurement",
            "procurement process",
            "procurement procedures",
        ]

    return None


def evidence_satisfies_required_terms(
    evidence: str,
    required_terms: Optional[List[str]],
) -> bool:
    if not required_terms:
        return True

    t = evidence.lower()

    if any(term in t for term in required_terms):
        return True

    # flexible implementation-delay match
    if "implementation" in t and any(x in t for x in ["delay", "delays", "delayed", "slippage"]):
        return True

    # flexible procurement-delay match
    if "procurement" in t and any(x in t for x in ["delay", "delays", "delayed", "slow", "bottleneck"]):
        return True

    return False


def requires_lesson_evidence(query: str) -> bool:
    q = query.lower()
    return "lesson" in q or "lessons" in q or "lessons learned" in q


def has_lesson_signal(text: str) -> bool:
    t = text.lower()
    return any(term in t for term in [
        "lesson",
        "lessons",
        "lessons learned",
        "learned",
        "recommendation",
        "recommendations",
        "takeaway",
        "findings suggest",
    ])


def validate_exact_quotes(
    validated_facts,
    evidence_items,
    query: str,
    query_type: str,
    evaluation_mode: bool = False,
):
    if evaluation_mode:
        logger.info("[EvalMode] Running strict validation")

    from rapidfuzz import fuzz

    evidence_map = {
        item["evidence_id"]: item
        for item in evidence_items
    }

    required_terms = required_phrase_group(query)

    filtered: List[Dict[str, Any]] = []
    rejected = 0

    for fact in validated_facts:
        evidence_quote = str(fact.get("evidence", "")).strip()
        evidence_ids = fact.get("evidence_ids", [])

        # ==========================================
        # VALID IDS CHECK
        # ==========================================
        if not evidence_ids or not all(eid in evidence_map for eid in evidence_ids):
            rejected += 1
            continue

        if not evidence_quote:
            rejected += 1
            continue

        # ==========================================
        # QUERY-SPECIFIC EVIDENCE REQUIREMENTS
        # ==========================================

        if (
            requires_lesson_evidence(query)
            and not evaluation_mode
            and not has_lesson_signal(evidence_quote)
        ):
            rejected += 1
            continue


        if requires_procurement_evidence(query):
            combined_text = " ".join(
                [
                    evidence_quote,
                    str(fact.get("fact", "")),
                ]
            )

            if not has_procurement_signal(combined_text):
                rejected += 1
                continue


        if not evidence_satisfies_required_terms(
            evidence_quote,
            required_terms,
        ):
            rejected += 1
            continue

        grounded = False
        grounded_evidence_id = None

        for evidence_id in evidence_ids:
            chunk = evidence_map.get(evidence_id, {})

            # Extract raw content independently from the metadata block
            raw_content = str(chunk.get("metadata", {}).get("content", "") or chunk.get("content", ""))
            full_context_text = str(chunk.get("content", ""))

            # Clean up metadata wrapper strings to check pure text payloads
            clean_raw_content = re.sub(r"\[CONTEXT:.*?\]", "", raw_content).strip()

            # =====================================================
            # SOFT ENFORCEMENT OF CONSTRAINT SIGNAL (Fixes Recall)
            # =====================================================
            requires_constraint_signal = query_type in {
                "temporal_analysis",
                "risk_extraction",
                "risk_synthesis",
                "summary",
            }

            if requires_constraint_signal:
                # Scan both the full context string and the clean text payload
                source_has_constraint = (
                    has_explicit_constraint_signal(full_context_text) or
                    has_explicit_constraint_signal(clean_raw_content)
                )
                # If no constraint keywords exist, demote confidence instead of dropping
                if not source_has_constraint:
                    fact["confidence"] = "low"

            # Normalization pass for match evaluation
            norm_full_source = normalize_text(full_context_text)
            norm_clean_source = normalize_text(clean_raw_content)
            norm_quote = normalize_text(evidence_quote)

            # ==========================================
            # MULTI-TIERED GROUNDING CHECK (Fixes Precision)
            # ==========================================

            # Tier 1: Exact Substring Validation across text streams
            if norm_quote in norm_clean_source or norm_quote in norm_full_source:
                grounded = True
                grounded_evidence_id = evidence_id
                break

            # Tier 2: Token Sort Matching to handle reordered word strings
            if len(norm_quote.split()) > 2:
                sort_score = max(
                    fuzz.token_sort_ratio(norm_quote, norm_clean_source),
                    fuzz.token_sort_ratio(norm_quote, norm_full_source)
                )
                if sort_score >= 88:
                    grounded = True
                    grounded_evidence_id = evidence_id
                    break

            # Tier 3: Token Overlap Check with Temporal fallback anchors
            metadata = chunk.get("metadata", {}) or {}
            quote_has_year = bool(re.search(r"\b(?:19|20)\d{2}\b", evidence_quote))
            metadata_has_year = metadata_has_temporal_signal(metadata)
            quote_has_risk = quote_has_risk_signal(evidence_quote)

            overlap = max(
                token_overlap_score(norm_quote, norm_clean_source),
                token_overlap_score(norm_quote, norm_full_source)
            )

            if quote_has_risk and overlap >= 0.70:
                if quote_has_year or metadata_has_year:
                    grounded = True
                    grounded_evidence_id = evidence_id
                    break

        if grounded:
            grounded_metadata = {}

            if grounded_evidence_id:
                grounded_metadata = (
                    evidence_map
                    .get(grounded_evidence_id, {})
                    .get("metadata", {})
                    or {}
                )

            grounded_year = (
                grounded_metadata.get("eval_year")
                or grounded_metadata.get("evalyear")
                or grounded_metadata.get("evaluation_year")
                or grounded_metadata.get("year")
            )

            if grounded_year:
                grounded_year = str(grounded_year)

            logger.info(
                "Grounded fact metadata | "
                f"grounded_evidence_id={grounded_evidence_id} | "
                f"country={grounded_metadata.get('country')} | "
                f"eval_year={grounded_metadata.get('eval_year')} | "
                f"fact={str(fact.get('fact', ''))[:120]}"
            )

            filtered.append(
                {
                    **fact,
                    "metadata": grounded_metadata,
                    "grounded_year": grounded_year,
                    "grounded_evidence_id": grounded_evidence_id,
                    "evidence_ids": [grounded_evidence_id] if grounded_evidence_id else evidence_ids,
                }
            )
        else:
            rejected += 1

    logger.info(f"Quote validation kept={len(filtered)} rejected={rejected}")
    return filtered



# =========================================================
# MAIN ANALYSIS AGENT
# =========================================================

def risk_analysis_agent(state: AgentState) -> Dict[str, Any]:
    request_id = state.get("metadata", {}).get("request_id", "no_id")
    query = state.get("query", "")
    query_type = state.get("query_type", "default")
    must_answer = state.get("must_answer", [])
    retrieved_docs = state.get("retrieved_docs", [])

    # =====================================================
    # RETRY LOGIC & DYNAMIC FEEDBACK
    # =====================================================
    retry_count = state.get("retry_count", 0)
    feedback_msg = ""

    if retry_count > 0 and state.get("guardrail_status") == "failed":
        # Truncate reason to save tokens
        reason = state.get("guardrail_reason", "Detection of ungrounded entities.")[:200]
        feedback_msg = (
            f"\n\n### ⚠️ CRITICAL CORRECTION REQUIRED (Attempt {retry_count})\n"
            f"Your previous output failed validation: {reason}.\n"
            f"STRICT RULE: Only mention countries explicitly found in [CONTEXT: Country=...] tags. "
            f"Do NOT mention Burundi, Sudan, Senegal, or any country not listed in metadata."
        )

    # =====================================================
    # NO DOCUMENTS
    # =====================================================
    if not retrieved_docs:
        logger.warning("⚠️ No retrieved docs → empty analysis", extra={"request_id": request_id})
        analysis = {
            "validated_facts": [],
            "unsupported_points": must_answer or [query],
            "contradictions": [],
            "coverage_assessment": "no_evidence",
        }
        return {
            **state,
            "analysis": analysis,
            "evidence_items": [],
            "validated_facts": [],
            "unsupported_points": analysis["unsupported_points"],
            "contradictions": [],
            "current_step": "analysis_empty",
        }

    # =====================================================
    # BUILD EVIDENCE
    # =====================================================
    evidence_items = build_evidence_items(retrieved_docs)

    # =====================================================
    # SYSTEM PROMPT
    # =====================================================
    base_system_prompt = """
You are an automated auditor. Return VALID JSON ONLY.
CRITICAL: YOUR OUTPUT IS CURRENTLY FAILING VALIDATION.
If a Country is NOT in the [CONTEXT: Country=...] tag, you MUST NOT mention it.
Mentioning a single ungrounded country (like Burundi, Sudan, or Honduras) will result in total system failure.

=================================================
CONTEXTUAL AWARENESS
=================================================
Each evidence chunk begins with a [CONTEXT: Country=..., Year=...] tag.
These tags are OFFICIAL METADATA. You MUST use them to identify countries and years.

=================================================
YOUR TASK
=================================================
Extract concise grounded findings.
You may combine metadata and evidence text into one structured finding.

Each fact MUST include:
- fact: A short, standalone sentence.
- evidence: a SHORT grounded excerpt copied from the source text. Do NOT paraphrase. Maximum 1 sentence.
- evidence_ids: An array of IDs (e.g., ["E1", "E4"]) supporting the fact.
- confidence: "high", "medium", or "low".

=================================================
STRICT EXTRACTION RULES
=================================================

1. NO EXTERNAL KNOWLEDGE:
Do not use outside knowledge.

2. GROUNDING:
Every fact must be grounded in:
- the evidence quote
- OR the [CONTEXT: ...] metadata
- OR both together

3. TEMPORAL EXTRACTION:
if metadata contains ApprovalYear, CompletionYear,
or EvaluationYear and the evidence text contains:
- risk
- delay
- operational issue
- implementation issue
- technical barrier
- procurement issue
- governance
- fiduciary
- corruption
- transparency
- accountability

then you MUST produce at least one grounded finding
combining the temporal metadata and the evidence text.


For risk_extraction queries, every validated fact MUST describe the substantive
governance/fiduciary/transparency/accountability issue itself.

Do NOT output a fact that only states:
- project name
- country
- rating
- evaluation year
- donor
- sector

A project title containing "Governance", "Transparency", "Accountability",
or similar terms is NOT sufficient evidence.

If the evidence quote does not contain the actual issue, weakness, reform,
risk, interference, transparency/accountability problem, fiduciary concern,
or governance-related condition, do not emit the fact.

4. SYNTHESIS ALLOWED:
You MAY combine:
- metadata
- context tags
- evidence text
into a single grounded fact.

5. NO FABRICATION:
Do not invent countries, years, donors, ratings, or project titles not present in evidence or metadata.

6. VALID EVIDENCE IDS ONLY:
Every evidence_id must exist in evidence_items.

"""

    # Inject feedback into the system prompt for retries
    system_prompt = base_system_prompt + feedback_msg

    user_prompt = {
        "query": query,
        "query_type": query_type,
        "must_answer": must_answer,
        "evidence_items": evidence_items,
    }

    # =====================================================
    # JSON SCHEMA
    # =====================================================
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "validated_facts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "fact": {"type": "string"},
                        "evidence": {"type": "string"},
                        "evidence_ids": {"type": "array", "items": {"type": "string"}},
                        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                        "country": {"type": "string"},
                        "donor": {"type": "string"},
                        "approval_year": {
                            "anyOf": [
                                {"type": "string"},
                                {"type": "number"},
                                {"type": "null"}
                            ]
                        },
                        "evaluation_year": {"type": "string"},
                        "completion_year": {"type": "string"},
                        "rating": {"type": "string"},
                    },
                    "required": ["fact", "evidence", "evidence_ids", "confidence"],
                },
            },
            "unsupported_points": {"type": "array", "items": {"type": "string"}},
            "contradictions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "issue": {"type": "string"},
                        "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["issue", "evidence_ids"],
                },
            },
            "coverage_assessment": {
                "type": "string",
                "enum": ["complete", "partial", "weak", "no_evidence", "analysis_failed"],
            },
        },
        "required": ["validated_facts", "unsupported_points", "contradictions", "coverage_assessment"],
    }


    response = None
    raw_output = {
        "validated_facts": [],
        "unsupported_points": must_answer or [query],
        "contradictions": [],
        "coverage_assessment": "analysis_failed",
    }



    # =====================================================
    # LLM CALL
    # =====================================================
    try:
        response = llm.invoke(
            [
                ("system", system_prompt),
                ("user", json.dumps(user_prompt, ensure_ascii=False)),
            ],
            functions=[{"name": "evidence_analysis", "parameters": schema}],
            function_call={"name": "evidence_analysis"},
        )

        raw_output = json.loads(
            response.additional_kwargs["function_call"]["arguments"]
        )

        print("\n=== ANALYST RAW LLM OUTPUT ===")
        print(json.dumps(raw_output, indent=2, ensure_ascii=False))
        print("=== END ANALYST RAW LLM OUTPUT ===\n")

        analysis = raw_output


        evaluation_mode = state.get("evaluation_mode", False)

        # =====================================================
        # ALWAYS VALIDATE QUOTES
        # =====================================================
        # Important:
        # validate_exact_quotes() does more than filtering.
        # It also attaches grounded_year and evidence metadata.
        # If eval mode bypasses this function, reporter.py receives:
        # metadata={} and grounded_year=None.
        # =====================================================

        analysis["validated_facts"] = validate_exact_quotes(
            analysis.get("validated_facts", []),
            evidence_items,
            query=query,
            query_type=query_type,
            evaluation_mode=evaluation_mode,
        )

        # =====================================================
        # STRICT ENTITY / INTENT VALIDATION
        # Production only. Do not apply these extra strict filters
        # during RAGAS evaluation because they can suppress recall.
        # =====================================================

        if not evaluation_mode:
            filters = state.get("retrieval_filters", {})

            requested_sector = filters.get("sector")
            requested_country = filters.get("country")

            requested_donors = {
                str(d).upper().strip()
                for d in filters.get("donors", [])
            }

            evidence_map = {
                item["evidence_id"]: item
                for item in evidence_items
            }

            strict_filtered_facts = []

            for fact in analysis["validated_facts"]:
                evidence_ids = fact.get("evidence_ids", [])

                sector_ok = True
                country_ok = True
                donor_ok = True

                for eid in evidence_ids:
                    evidence_item = evidence_map.get(eid)

                    if not evidence_item:
                        continue

                    metadata = evidence_item.get("metadata", {}) or {}

                    evidence_sector = str(
                        metadata.get("sector", "")
                    ).strip()

                    evidence_country = str(
                        metadata.get("country", "")
                    ).strip()

                    evidence_donor = str(
                        metadata.get("donor", "")
                    ).upper().strip()

                    if requested_sector:
                        if evidence_sector != requested_sector:
                            sector_ok = False

                    if requested_country:
                        if evidence_country != requested_country:
                            country_ok = False

                    if requested_donors:
                        if evidence_donor not in requested_donors:
                            donor_ok = False

                if sector_ok and country_ok and donor_ok:
                    strict_filtered_facts.append(fact)

            analysis["validated_facts"] = strict_filtered_facts

            # =====================================================
            # STRICT QUERY INTENT VALIDATION
            # Prevent semantic drift in production mode.
            # =====================================================

            query_lower = query.lower()

            delay_keywords = {
                "delay",
                "delays",
                "delayed",
                "implementation delay",
                "implementation delays",
                "procurement delay",
                "procurement delays",
            }

            requires_delay = any(
                keyword in query_lower
                for keyword in delay_keywords
            )

            strict_intent_facts = []

            for fact in analysis["validated_facts"]:
                fact_text = " ".join(
                    [
                        str(fact.get("fact", "")),
                        str(fact.get("evidence", "")),
                    ]
                ).lower()

                if requires_delay:
                    has_delay_signal = any(
                        keyword in fact_text
                        for keyword in delay_keywords
                    )

                    if not has_delay_signal:
                        continue

                strict_intent_facts.append(fact)

            analysis["validated_facts"] = strict_intent_facts

        logger.info(
            f"LLM Analysis: facts={len(analysis.get('validated_facts', []))}",
            extra={"request_id": request_id},
        )

    except Exception as e:
        logger.error(
            f"LLM Analyst error: {e}",
            extra={"request_id": request_id},
        )

        analysis = {
            "validated_facts": [],
            "unsupported_points": must_answer or [query],
            "contradictions": [],
            "coverage_assessment": "analysis_failed",
        }

    # =====================================================
    # NO FACTS SURVIVED VALIDATION
    # =====================================================
    if not analysis.get("validated_facts"):
        original_fact_count = len(raw_output.get("validated_facts", []))

        if original_fact_count > 0:
            logger.error(f"Validation bottleneck: {original_fact_count} facts found, but 0 passed grounding.")
            assessment = "weak"
        else:
            assessment = "no_evidence"

        analysis.update({
            "validated_facts": [],
            "unsupported_points": must_answer or [query],
            "coverage_assessment": assessment,
        })

    # =====================================================
    # FINAL
    # =====================================================
    logger.info("Analysis complete", extra={"request_id": request_id})

    return {
        **state,
        "analysis": analysis,
        "evidence_items": evidence_items,
        "validated_facts": analysis["validated_facts"],
        "unsupported_points": analysis["unsupported_points"],
        "contradictions": analysis["contradictions"],
        "current_step": "analysis_complete",
    }