from typing import Dict, Any, List

from orchestration.state import AgentState
from observability.logger import setup_custom_logger

logger = setup_custom_logger("DirectAnswerAgent")


# =========================================================
# DONOR NORMALIZATION
# =========================================================

DONOR_LABELS = {
    "WB": "WORLD BANK",
    "ASIANDB": "ASIAN DEVELOPMENT BANK",
    "AFRICANDB": "AFRICAN DEVELOPMENT BANK",
    "DFID": "UK DFID",
    "DFAT": "AUSTRALIAN DFAT",
    "JICA": "JICA",
    "GEF": "GLOBAL ENVIRONMENT FACILITY",
}


def normalize_donor_name(
    donor: Any
) -> str:

    donor = str(donor).strip()

    return DONOR_LABELS.get(
        donor.upper(),
        donor,
    )


# =========================================================
# SAFE ROW EXTRACTION
# =========================================================

def extract_row(doc):

    try:

        # LangChain Document
        if hasattr(doc, "metadata"):

            metadata = getattr(doc, "metadata")

            if isinstance(metadata, dict):
                return metadata

        # Dictionary
        if isinstance(doc, dict):

            if isinstance(doc.get("metadata"), dict):
                return doc["metadata"]

            return doc

        return {}

    except Exception:

        return {}


# =========================================================
# AGGREGATION RENDER
# =========================================================

def render_aggregation(
    docs: List[Dict[str, Any]]
) -> str:

    if not docs:
        return "No results found."

    row = extract_row(docs[0])

    avg_rating = row.get("avg_rating")

    total_count = (
        row.get("total_count")
        or row.get("project_count")
        or row.get("count")
    )

    if avg_rating is not None:

        try:
            avg_rating = round(float(avg_rating), 2)
        except Exception:
            pass

        return (
            f"Average rating: {avg_rating}\n"
            f"Projects analyzed: {total_count}"
        )

    if total_count is not None:

        return f"Total matching projects: {total_count}"

    return "No aggregation result available."



def render_ranking(
    docs: List[Dict[str, Any]]
) -> str:

    if not docs:
        return "No ranked projects found."

    lines = []

    for i, doc in enumerate(docs, start=1):

        row = extract_row(doc)

        title = str(
            row.get("title", "Unknown Project")
        )

        donor = normalize_donor_name(
            row.get("donor", "Unknown Donor")
        )

        rating = row.get(
            "rating",
            "N/A",
        )

        country = str(
            row.get("country", "Unknown Country")
        )

        sector = str(
            row.get("sector", "Unknown Sector")
        )

        try:
            rating = round(float(rating), 2)
        except Exception:
            pass

        lines.append(
            f"{i}. {title} | "
            f"Rating={rating} | "
            f"Donor={donor} | "
            f"Country={country} | "
            f"Sector={sector}"
        )

    return "\n".join(lines)


# =========================================================
# ENTITY LOOKUP
# =========================================================

def render_entity_lookup(
    docs: List[Dict[str, Any]]
) -> str:

    if not docs:
        return "No entities found."

    values = []

    for doc in docs:

        # =====================================
        # NEW GRAPH FORMAT
        # donors stored inside doc["data"]
        # =====================================

        if isinstance(doc, dict):

            data_rows = doc.get("data", [])

            if isinstance(data_rows, list):

                for row in data_rows:

                    if not isinstance(row, dict):
                        continue

                    donor = row.get("donor")

                    if donor:

                        values.append(
                            normalize_donor_name(donor)
                        )

        # =====================================
        # FALLBACK COMPATIBILITY
        # =====================================

        row = extract_row(doc)

        donor = row.get("donor")

        if donor:

            values.append(
                normalize_donor_name(donor)
            )

    # =====================================
    # DEDUPE + SORT
    # =====================================

    values = sorted(
        set(
            str(v).strip()
            for v in values
            if v
        )
    )

    if not values:
        return "No entities found."

    # =====================================
    # FINAL RESPONSE
    # =====================================

    return (
        "## Distinct Donors Identified\n\n"
        + "\n".join(
            f"- {value}"
            for value in values
        )
    )



# =========================================================
# COUNTRY DONOR RISK RENDER
# =========================================================

def render_country_donor_risk(
    docs: List[Dict[str, Any]]
) -> str:

    if not docs:
        return (
            "No governance-risk graph patterns found."
        )

    sections = []

    for raw_row in docs:

        row = extract_row(raw_row)

        # -------------------------------------
        # COUNTRY
        # -------------------------------------

        country = str(
            row.get(
                "country",
                "Unknown Country",
            )
        )

        # -------------------------------------
        # DONORS
        # -------------------------------------

        donors = row.get("donors")

        if donors is None:
            donors = []

        if not isinstance(donors, list):
            donors = [str(donors)]

        donor_block = "\n".join(
            f"- {normalize_donor_name(d)}"
            for d in donors
            if d
        )

        if not donor_block:
            donor_block = "- Unknown"

        # -------------------------------------
        # RISKS
        # -------------------------------------

        risks = row.get("risks")

        if risks is None:
            risks = []

        if not isinstance(risks, list):
            risks = [str(risks)]

        risk_block = "\n".join(
            f"- {str(r)}"
            for r in risks
            if r
        )

        if not risk_block:
            risk_block = (
                "- No explicit risks identified"
            )

        # -------------------------------------
        # PROJECT COUNT
        # -------------------------------------

        project_count = row.get("project_count")

        if project_count is not None:

            try:
                project_count = int(project_count)

            except Exception:
                project_count = 0


        # -------------------------------------
        # SECTION
        # -------------------------------------

        lines = [f"## {country}"]

        # ---------------------------------
        # DONORS
        # ---------------------------------

        if donors:

            lines.append("\n### Donors")

            for donor in donors:

                lines.append(
                    f"- {normalize_donor_name(donor)}"
                )

        # ---------------------------------
        # RISKS
        # ---------------------------------

        if risks:

            lines.append("\n### Risks")

            for risk in risks:

                lines.append(
                    f"- {risk}"
                )

        # ---------------------------------
        # PROJECT COUNT
        # ONLY if explicitly retrieved
        # ---------------------------------

        if project_count is not None:

            lines.append(
                f"\n### Projects\n{project_count}"
            )

        sections.append(
            "\n".join(lines)
        )

    return "\n\n---\n\n".join(sections)


# =========================================================
# BUILD SOURCES
# =========================================================

def build_sources(
    docs: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:

    sources = []

    for i, doc in enumerate(docs, start=1):

        row = extract_row(doc)

        country = row.get("country")

        if country:

            source_name = (
                f"Neo4j Graph ({country})"
            )

        else:

            source_name = doc.get(
                "source",
                "Neo4j (Knowledge Graph)",
            )

        sources.append({

            "id": i,

            "source": source_name,

            "type": "graph",
        })

    return sources


# =========================================================
# BUILD DIAGNOSTICS
# =========================================================

def build_diagnostics(
    query_type: str,
    retrieved_docs: List[Dict[str, Any]],
    sources: List[Dict[str, Any]],
) -> Dict[str, Any]:

    return {

        "documents_count": len(retrieved_docs),

        "sources_count": len(sources),

        "query_type": query_type,

        "cache_hit": False,
    }


# =========================================================
# MAIN AGENT
# =========================================================

def direct_graph_answer_agent(
    state: AgentState
) -> Dict[str, Any]:

    request_id = (
        state.get("metadata", {})
        .get("request_id", "no_id")
    )

    query_type = state.get(
        "query_type",
        "default",
    )

    retrieved_docs = state.get(
        "retrieved_docs",
        [],
    )

    try:

        logger.info(
            f"Retrieved docs count="
            f"{len(retrieved_docs)}",
            extra={
                "request_id": request_id
            },
        )

        logger.info(
            f"Retrieved docs payload="
            f"{retrieved_docs}",
            extra={
                "request_id": request_id
            },
        )

        # =====================================
        # COUNTRY DONOR RISK
        # =====================================

        if query_type == "country_donor_risk":

            logger.info(
                f"country_donor_risk docs="
                f"{retrieved_docs}",
                extra={
                    "request_id": request_id
                },
            )

            answer = render_country_donor_risk(
                retrieved_docs
            )

        # =====================================
        # AGGREGATION
        # =====================================

        elif query_type in {
            "aggregation",
            "count",
            "avg_rating",
        }:

            answer = render_aggregation(
                retrieved_docs
            )

        # =====================================
        # RANKING
        # =====================================

        elif query_type in {
            "ranking",
            "top",
        }:

            answer = render_ranking(
                retrieved_docs
            )

        # =====================================
        # ENTITY LOOKUP
        # =====================================

        elif query_type in {
            "entity_lookup",
            "donors",
        }:

            answer = render_entity_lookup(
                retrieved_docs
            )

        # =====================================
        # FALLBACK
        # =====================================

        else:

            answer = (
                "Unsupported direct query type."
            )

        logger.info(
            f"Direct answer generated "
            f"type={query_type}",
            extra={
                "request_id": request_id
            },
        )

        # =====================================
        # SOURCES
        # =====================================

        sources = build_sources(
            retrieved_docs
        )

        # =====================================
        # DIAGNOSTICS
        # =====================================

        diagnostics = build_diagnostics(
            query_type=query_type,
            retrieved_docs=retrieved_docs,
            sources=sources,
        )

        # =====================================
        # SAFE RETURN
        # =====================================

        return {

            "query": state.get("query"),

            "query_type": query_type,

            "retrieved_docs": retrieved_docs,

            "sources": sources,

            "diagnostics": diagnostics,

            "final_report": answer,

            "report": answer,

            "validated_facts": [],

            "metadata": state.get(
                "metadata",
                {},
            ),

            "current_step":
                "direct_answer_complete",
        }

    except Exception as e:

        logger.exception(
            f"Direct answer error: {e}",
            extra={
                "request_id": request_id
            },
        )

        return {

            "query": state.get("query"),

            "query_type": query_type,

            "retrieved_docs": [],

            "sources": [],

            "diagnostics": {

                "risk_score": None,

                "documents_count": 0,

                "sources_count": 0,

                "query_type": query_type,

                "cache_hit": False,
            },

            "final_report":
                "Error generating direct answer.",

            "report":
                "Error generating direct answer.",

            "validated_facts": [],

            "metadata": state.get(
                "metadata",
                {},
            ),

            "current_step":
                "direct_answer_failed",
        }