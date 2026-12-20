from __future__ import annotations

from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import os
import re
import pickle

import faiss
import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer

from orchestration.state import AgentState
from observability.logger import setup_custom_logger

from graph_pipeline.neo4j_retriever import Neo4jRetriever
from graph_pipeline.normalization import (
    normalize_donor,
    normalize_sector,
    DONOR_QUERY_EXPANSION,
)
from graph_pipeline.entity_catalog import (
    load_entity_catalogs,
    get_entity_catalogs,
)

logger = setup_custom_logger("RetrieverAgent")


# =========================================================
# CONSTANTS
# =========================================================

DOCSTORE_PATH = Path("data/processed/evidence_docstore.pkl")
INDEX_PATH = Path("data/processed/evidence_faiss.bin")

EMBED_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

GRAPH_ONLY_TYPES = {
    "count",
    "aggregation",
    "avg_rating",
    "entity_lookup",
    "ranking",
    "donors",
    "top",
    "country_donor_risk",
}

FILTER_FIELDS = {
    "country",
    "sector",
    "donor",
    "donors",
    "recipient",
}

STRICT_FILTER_FIELDS = {
    "country",
    "sector",
    "donors",
}


# =========================================================
# RETRIEVAL POLICIES
# =========================================================

RETRIEVAL_POLICIES = {

    "risk_extraction": {
        "candidate_k": 20,
        "final_k": 5,
        "graph_limit_multiplier": 2,
        "allow_soft_filters": True,
        "min_similarity": 0.38,
    },

    "comparison": {
        "candidate_k": 15,
        "final_k": 5,
        "graph_limit_multiplier": 2,
        "allow_soft_filters": True,
        "min_similarity": 0.40,
    },

    "summary": {
        "candidate_k": 15,
        "final_k": 5,
        "graph_limit_multiplier": 1,
        "allow_soft_filters": True,
        "min_similarity": 0.42,
    },

    "temporal_analysis": {
        "candidate_k": 20,
        "final_k": 6,
        "graph_limit_multiplier": 2,
        "allow_soft_filters": True,
        "min_similarity": 0.40,
    },

    "ranking": {
        "candidate_k": 10,
        "final_k": 5,
        "graph_limit_multiplier": 1,
        "allow_soft_filters": False,
        "min_similarity": 0.45,
    },

    "default": {
        "candidate_k": 15,
        "final_k": 5,
        "graph_limit_multiplier": 1,
        "allow_soft_filters": True,
        "min_similarity": 0.40,
    },
}


# =========================================================
# MODELS
# =========================================================

model = SentenceTransformer(EMBED_MODEL_NAME)

docstore = (
    pickle.load(open(DOCSTORE_PATH, "rb"))
    if DOCSTORE_PATH.exists()
    else []
)

index = (
    faiss.read_index(str(INDEX_PATH))
    if INDEX_PATH.exists()
    else None
)


# =========================================================
# DATA CLASSES
# =========================================================

@dataclass
class RetrievalFilters:
    country: Optional[str] = None
    sector: Optional[str] = None
    donor: Optional[str] = None
    donors: Optional[List[str]] = None
    recipient: Optional[str] = None
    project_id: Optional[str] = None


# =========================================================
# HELPERS
# =========================================================

def make_json_safe(value):

    if value is None:
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, list):
        return [make_json_safe(v) for v in value]

    if isinstance(value, dict):
        return {
            str(k): make_json_safe(v)
            for k, v in value.items()
        }

    return str(value)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", normalize_text(text))


def extract_top_k(query: str, default: int) -> int:

    match = re.search(r"\btop\s+(\d+)\b", query.lower())

    if match:
        return max(1, int(match.group(1)))

    return default


# =========================================================
# ENTITY EXTRACTION
# =========================================================

def extract_project_id(query: str) -> Optional[str]:

    match = re.search(
        r"project\s*(id)?\s*(\d+)",
        query.lower(),
    )

    return match.group(2) if match else None


def exact_token_match(
    query: str,
    candidate: str,
) -> bool:

    pattern = rf"\b{re.escape(candidate.lower())}\b"

    return bool(
        re.search(pattern, query.lower())
    )


def extract_donors(
    query: str,
    donor_catalog: List[str],
) -> List[str]:

    matches = []

    for donor in donor_catalog:

        if exact_token_match(query, donor):
            matches.append(donor)

    return sorted(set(matches))


def fuzzy_extract(
    query: str,
    candidates: List[str],
    threshold: int = 88,
) -> Optional[str]:

    query = normalize_text(query)

    best = None
    best_score = 0

    for candidate in candidates:

        score = fuzz.token_set_ratio(
            query,
            candidate.lower(),
        )

        if score > best_score:
            best_score = score
            best = candidate

    if best_score >= threshold:
        return best

    return None


def parse_filters(
    query: str,
    entity_catalog: Dict[str, List[str]],
) -> RetrievalFilters:

    donors = extract_donors(
        query,
        entity_catalog.get("donors", []),
    )

    normalized_donors = normalize_donor(
        donors
    )

    expanded_donors = []

    for donor in normalized_donors:

        expanded_donors.extend(
            DONOR_QUERY_EXPANSION.get(
                donor,
                [donor],
            )
        )

    expanded_donors = sorted(set(
        d.upper().strip()
        for d in expanded_donors
    ))

    return RetrievalFilters(

        country=fuzzy_extract(
            query,
            entity_catalog.get("countries", []),
        ),

        sector=normalize_sector(
            fuzzy_extract(
                query,
                entity_catalog.get("sectors", []),
            )
        ),

        donor=normalized_donors[0] if normalized_donors else None,

        donors=expanded_donors,

        recipient=fuzzy_extract(
            query,
            entity_catalog.get("recipients", []),
        ),

        project_id=extract_project_id(query),
    )


# =========================================================
# FILTERING
# =========================================================

def metadata_matches(
    metadata: Dict[str, Any],
    filters: RetrievalFilters,
) -> bool:

    if filters.country:

        if normalize_text(
            metadata.get("country", "")
        ) != normalize_text(filters.country):
            return False

    if filters.sector:

        score = fuzz.token_set_ratio(
            metadata.get("sector", ""),
            filters.sector,
        )

        if score < 90:
            return False

    if filters.donors:

        donor_meta = normalize_text(
            metadata.get("donor", "")
        )

        valid = any(
            donor_meta == normalize_text(d)
            for d in filters.donors
        )

        if not valid:
            return False

    return True


def soft_filter_score(
    metadata: Dict[str, Any],
    filters: RetrievalFilters,
) -> float:

    score = 0.0

    if filters.country:

        if normalize_text(
            metadata.get("country", "")
        ) == normalize_text(filters.country):
            score += 0.4

    if filters.sector:

        sector_score = fuzz.token_set_ratio(
            metadata.get("sector", ""),
            filters.sector,
        )

        score += 0.3 * (sector_score / 100)

    if filters.donors:

        donor_meta = normalize_text(
            metadata.get("donor", "")
        )

        if any(
            donor_meta == normalize_text(d)
            for d in filters.donors
        ):
            score += 0.3

    return min(score, 1.0)


# =========================================================
# VECTOR SEARCH
# =========================================================

class VectorRetriever:

    def __init__(self):

        self.index = index
        self.docstore = docstore
        self.model = model

    def search(
        self,
        query: str,
        filters: RetrievalFilters,
        k: int,
        min_similarity: float,
    ) -> List[Dict[str, Any]]:

        if self.index is None:
            return []

        query_vec = self.model.encode(
            [query],
            normalize_embeddings=True,
        ).astype("float32")

        scores, indices = self.index.search(
            query_vec,
            k,
        )

        rows = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            if float(score) < min_similarity:
                continue

            doc = self.docstore[idx]

            metadata = doc.get("metadata", {})

            rows.append({

                "content": doc.get("content"),

                "metadata": metadata,

                "score": float(score),

                "source": "vector",

                "filter_score": soft_filter_score(
                    metadata,
                    filters,
                ),
            })

        return rows


# =========================================================
# GRAPH SEARCH
# =========================================================

class GraphRetriever:

    def __init__(self):

        self.retriever = Neo4jRetriever(
            uri=os.getenv("NEO4J_URI"),
            user=os.getenv("NEO4J_USER"),
            password=os.getenv("NEO4J_PASSWORD"),
            database=os.getenv(
                "NEO4J_DATABASE",
                "neo4j",
            ),
        )

    def close(self):
        self.retriever.close()

    def retrieve(
        self,
        query_type: str,
        filters: RetrievalFilters,
        limit: int,
    ) -> List[Dict[str, Any]]:

        if query_type in {"count", "aggregation"}:

            return self.retriever.count_projects(
                country=filters.country,
                sector=filters.sector,
                donors=filters.donors,
            )

        if query_type == "avg_rating":

            return self.retriever.get_avg_rating_by_country(
                filters.country
            )

        if query_type in {"top", "ranking"}:

            return self.retriever.get_top_projects(
                country=filters.country,
                donors=filters.donors,
                limit=limit,
            )

        if query_type == "entity_lookup":

            return self.retriever.get_distinct_donors_by_sector(
                sector=filters.sector,
                limit=limit,
            )

        return self.retriever.search_projects(
            query="risk",
            limit=limit,
        )


# =========================================================
# HYBRID RERANKING
# =========================================================

def rerank(
    rows: List[Dict[str, Any]],
    filters: RetrievalFilters,
    top_k: int,
) -> List[Dict[str, Any]]:

    def score(row):

        vector_score = float(
            row.get("score", 0.0)
        )

        filter_score = float(
            row.get("filter_score", 0.0)
        )

        source_boost = (
            0.1
            if row.get("source") == "graph"
            else 0.0
        )

        return (
            0.65 * vector_score +
            0.25 * filter_score +
            source_boost
        )

    ranked = sorted(
        rows,
        key=score,
        reverse=True,
    )

    return ranked[:top_k]


# =========================================================
# DEDUPLICATION
# =========================================================

def dedupe(
    rows: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:

    seen = set()
    output = []

    for row in rows:

        key = (
            row.get("metadata", {}).get("chunk_id")
            or row.get("content", "")[:200]
        )

        if key in seen:
            continue

        seen.add(key)
        output.append(row)

    return output


# =========================================================
# MAIN RETRIEVAL AGENT
# =========================================================

def retrieval_agent(
    state: AgentState
) -> Dict[str, Any]:

    query = state["query"]

    query_type = state.get(
        "query_type",
        "default",
    )

    policy = RETRIEVAL_POLICIES.get(
        query_type,
        RETRIEVAL_POLICIES["default"],
    )

    candidate_k = policy["candidate_k"]

    final_k = policy["final_k"]

    min_similarity = policy["min_similarity"]

    requested_top_k = extract_top_k(
        query,
        final_k,
    )

    entity_catalog = get_entity_catalogs()

    if not entity_catalog.get("donors"):
        entity_catalog = load_entity_catalogs(
            Neo4jRetriever(
                uri=os.getenv("NEO4J_URI"),
                user=os.getenv("NEO4J_USER"),
                password=os.getenv("NEO4J_PASSWORD"),
            )
        )

    filters = parse_filters(
        query,
        entity_catalog,
    )

    graph_rows = []
    vector_rows = []

    # =====================================================
    # GRAPH
    # =====================================================

    graph_retriever = GraphRetriever()

    try:

        graph_rows = graph_retriever.retrieve(
            query_type=query_type,
            filters=filters,
            limit=candidate_k,
        )

    finally:
        graph_retriever.close()

    # =====================================================
    # VECTOR
    # =====================================================

    if query_type not in GRAPH_ONLY_TYPES:

        vector_retriever = VectorRetriever()

        vector_rows = vector_retriever.search(
            query=query,
            filters=filters,
            k=max(candidate_k * 2, 30),
            min_similarity=min_similarity,
        )

    # =====================================================
    # FORMAT GRAPH
    # =====================================================

    formatted_graph = []

    for row in graph_rows:

        formatted_graph.append({

            "content": str(row),

            "metadata": row,

            "score": 0.7,

            "source": "graph",

            "filter_score": soft_filter_score(
                row,
                filters,
            ),
        })

    # =====================================================
    # FUSION
    # =====================================================

    rows = dedupe(
        formatted_graph + vector_rows
    )

    rows = rerank(
        rows=rows,
        filters=filters,
        top_k=requested_top_k,
    )

    # =====================================================
    # FINAL STRICT FILTER
    # =====================================================

    final_rows = []

    for row in rows:

        metadata = row.get("metadata", {})

        if metadata_matches(
            metadata,
            filters,
        ):
            final_rows.append(row)

    if not final_rows:
        final_rows = rows

    final_rows = [
        make_json_safe(row)
        for row in final_rows
    ]

    return {

        **state,

        "retrieved_docs": final_rows,

        "retrieval_filters": make_json_safe(
            filters.__dict__
        ),

        "query_type": query_type,

        "current_step": "retrieval_complete",
    }