from __future__ import annotations

from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase
from observability.logger import setup_custom_logger

from graph_pipeline.normalization import normalize_donor

from graph_pipeline.cypher_queries import (
    SEARCH_PROJECT_BY_ID,
    SEARCH_PROJECTS_BY_COUNTRY_QUERY,
    SEARCH_PROJECTS_BY_SECTOR_QUERY,
    SEARCH_PROJECTS_QUERY,
    SEARCH_AVG_RATING_BY_COUNTRY,
    SEARCH_DONORS_BY_COUNTRY_SECTOR,
    SEARCH_COUNT_PROJECTS,
    SEARCH_TOP_PROJECTS,
    SEARCH_PROJECT_RELATIONS_QUERY,
    SEARCH_CHUNKS_FOR_PROJECT_QUERY,
    SEARCH_CHUNKS_BY_KEYWORD_QUERY,
    DISTINCT_COUNTRIES_QUERY,
    DISTINCT_SECTORS_QUERY,
    DISTINCT_DONORS_QUERY,
    COUNT_GRAPH_QUERY,
    SEARCH_RISK_CHUNKS_QUERY,
    SEARCH_PROJECTS_BY_DONOR_QUERY,
    SEARCH_COUNTRY_DONOR_RISK_QUERY,
    SEARCH_DISTINCT_DONORS_BY_SECTOR
    )

logger = setup_custom_logger("Neo4jRetriever")

class Neo4jRetriever:

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        database: str = "neo4j",
    ):
        self.driver = GraphDatabase.driver(
            uri,
            auth=(user, password),

            # Fast failure if Neo4j unavailable
            connection_timeout=5,

            # Prevent stale pooled connections
            max_connection_lifetime=30,

            # Retry timeout
            max_transaction_retry_time=5,

            # Pool settings
            max_connection_pool_size=50,

            # Keep TCP alive
            keep_alive=True,
        )

        self.database = database

    def close(self) -> None:
        self.driver.close()

    def _run(self, query: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        try:
            with self.driver.session(database=self.database) as session:
                return [record.data() for record in session.run(query, params or {})]
        except Exception as e:
            logger.error(f"Neo4j query failed: {e}")
            return []


    @staticmethod
    def _normalize_project_row(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "project_id": row.get("project_id"),
            "title": row.get("title"),
            "rating": row.get("rating"),
            "country": row.get("country"),
            "sector": row.get("sector"),
            "donor": row.get("donor"),
            "start_year": row.get("start_year"),
            "eval_year": row.get("eval_year"),
            "countries": row.get("countries"),
            "sectors": row.get("sectors"),
            "donors": row.get("donors"),
        }



    @staticmethod
    def _normalize_evidence_row(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "evidence_id": row.get("evidence_id"),
            "chunk_id": row.get("chunk_id"),
            "chunk_index": row.get("chunk_index"),
            "text": row.get("text"),
            "project_id": row.get("project_id"),
            "title": row.get("title"),
            "country": row.get("country"),
            "sector": row.get("sector"),
            "donor": row.get("donor"),
            "rating": row.get("rating"),
            "eval_year": row.get("eval_year"),
            "start_year": row.get("start_year"),
            "risk_type": row.get("risk_type"),
            "severity": row.get("severity"),
        }



    def get_project_by_id(self, project_id: Any) -> List[Dict[str, Any]]:
        rows = self._run(SEARCH_PROJECT_BY_ID, {"project_id": str(project_id)})
        return [self._normalize_project_row(r) for r in rows]

    def search_projects_by_country(self, country: Optional[str], limit: int = 10) -> List[Dict[str, Any]]:
        rows = self._run(SEARCH_PROJECTS_BY_COUNTRY_QUERY, {"country": country, "limit": limit})
        return [self._normalize_project_row(r) for r in rows]

    def search_projects_by_sector(self, sector: Optional[str], limit: int = 10) -> List[Dict[str, Any]]:
        rows = self._run(SEARCH_PROJECTS_BY_SECTOR_QUERY, {"sector": sector, "limit": limit})
        return [self._normalize_project_row(r) for r in rows]

    def search_projects(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        rows = self._run(SEARCH_PROJECTS_QUERY, {"query": query, "limit": limit})
        return [self._normalize_project_row(r) for r in rows]

    def get_avg_rating_by_country(self, country: Optional[str]) -> List[Dict[str, Any]]:
        return self._run(SEARCH_AVG_RATING_BY_COUNTRY, {"country": country})

    def get_donors_by_country_sector(self, country: Optional[str], sector: Optional[str], limit: int = 10) -> List[Dict[str, Any]]:
        return self._run(SEARCH_DONORS_BY_COUNTRY_SECTOR, {"country": country, "sector": sector, "limit": limit})

    def count_projects(
        self,
        country: Optional[str] = None,
        sector: Optional[str] = None,
        donors: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        return self._run(
            SEARCH_COUNT_PROJECTS,
            {
                "country": country,
                "sector": sector,
                "donors": donors,
            }
        )

    def get_top_projects(
        self,
        country: Optional[str] = None,
        donors: Optional[List[str]] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        rows = self._run(
            SEARCH_TOP_PROJECTS,
            {
                "country": country,
                "donors": donors,
                "limit": limit,
            },
        )

        return [self._normalize_project_row(r) for r in rows]

    def get_project_relations(self, project_id: Any) -> List[Dict[str, Any]]:
        return self._run(SEARCH_PROJECT_RELATIONS_QUERY, {"project_id": str(project_id)})

    def get_project_chunks(self, project_id: Any, limit: int = 20) -> List[Dict[str, Any]]:
        rows = self._run(SEARCH_CHUNKS_FOR_PROJECT_QUERY, {"project_id": str(project_id), "limit": limit})
        return [self._normalize_evidence_row(r) for r in rows]

    def search_chunks_by_keyword(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        rows = self._run(SEARCH_CHUNKS_BY_KEYWORD_QUERY, {"query": query, "limit": limit})
        return [self._normalize_evidence_row(r) for r in rows]

    def search_projects_by_donor(
        self,
        donor: Optional[str],
        limit: int = 10,
    ) -> List[Dict[str, Any]]:

        normalized_donors = normalize_donor(donor)

        rows = self._run(
            SEARCH_PROJECTS_BY_DONOR_QUERY,
            {
                "donors": normalized_donors,
                "limit": limit,
            },
        )

        return [self._normalize_project_row(r) for r in rows]

    def search_country_donor_risks(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self._run(SEARCH_COUNTRY_DONOR_RISK_QUERY, {"limit": limit})

    def list_countries(self) -> List[str]:
        return [r["value"] for r in self._run(DISTINCT_COUNTRIES_QUERY)]

    def list_sectors(self) -> List[str]:
        return [r["value"] for r in self._run(DISTINCT_SECTORS_QUERY)]

    def list_donors(self) -> List[str]:
        return [r["value"] for r in self._run(DISTINCT_DONORS_QUERY)]

    def count_graph(self) -> List[Dict[str, Any]]:
        return self._run(COUNT_GRAPH_QUERY)

    def get_distinct_donors_by_sector(
        self,
        sector: Optional[str],
        limit: int = 50,
    ):
        return self._run(
            SEARCH_DISTINCT_DONORS_BY_SECTOR,
            {
                "sector": sector,
                "limit": limit,
            },
        )

    def search_risk_chunks(
        self,
        keywords: Optional[str] = None,
        country: Optional[str] = None,
        sector: Optional[str] = None,
        donors: Optional[List[str]] = None,
        eval_year_gte=None,
        eval_year_lte=None,
        risk_type: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:

        rows = self._run(
            SEARCH_RISK_CHUNKS_QUERY,
            {
                "keywords": keywords,
                "country": country,
                "sector": sector,
                "donors": donors,

                "eval_year_gte": eval_year_gte,
                "eval_year_lte": eval_year_lte,

                "risk_type": risk_type,
                "severity": severity,
                "limit": limit,
            },
        )

        return [self._normalize_evidence_row(r) for r in rows]

    def get_neighbor_chunks(
        self,
        project_id: str,
        chunk_index: int,
    ):
        query = """
        MATCH (ch:Chunk)

        WHERE ch.project_id = $project_id
        AND ch.chunk_index >= $chunk_index - 1
        AND ch.chunk_index <= $chunk_index + 1

        RETURN ch
        ORDER BY ch.chunk_index
        """

        return self._run(query, {
            "project_id": project_id,
            "chunk_index": chunk_index,
        })

    def export_evidence_for_embeddings(self):

        query = """
        MATCH (r:Risk)-[:SUPPORTED_BY]->(e:Evidence)

        RETURN
            e.evidence_id AS evidence_id,
            e.text AS text,

            r.normalized_label AS risk_type,

            e.severity AS severity,
            e.project_id AS project_id,
            e.country AS country,
            e.sector AS sector,
            e.donor AS donor,
            e.rating AS rating,
            e.eval_year AS eval_year,
            e.start_year AS start_year
        """

        return self._run(query)
