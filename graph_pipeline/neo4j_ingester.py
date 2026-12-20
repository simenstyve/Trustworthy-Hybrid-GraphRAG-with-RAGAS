# graph_pipeline/neo4j_ingester.py

from __future__ import annotations

import os
import json
import argparse
from pathlib import Path
from typing import Any, Iterable, Dict, List

import pandas as pd
from neo4j import GraphDatabase
from dotenv import load_dotenv

from graph_pipeline.cypher_queries import (
    CREATE_CONSTRAINTS,
    CREATE_INDEXES,
    UPSERT_PROJECTS_QUERY,
    UPSERT_CHUNKS_QUERY,
    CLEAR_GRAPH_QUERY,
    COUNT_GRAPH_QUERY,
    BUILD_RISK_EVIDENCE_GRAPH,
)
from graph_pipeline.graph_models import (
    build_project_record,
    build_chunk_record,
)

load_dotenv()


class Neo4jIngester:
    def __init__(
        self,
        uri: str | None = None,
        username: str | None = None,
        password: str | None = None,
        database: str | None = None,
        batch_size: int = 500,
    ) -> None:
        self.uri = uri or os.getenv("NEO4J_URI", "neo4j://localhost:7687")
        self.username = username or os.getenv("NEO4J_USERNAME", os.getenv("NEO4J_USER", "neo4j"))
        self.password = password or os.getenv("NEO4J_PASSWORD")
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self.batch_size = batch_size

        if not self.password:
            raise ValueError("NEO4J_PASSWORD not found in environment variables.")

        self.driver = GraphDatabase.driver(
            self.uri,
            auth=(self.username, self.password),
        )

    def close(self) -> None:
        if self.driver:
            self.driver.close()

    def verify_connection(self) -> None:
        self.driver.verify_connectivity()
        print("✅ Neo4j connection established.")

    def setup_schema(self) -> None:
        with self.driver.session(database=self.database) as session:
            for query in CREATE_CONSTRAINTS:
                session.run(query)
            for query in CREATE_INDEXES:
                session.run(query)
        print("✅ Database schema (constraints & indexes) ready.")

    def clear_graph(self) -> None:
        with self.driver.session(database=self.database) as session:
            session.run(CLEAR_GRAPH_QUERY)
        print("🧹 Graph wiped clean.")

    @staticmethod
    def _chunked(rows: List[Dict[str, Any]], batch_size: int) -> Iterable[List[Dict[str, Any]]]:
        for i in range(0, len(rows), batch_size):
            yield rows[i : i + batch_size]

    @staticmethod
    def _replace_nan_with_none(df: pd.DataFrame) -> pd.DataFrame:
        return df.where(pd.notnull(df), None)

    def ingest_projects_from_csv(self, csv_path: str) -> int:
        csv_file = Path(csv_path)
        if not csv_file.exists():
            print(f"⚠️ CSV not found: {csv_path}")
            return 0

        df = pd.read_csv(csv_file)
        df = self._replace_nan_with_none(df)

        print(f"DEBUG: CSV Columns found: {df.columns.tolist()}")

        formatted_records: List[Dict[str, Any]] = []
        skipped = 0

        for _, row in df.iterrows():
            try:
                rec = build_project_record(row.to_dict())
                formatted_records.append(rec.to_dict())
            except Exception:
                skipped += 1
                continue

        if not formatted_records:
            print("❌ ERROR: No valid project records were built.")
            return 0

        total = len(formatted_records)
        with self.driver.session(database=self.database) as session:
            for batch in self._chunked(formatted_records, self.batch_size):
                session.run(UPSERT_PROJECTS_QUERY, rows=batch)

        print(f"✅ Successfully ingested {total:,} Project nodes.")
        if skipped:
            print(f"⚠️ Skipped {skipped:,} invalid project rows.")
        return total

    def ingest_chunks_from_json(self, json_path: str) -> int:
        json_file = Path(json_path)
        if not json_file.exists():
            print(f"⚠️ Chunks JSON not found: {json_path}")
            return 0

        with open(json_file, "r", encoding="utf-8") as f:
            records = json.load(f)

        if not isinstance(records, list):
            print("❌ Chunks JSON must be a list of records.")
            return 0

        valid_records: List[Dict[str, Any]] = []
        skipped = 0

        for idx, record in enumerate(records):
            try:
                if not isinstance(record, dict):
                    skipped += 1
                    continue

                text = record.get("text") or record.get("chunk_text") or record.get("content") or ""
                chunk = build_chunk_record(
                    metadata=record,
                    text=text,
                    default_chunk_index=idx,
                )
                valid_records.append(chunk.to_dict())
            except Exception:
                skipped += 1
                continue

        if not valid_records:
            print("❌ ERROR: No valid chunk records were built.")
            return 0

        total = len(valid_records)
        with self.driver.session(database=self.database) as session:
            for batch in self._chunked(valid_records, self.batch_size):
                session.run(UPSERT_CHUNKS_QUERY, rows=batch)

        print(f"✅ Ingested {total:,} Chunk nodes and relationships.")
        if skipped:
            print(f"⚠️ Skipped {skipped:,} invalid chunk rows.")
        return total


    def build_risk_evidence_graph(self) -> None:

        print("🧠 Building Risk → Evidence graph...")

        with self.driver.session(database=self.database) as session:

            result = session.run(
                BUILD_RISK_EVIDENCE_GRAPH
            )

            rows = [r.data() for r in result]

        print("✅ Risk evidence graph complete.")

        for row in rows[:10]:
            print(row)


    def get_stats(self) -> Dict[str, int]:
        with self.driver.session(database=self.database) as session:
            result = session.run(COUNT_GRAPH_QUERY)
            record = result.single()

        if record:
            return record.data()

        print("⚠️ No graph statistics could be retrieved.")
        return {
            "projects": 0,
            "chunks": 0,
            "donors": 0,
            "recipients": 0,
            "countries": 0,
            "sectors": 0,
        }

    def run_full_ingestion(
        self,
        csv_path: str,
        json_path: str,
        clear_first: bool = False,
    ) -> None:
        self.verify_connection()

        if clear_first:
            self.clear_graph()

        self.setup_schema()

        print("🚀 Starting graph ingestion...")
        self.ingest_projects_from_csv(csv_path)
        self.ingest_chunks_from_json(json_path)

        self.build_risk_evidence_graph()

        self.export_evidence_nodes()

        stats = self.get_stats()
        print("\n📊 FINAL GRAPH STATS:")
        for label, count in stats.items():
            print(f" - {label.capitalize()}: {count:,}")


    def export_evidence_nodes(
        self,
        output_path: str = "data/processed/evidence_chunks.json",
    ) -> int:

        print("📦 Exporting Evidence nodes...")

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

        with self.driver.session(database=self.database) as session:

            rows = [
                r.data()
                for r in session.run(query)
            ]

        output = []

        for idx, row in enumerate(rows):

            metadata = {

                "evidence_id": row.get("evidence_id"),

                "risk_type": row.get("risk_type"),

                "severity": row.get("severity"),

                "project_id": row.get("project_id"),

                "country": row.get("country"),
                "sector": row.get("sector"),
                "donor": row.get("donor"),

                "rating": row.get("rating"),

                "eval_year": row.get("eval_year"),
                "start_year": row.get("start_year"),

                "chunk_index": idx,
            }

            output.append({
                "text": row.get("text", ""),
                "metadata": metadata,
            })

        with open(output_path, "w", encoding="utf-8") as f:

            json.dump(
                output,
                f,
                ensure_ascii=False,
                indent=2,
            )

        print(f"✅ Exported {len(output):,} evidence rows")

        return len(output)





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AidData Neo4j Ingester")
    parser.add_argument("--csv-path", default="data/processed/aiddata_processed_ppd.csv")
    parser.add_argument("--chunks-json", default="data/processed/chunks.json")
    parser.add_argument("--clear", action="store_true", help="Clear graph before ingestion")
    args = parser.parse_args()

    ingester = Neo4jIngester()
    try:
        ingester.run_full_ingestion(
            csv_path=args.csv_path,
            json_path=args.chunks_json,
            clear_first=args.clear,
        )
    finally:
        ingester.close()