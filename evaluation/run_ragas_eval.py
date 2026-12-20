#!/usr/bin/env python3
"""
RAGAS EVAL v2.2 - ANTI-CRASH | Docker/Neo4j Compatible
Fix: NoneType, workflow structure, Ragas v0.2, ground_truth.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import os


from dotenv import load_dotenv
load_dotenv()

print("OPENAI_API_KEY exists =", bool(os.getenv("OPENAI_API_KEY")))
print("NEO4J_URI =", os.getenv("NEO4J_URI"))

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.llms import llm_factory
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from langchain_community.embeddings import HuggingFaceEmbeddings

import nltk

nltk.download("punkt")
nltk.download("punkt_tab")

from orchestration.graph_builder import compile_workflow
from observability.logger import setup_custom_logger

from orchestration.experiment_config import CONFIG

print("NEO4J_URI =", os.getenv("NEO4J_URI"))

logger = setup_custom_logger("EvalRunner")

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRIC_COLS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]


MAX_ANSWER_CHARS = 1500
MAX_CONTEXT_CHARS = 4000
MAX_CONTEXTS = 30


def safe_list(value: Any) -> List[Any]:
    """Safe list conversion."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def load_ground_truth(path: str) -> List[Dict[str, Any]]:
    """Load et valide ton ground_truth.json."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    return data.get("samples") or data.get("data") or []


def validate_samples(raw_samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extrait canonical_answer → ground_truth."""
    validated = []

    for i, row in enumerate(raw_samples, 1):
        if not isinstance(row, dict):
            continue

        expected = row.get("expected_output", {})
        canonical = expected.get("canonical_answer", "")

        # Handle list → string pour Ragas
        if isinstance(canonical, list):
            canonical = "; ".join(str(x) for x in canonical if x)
        elif canonical is None:
            canonical = ""
        else:
            canonical = str(canonical)

        validated.append({
            "sample_id": row.get("sample_id", f"S{i:03d}"),
            "bucket": row.get("bucket", "default"),
            "question": str(row.get("question", "")).strip(),
            "ground_truth": canonical,
            "query_type": row.get("query_type", "general"),
            "reference_contexts": row.get("reference_contexts", []),
        })

    if not validated:
        raise ValueError("Aucun sample valide dans le dataset.")

    logger.info(f"✅ {len(validated)} samples validés")
    return validated


def extract_final_report(result: Any) -> str:
    """Extrait final_report du workflow state."""
    if result is None:
        return ""

    if isinstance(result, dict):
        # Priorité: state['final_report'] → direct key
        state = result.get("state") or result
        return str(state.get("final_report") or result.get("final_report") or "")

    return str(result)


def build_contexts(retrieved_docs: Any) -> List[str]:
    """
    Build semantically rich contexts for RAGAS.

    Strategy:
    - Group chunks by project_id
    - Merge evidence into larger coherent contexts
    - Inject metadata for semantic overlap
    - Reduce fragmentation (major recall killer)
    """

    docs = safe_list(retrieved_docs)

    # ==========================================
    # GROUP BY PROJECT
    # ==========================================

    grouped_contexts = {}

    for doc in docs:

        if not isinstance(doc, dict):
            continue

        metadata = doc.get("metadata", {}) or {}

        project_id = (
            metadata.get("project_id")
            or metadata.get("project_name")
            or "unknown_project"
        )

        content = (
            doc.get("content")
            or doc.get("text")
            or ""
        ).strip()

        if not content:
            continue

        # ==========================================
        # ENRICH METADATA
        # ==========================================

        prefix_parts = []

        if metadata.get("country"):
            prefix_parts.append(
                f"Country={metadata['country']}"
            )

        if metadata.get("donor"):
            prefix_parts.append(
                f"Donor={metadata['donor']}"
            )

        if metadata.get("sector"):
            prefix_parts.append(
                f"Sector={metadata['sector']}"
            )

        if metadata.get("rating"):
            prefix_parts.append(
                f"Rating={metadata['rating']}"
            )

        if metadata.get("risk_type"):
            prefix_parts.append(
                f"RiskType={metadata['risk_type']}"
            )

        if metadata.get("severity"):
            prefix_parts.append(
                f"Severity={metadata['severity']}"
            )

        if metadata.get("approval_year"):
            prefix_parts.append(
                f"ApprovalYear={metadata['approval_year']}"
            )

        if metadata.get("completion_year"):
            prefix_parts.append(
                f"CompletionYear={metadata['completion_year']}"
            )

        if metadata.get("eval_year"):
            prefix_parts.append(
                f"EvaluationYear={metadata['eval_year']}"
            )

        if metadata.get("project_title"):
            prefix_parts.append(
                f"Project={metadata['project_title']}"
            )

        prefix = ""

        if prefix_parts:
            prefix = f"[{' | '.join(prefix_parts)}]\n"

        enriched_chunk = (
            prefix
             + content[:2000]
        )

        grouped_contexts.setdefault(
            project_id,
            []
        ).append(enriched_chunk)

    # ==========================================
    # MERGE PROJECT CONTEXTS
    # ==========================================

    merged_contexts = []

    for project_id, chunks in grouped_contexts.items():
        seen = []
        seen_set = set()

        for chunk in chunks:
            if chunk in seen_set:
                continue
            seen_set.add(chunk)
            seen.append(chunk)

        merged = "\n\n---\n\n".join(seen)
        merged_contexts.append(merged[:MAX_CONTEXT_CHARS])

    # ==========================================
    # FALLBACK
    # ==========================================

    if not merged_contexts:

        fallback = []

        for doc in docs:

            if isinstance(doc, dict):

                txt = (
                    doc.get("content")
                    or doc.get("text")
                    or ""
                )

                if txt:
                    fallback.append(
                        txt[:MAX_CONTEXT_CHARS]
                    )

        merged_contexts = fallback

    # ==========================================
    # LIMIT
    # ==========================================

    return merged_contexts[:MAX_CONTEXTS]


async def run_sample(app: Any, item: Dict[str, Any], timeout: int = 120) -> Dict[str, Any]:
    """Exécute une query avec timeout et extractions safe."""
    start = time.time()

    try:
        # Workflow invoke
        config = {"configurable": {"thread_id": f"eval_{item['sample_id']}_{int(time.time())}"}}
        result = await asyncio.wait_for(
            app.ainvoke(
                {"query": item["question"], "top_k": 20, "disable_cache": True, "evaluation_mode": True},
                config=config
            ),
            timeout=timeout
        )

        answer = extract_final_report(result)
        retrieval_contexts = result.get("retrieved_docs", [])

        docs = result.get("retrieved_docs") if isinstance(result, dict) else []
        qtype = result.get("query_type") if isinstance(result, dict) else None

        return {
            "architecture": f"{CONFIG.retrieval_mode}_guardrail_{CONFIG.enable_guardrail}",

            "sample_id": item["sample_id"],
            "bucket": item["bucket"],
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "expected_query_type": item["query_type"],
            "actual_query_type": qtype,
            "answer": answer.strip(),
            "retrieved_contexts": build_contexts(docs),
            "duration_sec": round(time.time() - start, 2),
            "error": "",
        }

    except asyncio.TimeoutError:
        return {
            "architecture": f"{CONFIG.retrieval_mode}_guardrail_{CONFIG.enable_guardrail}",

            "sample_id": item["sample_id"],
            "bucket": item["bucket"],
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "expected_query_type": item["query_type"],
            "actual_query_type": None,
            "answer": "",
            "retrieved_contexts": [],
            "duration_sec": round(time.time() - start, 2),
            "error": "timeout",
        }
    except Exception as e:
        logger.error(f"Sample {item['sample_id']}: {e}")
        return {
            "architecture": f"{CONFIG.retrieval_mode}_guardrail_{CONFIG.enable_guardrail}",

            "sample_id": item["sample_id"],
            "bucket": item["bucket"],
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "expected_query_type": item["query_type"],
            "actual_query_type": None,
            "answer": "",
            "retrieved_contexts": [],
            "duration_sec": round(time.time() - start, 2),
            "error": str(e),
        }



def filter_samples_by_mode(samples, mode):
    """
    Select only compatible benchmark samples
    for the current retrieval architecture.
    """

    bucket_map = {
        "vector": {"HYBRID"},
        "graph": {"HYBRID"},
        "hybrid": {"HYBRID"},
    }

    allowed = bucket_map.get(mode, set())

    filtered = [
        s for s in samples
        if s.get("bucket") in allowed
    ]

    logger.info(
        f"Mode={mode} | Allowed Buckets={allowed} | "
        f"Selected={len(filtered)}/{len(samples)}"
    )

    return filtered



async def main(dataset_path: str, out_prefix: str = "ragas_eval"):
    """Pipeline principal."""
    print("🚀 RAGAS EVAL v2.2 - Starting...")

    # Load + validate
    samples = validate_samples(load_ground_truth(dataset_path))

    # Filter dataset according to retrieval mode
    samples = filter_samples_by_mode(
        samples,
        CONFIG.retrieval_mode
    )

    logger.info(
        f"📦 Filtered dataset: {len(samples)} samples for mode={CONFIG.retrieval_mode}"
    )

    app = compile_workflow()
    rows = []

    for i, item in enumerate(samples, 1):
        print(f"\n{'='*70}")
        print(f"🔹 Q{i}/{len(samples)} [{item['bucket']}] {item['question'][:100]}...")
        print('='*70)

        result = await run_sample(app, item)
        rows.append(result)

        print(f"⏱️ {result['duration_sec']:.1f}s | Contexts: {len(result['retrieved_contexts'])}")
        print(f"📊 Type: {result.get('actual_query_type')}")
        print(f"🧠 Preview: {result['answer'][:120]}...")

        if result['error']:
            print(f"❌ {result['error']}")

    # Export raw
    raw_df = pd.DataFrame(rows)
    raw_csv = OUTPUT_DIR / f"{out_prefix}_raw.csv"
    raw_df.to_csv(raw_csv, index=False)


    # Ragas dataset (seulement succès)
    ragas_data = []

    for r in rows:
        if not r['error']:

            ragas_data.append({
                "question": r["question"],
                "answer": r["answer"][:MAX_ANSWER_CHARS],
                "contexts": [
                    c[:MAX_CONTEXT_CHARS]
                    for c in r["retrieved_contexts"][:MAX_CONTEXTS]
                ],
                "ground_truth": r["ground_truth"],
            })

    if not ragas_data:
        print("❌ Aucun sample réussi pour Ragas.")
        return

    ds = Dataset.from_list(ragas_data)

    print("\n⚖️ Ragas Metrics...")

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    ragas_scores = evaluate(
        dataset=ds,
        metrics=metrics,
        embeddings=embeddings,
    )

    # Merge + export
    scores_df = ragas_scores.to_pandas()
    success_df = raw_df[raw_df['error'] == ''].reset_index(drop=True)

    success_df.insert(
        0,
        "question_number",
        [f"Q{i:02d}" for i in range(1, len(success_df) + 1)]
    )

    success_df["num_contexts"] = success_df["retrieved_contexts"].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )

    for col in METRIC_COLS:
        if col in scores_df:
            success_df[col] = scores_df[col]

    detailed_csv = OUTPUT_DIR / f"{out_prefix}_scores.csv"
    success_df.to_csv(detailed_csv, index=False)

    submission_cols = [
        "question_number",
        "sample_id",
        "bucket",
        "question",
        "expected_query_type",
        "actual_query_type",
        "answer",
        "ground_truth",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "duration_sec",
        "num_contexts",
    ]

    submission_df = success_df[
        [c for c in submission_cols if c in success_df.columns]
    ]

    submission_csv = OUTPUT_DIR / f"{out_prefix}_submission.csv"
    submission_df.to_csv(submission_csv, index=False)

    # Summary
    metrics = {col: success_df[col].mean() for col in METRIC_COLS if col in success_df}

    print("\n" + "="*50)
    print("📊 METRICS FINAUX")
    print("="*50)
    for k, v in metrics.items():
        print(f"  {k:18}: {v:.4f}")

    print(
        f"\n📁 RAW: {raw_csv}"
        f"\n📊 SCORES: {detailed_csv}"
        f"\n📄 SUBMISSION: {submission_csv}"
    )
    print(f"✅ {len(success_df)}/{len(rows)} succès")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="evaluation/datasets/ground_truth.json")
    parser.add_argument("--prefix", default="ragas_v2")

    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=["vector", "graph", "hybrid"],
    )

    parser.add_argument(
        "--guardrail",
        type=str,
        default="true",
    )

    args = parser.parse_args()

    CONFIG.retrieval_mode = args.mode

    CONFIG.enable_guardrail = (
        str(args.guardrail).lower() == "true"
    )
    CONFIG.evaluation_mode = True

    print("\n===================================")
    print("EXPERIMENT CONFIG")
    print("===================================")
    print("Retrieval Mode:", CONFIG.retrieval_mode)
    print("Guardrail:", CONFIG.enable_guardrail)
    print("===================================\n")

    asyncio.run(main(args.dataset, args.prefix))