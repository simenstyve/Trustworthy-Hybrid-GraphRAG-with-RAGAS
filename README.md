# Trustworthy Hybrid GraphRAG for Project Governance and Risk Analysis

Reproducibility package for the manuscript:

> **Trustworthy Hybrid GraphRAG for Project Governance and Risk Analysis: A Development-Finance Case Study**
> Styve Simen, Simon P. Philbin, and Gordon Hunter
> Kingston University London

This repository contains the implementation, benchmark, evaluation scripts, experimental outputs, and supporting analysis for a verification-aware **Hybrid Graph–Text GraphRAG** framework designed for development-finance governance and risk analysis.

The system combines **Neo4j graph retrieval**, **FAISS semantic retrieval**, **BM25 lexical retrieval**, **multi-agent orchestration**, and a post-generation **Shadow Judge / GuardrailAgent** for evidence-grounding and query-constraint verification.

## Overview

Governance-oriented project analysis often requires both structured relationships and heterogeneous narrative evidence. The proposed framework therefore separates retrieval, synthesis, and verification rather than relying on a single retrieval channel or a single LLM pass.

The main pipeline is:

```mermaid
flowchart LR
    Q[User query] --> P[PlannerAgent]
    P --> R[RetrieverAgent]
    R --> G[Neo4j graph retrieval]
    R --> S[FAISS semantic retrieval]
    R --> B[BM25 lexical retrieval]
    G --> F[Hybrid fusion and reranking]
    S --> F
    B --> F
    F --> A[AnalystAgent]
    A --> RP[ReportAgent]
    RP --> J[Shadow Judge / GuardrailAgent]
    J --> O[Auditable final response]
    J -. refine / retry .-> A
```

### Core design

| Component | Role |
|---|---|
| Neo4j | Structured project, country, donor, sector, rating, risk, evidence, and temporal relationships |
| FAISS | Semantic retrieval over project and evidence text |
| BM25 | Lexical retrieval for exact and terminology-sensitive matching |
| Weighted RRF | Cross-channel candidate consolidation before final reranking |
| Query-type-specific reranking | Uses semantic score, metadata agreement, lexical overlap, risk severity, and risk-type alignment |
| PlannerAgent | Determines the retrieval strategy and query type |
| RetrieverAgent | Executes graph, semantic, and lexical retrieval |
| AnalystAgent | Produces evidence-grounded analytical findings |
| ReportAgent | Structures the final response |
| Shadow Judge / GuardrailAgent | Verifies claim–evidence grounding and query-constraint compliance, with refinement or abstention when required |

The retrieval fusion uses weighted reciprocal rank fusion with source weights **1.3 for graph**, **1.1 for semantic retrieval**, and **0.8 for BM25**, with `k = 60`. Weighted RRF is used to consolidate candidates; the resulting pool is then reranked using a query-type-specific scoring function.

## Data

The study uses the **AidData Processed Projects Database v2.0** as the underlying development-finance corpus:

https://www.aiddata.org/data/project-performance-database-ppd-version-2-0

The source dataset is publicly available from AidData and is **not redistributed in this repository**. Large generated artefacts such as processed CSV files, embeddings, FAISS indices, and intermediate chunk files are also intentionally excluded from version control.

The experimental pipeline used in the manuscript produced:

- 21,202 source rows;
- 18,841 validated projects;
- 39,069 semantic chunks;
- 5,084 evidence-level documents/vectors for the evidence FAISS index.

Semantic embeddings use `paraphrase-multilingual-MiniLM-L12-v2` with **384 dimensions**. The evidence index uses FAISS HNSW with `M = 32`, `efConstruction = 200`, and `efSearch = 64`.

## Evaluation protocol

The benchmark contains **20 governance and risk-analysis queries**. Each retrieval configuration was evaluated across **four independent runs** with caching disabled.

Three retrieval configurations were compared:

| Manuscript configuration | Evaluation mode |
|---|---|
| Text-only | `vector` |
| Graph-only | `graph` |
| Hybrid Graph–Text | `hybrid` |

Evaluation uses four RAGAS metrics:

- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall

For inferential analysis, scores are first averaged across the four runs for each benchmark query. The study then applies a repeated-measures **Friedman test** with **Kendall's W**. Where the omnibus test is significant, pairwise two-sided **Wilcoxon signed-rank tests** are applied with **Holm correction** at `alpha = 0.05`.

## Main results

Mean RAGAS performance across the 20-query benchmark and four independent runs:

| Retrieval mode | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|
| Text-only | 0.5039 ± 0.0037 | 0.4896 ± 0.0323 | 0.6946 ± 0.0037 | 0.3827 ± 0.0139 |
| Graph-only | 0.7266 ± 0.0277 | 0.7935 ± 0.0248 | 0.6858 ± 0.0059 | 0.2813 ± 0.0180 |
| **Hybrid** | **0.8016 ± 0.0067** | **0.7968 ± 0.0222** | **0.7309 ± 0.0110** | **0.5979 ± 0.0110** |

The strongest statistically supported advantage of the Hybrid configuration is **Context Recall / evidence coverage**. Hybrid significantly outperforms Text-only on Faithfulness, Answer Relevancy, and Context Recall, and significantly outperforms Graph-only on Context Recall. Hybrid versus Graph-only differences in Faithfulness and Answer Relevancy are not statistically significant.

The repository also contains descriptive analysis by query type for:

- temporal analysis;
- hybrid reasoning;
- risk synthesis;
- summary;
- consistency checking;
- risk extraction.

These query-type results are descriptive because several categories contain only a small number of unique benchmark queries.

## Shadow Judge ablation

The Shadow Judge was evaluated separately to distinguish verification effects from retrieval effects.

| Configuration | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Mean latency |
|---|---:|---:|---:|---:|---:|
| Hybrid + Shadow Judge | 0.8016 | 0.7968 | 0.7309 | 0.5979 | 9.57 s |
| Hybrid without Shadow Judge | 0.7967 | 0.7966 | 0.7283 | 0.6073 | 7.42 s |

The ablation did **not** show a statistically significant RAGAS improvement from the Shadow Judge. Retrieval-context Jaccard similarity was **1.0**, confirming retrieval invariance between the two Hybrid conditions. The Shadow Judge therefore functions primarily as a **verification and auditability layer**, rather than as a retrieval-performance enhancement.

Across 80 Hybrid query-runs, final verification outcomes were:

| Outcome | Count | Share |
|---|---:|---:|
| PASS | 69 | 86.25% |
| FAIL | 7 | 8.75% |
| ABSTAIN | 4 | 5.00% |

Passage-level quote validation retained 580 of 599 candidate quotations and rejected 19 (3.17%). Guardrail failure-attempt counts should not be interpreted as independent failed queries because a single query-run can trigger multiple refinement attempts.

## Repository structure

```text
.
├── agents/                         # Planner, retriever, analyst, reporter, cache, direct-answer logic
├── api_gateway/                    # FastAPI dependencies, routes, request/response schemas
├── cache_system/                   # Redis-based cache utilities
├── data_pipeline/                  # CSV loading, chunking, text preparation, embeddings, index construction
├── docs/                           # Interface screenshots and supporting documentation
├── evaluation/
│   ├── datasets/
│   │   └── final_governance_benchmark.json
│   ├── query_type_analysis/        # Query-level and query-type summary CSVs
│   ├── results/
│   │   ├── graph-only/
│   │   ├── hybrid/
│   │   ├── shadow_ablation/
│   │   └── text-only/
│   ├── analyze_query_type_performance.py
│   ├── run_ragas_eval.py
│   ├── statistical_retrieval_comparison.py
│   ├── summarize_guardrail_behaviour.py
│   ├── summarize_latency.py
│   ├── summarize_runs.py
│   └── summarize_shadow_latency.py
├── frontend/                       # Streamlit user interface
├── graph_pipeline/                 # Neo4j models, ingestion, retrieval, normalization, Cypher queries
├── observability/                  # Structured logging
├── orchestration/                  # LangGraph workflow, state, evaluator, experiment configuration
├── scripts/                        # Health checks, pipeline runners, FAISS rebuild utility
├── services/                       # Cache, graph, and vector services
├── tests/                          # Evaluation and integration utilities
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone git@github.com:simenstyve/Trustworthy-Hybrid-GraphRAG-with-RAGAS.git
cd Trustworthy-Hybrid-GraphRAG-with-RAGAS
```

Create and activate a Python environment:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a local `.env` file. At minimum, the runtime requires appropriate OpenAI and Neo4j credentials. A typical local configuration is:

```env
OPENAI_API_KEY=your_key_here
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password_here
NEO4J_URI=bolt://localhost:7687
```

Do not commit `.env` or any credentials.

## Docker

The repository includes Docker configuration for the API, Neo4j, Redis, and Streamlit interface:

```bash
docker compose up --build -d
```

On machines other than the original development environment, review any host-specific bind mounts in `docker-compose.yml` before starting the stack. The API, Neo4j Browser, RedisInsight, and Streamlit UI are exposed by the compose configuration.

## Rebuilding the data layer

The repository does not include the AidData source dataset or large generated retrieval artefacts. To rebuild the system:

1. Download the AidData Processed Projects Database v2.0 from the official provider.
2. Place the source data under a local `data/raw/` or processing location of your choice.
3. Use the modules in `data_pipeline/` to validate, normalize, chunk, and embed project evidence.
4. Build the Neo4j graph with `graph_pipeline/neo4j_ingester.py` once the processed project CSV and chunk JSON are available.
5. Build the evidence FAISS index after evidence embeddings and metadata have been generated.

The graph ingester accepts explicit processed-data paths, for example:

```bash
python -m graph_pipeline.neo4j_ingester \
  --csv-path data/processed/aiddata_processed_ppd.csv \
  --chunks-json data/processed/chunks.json \
  --clear
```

The FAISS rebuild utility expects the generated evidence embedding and metadata files under `data/processed/`:

```bash
python scripts/rebuild_faiss.py
```

## Running the RAGAS evaluation

The benchmark used in the manuscript is:

```text
evaluation/datasets/final_governance_benchmark.json
```

The evaluation runner supports `vector`, `graph`, and `hybrid` retrieval modes and can enable or disable the Guardrail.

Text-only:

```bash
python evaluation/run_ragas_eval.py \
  --dataset evaluation/datasets/final_governance_benchmark.json \
  --prefix text_only \
  --mode vector \
  --guardrail true
```

Graph-only:

```bash
python evaluation/run_ragas_eval.py \
  --dataset evaluation/datasets/final_governance_benchmark.json \
  --prefix graph_only \
  --mode graph \
  --guardrail true
```

Hybrid:

```bash
python evaluation/run_ragas_eval.py \
  --dataset evaluation/datasets/final_governance_benchmark.json \
  --prefix hybrid \
  --mode hybrid \
  --guardrail true
```

Shadow Judge ablation:

```bash
python evaluation/run_ragas_eval.py \
  --dataset evaluation/datasets/final_governance_benchmark.json \
  --prefix hybrid_no_shadow \
  --mode hybrid \
  --guardrail false
```

Evaluation outputs are written to the local `output/` directory by the runner. The repository already includes the experimental logs and score files used in the manuscript under `evaluation/results/`.

## Reproducing secondary analyses

The repository contains scripts for:

| Analysis | Script |
|---|---|
| Retrieval-mode statistical comparison | `evaluation/statistical_retrieval_comparison.py` |
| Query-type performance | `evaluation/analyze_query_type_performance.py` |
| Guardrail / verification behaviour | `evaluation/summarize_guardrail_behaviour.py` |
| Retrieval latency | `evaluation/summarize_latency.py` |
| Run-level summaries | `evaluation/summarize_runs.py` |
| Shadow Judge latency | `evaluation/summarize_shadow_latency.py` |

Some analysis scripts retain the local `output/` paths used during the experiments. If rerunning them from the archived `evaluation/results/` files, update those input paths or recreate the corresponding `output/` layout first. The precomputed manuscript-facing CSV outputs are included under `evaluation/query_type_analysis/` and `evaluation/results/`.

## Reproducibility notes

The manuscript evaluation used four independent runs per retrieval configuration with cache disabled. Large embeddings and generated indices are excluded from Git to keep the repository lightweight and to avoid redistributing derived copies of the source corpus. The Zenodo archive provides a persistent snapshot of the reproducibility package.

## Data and code availability

**GitHub**
https://github.com/simenstyve/Trustworthy-Hybrid-GraphRAG-with-RAGAS

**Zenodo**
https://zenodo.org/records/25422359

**AidData Processed Projects Database v2.0**
https://www.aiddata.org/data/project-performance-database-ppd-version-2-0

The underlying AidData dataset remains available from the original data provider and is not redistributed here.

## Citation

If you use this repository or the associated benchmark, please cite the accompanying manuscript once final bibliographic details are available. Until then, the work can be referenced as:

> Simen, S., Philbin, S. P., & Hunter, G. (2026). *Trustworthy Hybrid GraphRAG for Project Governance and Risk Analysis: A Development-Finance Case Study*. Manuscript submitted to *Knowledge-Based Systems*.

## Authors

**Styve Simen**
**Simon P. Philbin**
**Gordon Hunter**
Kingston University London

## Scope

This repository is an academic reproducibility package for the development-finance case study reported in the associated manuscript. It should not be interpreted as a production deployment benchmark or as evidence of generalization beyond the evaluated corpus and governance-query setting.
