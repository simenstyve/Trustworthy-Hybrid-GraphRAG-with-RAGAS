# AidData AI Core (v2.0.0)

Hybrid RAG System (Vector + Graph) orchestrated by autonomous agents.

This is the complete technical documentation, step by step, to understand, maintain, and evolve your application.

---

## 🏗️ Global System Architecture

Your application is based on the concept of "Flow Engineering": instead of a simple AI call, the request goes through several specialized agents that collaborate via a shared state (`AgentState`).

```mermaid
graph TD
    subgraph User
        A[Client/API Request]
    end
    A -->|HTTP| B[API Gateway (FastAPI)]
    B -->|Orchestration| C[Orchestration (LangGraph)]
    C -->|Planning| D[Planner Agent]
    C -->|Retrieval| E[Retriever Agent]
    C -->|Analysis| F[Analyst Agent]
    C -->|Synthesis| G[Reporter Agent]
    C -->|Audit| H[Guardrail Agent (Shadow Judge)]
    E -->|Vector Search| I[FAISS (Vector DB)]
    E -->|Graph Reasoning| J[Neo4j (Graph DB)]
    subgraph Data Pipeline
        K[data/raw/]
        L[data_pipeline/]
        M[data/processed/]
        N[graph_pipeline/]
    end
    K --> L
    L --> M
    L --> N
    N --> J
    M --> I
    subgraph Observability
        O[Logger (JSON Logs)]
        P[Healthcheck]
    end
    B --> O
    B --> P
    C --> O
    C --> P
    H --> O
    H --> P
```

## 📂 Project Structure

```text
aiddata-ai-core/
│
├── api_gateway/                 # FastAPI entrypoint (routes, schemas, deps)
│   ├── routes/
|
│   ├── schemas/
│   └── dependencies/
│
├── orchestration/               # LangGraph orchestration layer
│   ├── graph_builder.py
│   ├── state.py
│   └── evaluator_node.py       # Guardrail / Shadow Judge
│
├── agents/                      # Multi-agent system
│   ├── planner/
│   ├── retriever/
│   ├── analyst/
│   └── reporter/
│
├── data_pipeline/               # RAG ingestion pipeline
│   ├── chunker.py
│   ├── embed_pipeline.py
│   ├── index_builder.py
│   ├── csv_loader.py
│   └── text_builder.py
│
├── graph_pipeline/              # Knowledge graph construction
│   ├── ingestion/
│   └── relationship_builder/
│
├── data/
│   ├── raw/                     # Source data (PDF, CSV, etc.)
│   └── processed/               # FAISS index, metadata, docstore
│
├── observability/               # Logging & monitoring
│   ├── logger.py
│   └── monitoring/
│
├── evaluation/                  # RAG evaluation (RAGAS, etc.)
│
├── scripts/
│   └── healthcheck.py           # System checks (API, Neo4j, Redis)
│
├── tests/                       # Unit & integration tests
│
├── docs/                        # Documentation
│   ├── architecture.md
│   ├── api-reference.md
│   └── deployment.md
│
├── docker-compose.yml
├── pyproject.toml
├── README.md
└── CLAUDE.md
```

## 🧩 Main Components

- API Gateway (`api_gateway/`): FastAPI, routes, dependencies, and schemas.
- Orchestration (`orchestration/`): `evaluator_node.py` (guardrail / shadow judge), `graph_builder.py`, `state.py`.
- Agents (`agents/`):
  - Planner: search strategy and planning.
  - Retriever: hybrid extraction (Neo4j + FAISS).
  - Analyst: critical evaluation, evidence checking.
  - Reporter: executive Markdown synthesis.
- Graph Pipeline (`graph_pipeline/`): Neo4j ingestion and relationship creation.

## ⛽ Data Pipeline (Fuel)

- `data/raw/`: raw sources (IDB documents, CSV, etc.).
- `data/processed/`: FAISS indexes, serialized docstore, metadata.
- `data_pipeline/`:
  - `chunker.py`: semantic document splitting.
  - `embed_pipeline.py`: vectorization (e.g., all-MiniLM-L6-v2).
  - `index_builder.py`: FAISS index construction.
  - `text_builder.py` / `csv_loader.py`: source text preparation.

Idempotency: the pipeline can be relaunched from `data/raw/` without creating duplicates.

## 📈 Observability & Security

- Structured logs (`observability/`): JSON outputs ready for CloudWatch / Datadog, including unique `request_id`.
- Healthchecks (`scripts/healthcheck.py`): Redis, Neo4j, API checks.
- Offline evaluations (`evaluation/`): RAGAS tools to measure faithfulness and relevance.

## 🚀 Quick Deployment (Docker)

1. Create a `.env` file and configure secrets (OpenAI, Neo4j, Redis, etc.).
2. Start the infrastructure:

```bash
# Build and start containers
docker-compose up --build -d

# Check system health
python scripts/healthcheck.py
```

Useful endpoints:

- API Gateway: http://localhost:8000/docs
- Neo4j Browser: http://localhost:7474
- Redis Insight: http://localhost:8001

## 🧐 Why is this architecture "production-ready"?

- Resilience: fallback strategy (if Neo4j is unavailable, FAISS takes over).
- Auditability: the Guardrail Agent (shadow judge) blocks unverifiable answers.
- Reproducibility: idempotent pipelines and index serialization.

## 🧪 Testing & Development

- Unit and integration tests are in `tests/`.
- For local development, check dependencies in `requirements.txt` and `pyproject.toml`.

## 📚 Documentation & Resources

- Architecture docs: `docs/architecture.md`
- API reference: `docs/api-reference.md`
- Ingestion pipeline: `docs/deployment.md` and `RAG - Ingestion Documentation.pdf`

---

## 📚 Step-by-step Technical Documentation

### 📂 Step 1: The Data Core (Neo4j & FAISS)

The system uses two types of "memory" to avoid hallucinations:

#### 1.1 Knowledge Graph (Neo4j)
- **Role**: Store structured facts (Ratings, Donors, Countries).
- **Strength**: Answer precise questions (e.g., "List projects", "Give me the average rating").
- **Key file**: `graph_pipeline/neo4j_retriever.py` (turns a question into a Cypher query to extract Project nodes and their properties).

#### 1.2 Vector Database (FAISS)
- **Role**: Store textual context (project descriptions, reform reports).
- **Strength**: Semantic similarity search.
- **Key file**: `agents/retriever.py` (via `search_faiss`, uses SentenceTransformer to turn text into vectors).

### 🧠 Step 2: Agent Orchestration (LangGraph)

The workflow is defined in `graph_builder.py`. Request flow:

#### 2.1 Cache Check Agent (`agents/cache.py`)
- Queries Redis before using the LLM.
- **Hit**: returns the cached answer.
- **Miss**: passes to the Planner.

#### 2.2 Planner Agent (`agents/planner.py`)
- Uses gpt-4o with structured output (Pydantic) to decide:
  - `use_graph`: Should Neo4j be queried?
  - `use_vector`: Should FAISS be queried?

#### 2.3 Retrieval Agent (`agents/retriever.py`)
- Executes Planner decisions.
- Local (Lazy Loading) Neo4j client initialization for robustness.
- Passes data to the next agent as structured objects.

#### 2.4 Risk Analyst Agent (`agents/analyst.py`)
- Takes raw Graph results and FAISS texts.
- Identifies gaps (unknowns).

#### 2.5 Guardrail Agent (`orchestration/evaluator_node.py`)
- Quality control: compares the final report with raw sources.
- Detects hallucinations (`unreliable_warning: true`).

### 🔄 Step 3: Data Flow (AgentState)

Everything is based on `orchestration/state.py`. The state is a dictionary that accumulates information:
- **Input**: query (e.g., "Kenya projects").
- **Planning**: adds `use_graph=True`.
- **Retrieval**: adds `retrieved_docs`.
- **Analysis**: adds `analysis` and `risk_score`.
- **Output**: `final_report`.

### 🛠️ Step 4: Maintenance & Debugging Guide

- **Add new data**:
  - Update the CSV in `data/raw/`.
  - Run the ingestion script for Neo4j (field `title`).
  - Run FAISS ingestion to create new embeddings.
- **Graph not responding?**
  - Check direct connection:
    ```bash
    docker exec -it aiddata_api python3 -m graph_pipeline.neo4j_retriever --country Kenya
    ```
  - If this works but not the API, check the Planner in the logs.
- **Why flush Redis (FLUSHALL)?**
  - Redis stores answers. If you change the code, flush the cache to avoid serving old answers.

### 🚀 Step 5: Future "Strong Production" Improvements

- **Streaming**: Update `main.py` to stream the answer word by word.
- **Multi-User**: Add a `session_id` in the state for per-user history.
- **Feedback Loop**: Allow users to give feedback to retrain the Guardrail.

---

## ❓ FAQ: Memory Management & Agent Scalability

**Q: How do you manage memory and scale the number of agents if traffic explodes?**

**Summary:**

- **Memory management (graph state):**
  - Clean agent state after use (don’t keep all docs in State).
  - Use external checkpoints (SqliteSaver/PostgresSaver) for persistence and recovery.
  - Limit conversation history to avoid exceeding LLM context window.

- **Agent scalability (horizontal scaling):**
  - Use a Worker/Queue pattern (e.g., Celery + Redis) to distribute load across workers.
  - Leverage async (await) for concurrency.
  - Use an orchestrator (Kubernetes) for auto-scaling.

- **Database scalability:**
  - Run Neo4j in cluster mode (Read Replicas) for large volumes.
  - Use Redis Cluster for semantic cache.
  - Implement per-user rate limiting to prevent abuse.

**Why is this approach "Strong Production Ready"?**

1. **Stateless Design**: API Gateway is stateless, memory is externalized, horizontal scaling without conflict.
2. **Spike Resilience**: Requests are queued, the system doesn’t crash under load.
3. **FinOps**: Auto-scaling adapts costs to real demand.

---

Congrats! You now have robust documentation for an equally robust application. 🥂

## 🖥️ User Interface (Dashboard)

The project includes a modern control interface built with **Streamlit**, allowing intuitive interaction with risk agents.

### Key UI Features:
* **Interactive Chat**: Ask natural language questions about development projects.
* **Performance Indicators**: Real-time visualization of risk score and response time.
* **Cache Diagnostics**: Visual indicator confirming if the answer comes from Redis semantic cache (Cache Hit).
* **Source Traceability**: Explicit list of databases queried (Neo4j or FAISS) for each analysis.

### 🚀 Launching the Interface
The interface is orchestrated via Docker. Once the system is up, access the dashboard at:
👉 **[http://localhost:8501](http://localhost:8501)**

### 📸 Workflow Overview

1. **Input**: The user asks a complex question about a country or donor.
2. **Reasoning**: The UI communicates with the FastAPI API orchestrating the agents.
3. **Output**: The report is displayed with clear Markdown formatting and technical metadata.

## 📊 Observability & Evaluation (LangSmith)

This project uses **LangSmith** for agent tracing, debugging, and performance evaluation (RAG Evaluation).

### Configuration
The following variables must be present in your `.env` file:
- `LANGCHAIN_TRACING_V2=true`
- `LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"`
- `LANGCHAIN_API_KEY="your_us_key"`
- `LANGCHAIN_PROJECT="AidData-GraphRAG-Production"`

### Evaluation Tests
To run an automated test suite and compare agent answers with a reference dataset:
```bash
docker exec -it aiddata_api python tests/eval_rag.py
```

## ⚙️ RAGAS Dependency Installation (Docker)

To make RAGAS work on my machine, I installed the following dependencies:

```bash
docker exec -it aiddata_api pip install --no-cache-dir \
  "langchain-core>=0.3.0,<0.4.0" \
  "langchain-community>=0.3.0,<0.4.0" \
  "datasets>=2.14.0" \
  "ragas>=0.1.7"
```
or

```bash
docker exec -it aiddata_api pip install --no-cache-dir \
  ragas==0.1.21 \
  datasets==2.19.2 \
  instructor==1.3.3
```

----

## With internal issue with my docker
## api issue:                         neo4j issue
docker compose rm -sf api          docker compose rm -sf neo4j
docker compose up -d api           docker compose up -d neo4j

## puis
docker compose ps
docker compose up -d api   ou    docker compose up -d

## verification
docker compose ps

## Test rapide
docker exec -it aiddata_api echo OK

-----

## pour le modele
docker exec -it aiddata_api \
  rm -rf /root/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2

## Et apres
docker exec -it aiddata_api \
  python evaluation/run_ragas_eval.py \
  --mode hybrid \
  --guardrail true \
  --prefix hybrid_with_shadow_judge
