import os
import uuid
import pickle
import faiss
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sentence_transformers import SentenceTransformer
from api_gateway.dependencies import get_neo4j, get_redis

router = APIRouter()
model = SentenceTransformer("all-MiniLM-L6-v2")

# Paths for persistent storage
DOCSTORE_PATH = "data/processed/docstore.pkl"
INDEX_PATH = "data/processed/faiss_index.bin"


@router.post("/document", tags=["Data Pipeline"])
async def ingest_project_document(
    project_name: str,
    file: UploadFile = File(...),
    driver = Depends(get_neo4j),
    r = Depends(get_redis)
):
    """
    Refines raw project artifacts into the Hybrid RAG layer.
    Synchronizes FAISS (Vector) and Neo4j (Graph) for downstream agents.
    """
    try:
        # 1. Read file once and generate a unique ID
        content = await file.read()
        text_data = content.decode("utf-8")
        project_id = str(uuid.uuid4())[:8]

        if not text_data.strip():
            raise ValueError("The uploaded file is empty.")

        # 2. Vector Processing (FAISS)
        # Generate embedding for the full document content
        embedding = model.encode([text_data]).astype('float32')

        # Load or initialize the FAISS index and docstore
        if os.path.exists(INDEX_PATH) and os.path.exists(DOCSTORE_PATH):
            index = faiss.read_index(INDEX_PATH)
            with open(DOCSTORE_PATH, "rb") as f:
                docstore = pickle.load(f)
        else:
            # all-MiniLM-L6-v2 uses 384 dimensions
            index = faiss.IndexFlatL2(384)
            docstore = []

        # Update and save the vector state
        index.add(embedding)
        docstore.append({
            "text": text_data,
            "metadata": {"project_id": project_id, "name": project_name}
        })

        faiss.write_index(index, INDEX_PATH)
        with open(DOCSTORE_PATH, "wb") as f:
            pickle.dump(docstore, f)

        # 3. Knowledge Graph Update (Neo4j)
        # We ensure the project exists as a node for relational queries
        with driver.session() as session:
            session.run(
                """
                MERGE (p:Project {id: $pid})
                SET p.name = $name, p.ingested_at = timestamp()
                """,
                pid=project_id, name=project_name
            )

        return {
            "status": "success",
            "project_id": project_id,
            "filename": file.filename,
            "message": "Hybrid RAG layers updated successfully"
        }

    except Exception as e:
        # Using structured logging here would be the next step
        raise HTTPException(status_code=500, detail=f"Ingestion Error: {str(e)}")