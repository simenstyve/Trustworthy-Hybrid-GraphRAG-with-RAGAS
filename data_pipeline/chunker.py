from __future__ import annotations
from typing import Any
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ProjectChunker:
    """
    Chunk project documents into semantically coherent chunks
    for embeddings, FAISS retrieval, and hybrid RAG.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ):

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "; ",
                ", ",
                " ",
                ""
            ],
        )

    # =========================================================
    # INTERNAL HELPERS
    # =========================================================

    def _clean_metadata(
        self,
        metadata: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Normalize metadata fields for consistency.
        """

        return {
            "project_id": str(metadata.get("project_id", "")).strip(),

            "project_title": str(
                metadata.get("project_title", metadata.get("title", ""))
            ).strip(),

            "donor": str(metadata.get("donor", "")).strip(),

            "country": str(metadata.get("country", "")).strip(),

            "sector": str(metadata.get("sector", "")).strip(),

            "rating": metadata.get("rating"),

            # TEMPORAL METADATA
            "start_year": metadata.get("start_year"),
            "eval_year": metadata.get("eval_year"),
        }

    def _chunk_text(
        self,
        text: str,
        metadata: dict[str, Any],
    ) -> tuple[list[str], list[dict]]:
        """
        Shared chunking logic.
        """

        all_chunks: list[str] = []
        all_metadata: list[dict] = []

        text = str(text).strip()

        if not text:
            return [], []

        chunks = self.text_splitter.split_text(text)

        cleaned_meta = self._clean_metadata(metadata)

        for i, chunk in enumerate(chunks):

            chunk_meta = {
                **cleaned_meta,

                "chunk_index": i,

                "total_chunks": len(chunks),
            }

            all_chunks.append(chunk)

            all_metadata.append(chunk_meta)

        return all_chunks, all_metadata

    # =========================================================
    # DOCUMENT CHUNKING (RECOMMENDED)
    # =========================================================

    def chunk_documents(
        self,
        docs: list,
    ) -> tuple[list[str], list[dict]]:
        """
        Chunk structured LangChain Document objects.

        This is the preferred method because the documents
        already contain semantically structured text from
        ProjectTextBuilder.
        """

        all_chunks: list[str] = []
        metadata: list[dict] = []

        for doc in docs:

            text = str(doc.page_content)

            doc_meta = dict(doc.metadata)

            chunks, metas = self._chunk_text(
                text=text,
                metadata=doc_meta,
            )

            all_chunks.extend(chunks)

            metadata.extend(metas)

        return all_chunks, metadata

    # =========================================================
    # DATAFRAME CHUNKING (LEGACY / FALLBACK)
    # =========================================================

    def chunk_dataframe(
        self,
        df: pd.DataFrame,
    ) -> tuple[list[str], list[dict]]:
        """
        Chunk directly from dataframe rows.

        Less semantically rich than chunk_documents().
        Prefer chunk_documents() whenever possible.
        """

        all_chunks: list[str] = []
        metadata: list[dict] = []

        for _, row in df.iterrows():

            text = str(
                row.get("full_text", "")
            )

            project_title = (
                row.get("project_title")
                or row.get("title")
                or f"Project {row.get('project_id')}"
            )

            row_meta = {
                "project_id": row.get("project_id"),
                "project_title": project_title,
                "donor": row.get("donor"),
                "country": row.get("country"),
                "sector": row.get("sector"),
                "rating": row.get("rating"),
                "start_year": row.get("startyear"),
                "eval_year": row.get("evalyear"),
            }

            chunks, metas = self._chunk_text(
                text=text,
                metadata=row_meta,
            )

            all_chunks.extend(chunks)

            metadata.extend(metas)

        return all_chunks, metadata
