# OBJECTIF :
# Ce module transforme chaque ligne du dataframe en un document texte structuré
# et standardisé, prêt pour le chunking, l'embedding et la recherche RAG.
# Il sépare la construction du contenu métier de l'indexation vectorielle,
# afin de garder une architecture modulaire, claire et maintenable.

# data_pipeline/text_builder.py
#from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd
from tqdm import tqdm


@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


def _safe(row: pd.Series, col: str, default: str = "N/A") -> str:
    val = row.get(col)
    if val is None:
        return default
    if isinstance(val, float) and pd.isna(val):
        return default
    val = str(val).strip()
    return val if val and val.lower() != "nan" else default


class ProjectTextBuilder:
    """Construit un document texte riche pour chaque projet."""

    TEMPLATE = """\
Project: {project_title}
Donor: {donor}
Country: {country}
Region: {region}
Sector: {sector}
Start year: {start_year}
Evaluation year: {eval_year}
Rating: {rating}

Description:
{description}

Summary:
{summary}
"""

    def build_document(self, row: pd.Series) -> Document:
        text = self.TEMPLATE.format(
            project_title=_safe(row, "project_title"),
            donor=_safe(row, "donor"),
            country=_safe(row, "country"),
            region=_safe(row, "region"),
            sector=_safe(row, "sector"),
            start_year=_safe(row, "start_year"),
            eval_year=_safe(row, "eval_year"),
            rating=_safe(row, "rating"),
            description=_safe(row, "description", ""),
            summary=_safe(row, "summary", "")
        ).strip()

        metadata = {
            "project_id": row.get("project_id"),
            "project_title": row.get("project_title"),
            "donor": row.get("donor"),
            "country": row.get("country"),
            "sector": row.get("sector"),

            "rating": row.get("rating"),

            # TEMPORAL METADATA
            "start_year": row.get("start_year"),
            "eval_year": row.get("eval_year"),
        }

        return Document(page_content=text, metadata=metadata)

    def build_all(self, df: pd.DataFrame, show_progress: bool = True) -> list[Document]:
        docs: list[Document] = []
        iterator = tqdm(df.iterrows(), total=len(df), desc="Construction des documents") if show_progress else df.iterrows()

        for _, row in iterator:
            docs.append(self.build_document(row))

        return docs
