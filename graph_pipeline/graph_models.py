from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Optional
import math


def _is_null_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in {"", "nan", "none", "null"}:
        return True
    return False


def clean_str(value: Any) -> Optional[str]:
    if _is_null_like(value):
        return None
    value = str(value).strip()
    return value or None


def clean_float(value: Any) -> Optional[float]:
    if _is_null_like(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def clean_int(value: Any) -> Optional[int]:
    if _is_null_like(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def normalize_name(value: Any) -> Optional[str]:
    v = clean_str(value)
    if not v:
        return None
    return " ".join(v.split())


def normalize_upper_name(value: Any) -> Optional[str]:
    v = normalize_name(value)
    return v.upper() if v else None


def normalize_title_case_name(value: Any) -> Optional[str]:
    v = normalize_name(value)
    return v.title() if v else None


@dataclass(slots=True)
class ProjectNode:
    project_id: str
    title: Optional[str] = None
    donor: Optional[str] = None
    country: Optional[str] = None
    sector: Optional[str] = None
    status: Optional[str] = None
    eval_year: Optional[int] = None
    start_year: Optional[int] = None
    usd_commitment: Optional[float] = None
    rating: Optional[float] = None
    chunk_count: Optional[int] = None
    source_row_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChunkNode:
    chunk_id: str
    project_id: str
    text: str
    chunk_index: Optional[int] = None
    donor: Optional[str] = None
    country: Optional[str] = None
    sector: Optional[str] = None
    source_doc: Optional[str] = None
    section_title: Optional[str] = None
    page_num: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pick_first(row: dict[str, Any], candidates: list[str]) -> Any:
    for key in candidates:
        if key in row and not _is_null_like(row.get(key)):
            return row.get(key)
    return None


def normalize_project_id(raw_project_id: Any) -> str:
    project_id = str(raw_project_id).strip()
    try:
        if project_id.replace(".", "", 1).isdigit():
            project_id = str(int(float(project_id)))
    except Exception:
        pass
    return project_id


def build_project_record(row: dict[str, Any]) -> ProjectNode:
    raw_project_id = pick_first(row, ["project_id", "projectid", "id", "project_code", "project_uid"])
    if _is_null_like(raw_project_id):
        raise ValueError("No usable project_id key found.")

    project_id = normalize_project_id(raw_project_id)
    title = clean_str(pick_first(row, ["project_title", "title", "project_name", "description_short"]))
    if not title:
        title = f"Project {project_id}"

    donor = normalize_upper_name(pick_first(row, ["donor", "donor_name", "donors"]))
    country = normalize_title_case_name(pick_first(row, ["country", "country_name", "recipient_country"]))
    sector = normalize_title_case_name(pick_first(row, ["sector", "sector_name", "theme_sector"]))
    status = normalize_name(pick_first(row, ["status", "project_status"]))

    eval_year = clean_int(pick_first(row, ["eval_year", "evaluation_year", "year_evaluated", "ies_year"]))
    start_year = clean_int(pick_first(row, ["start_year", "startyear", "started", "str_year"]))

    usd_commitment = clean_float(
        pick_first(row, ["usd_commitment", "commitment_amount", "amount_usd", "total_commitment"])
    )
    rating = clean_float(pick_first(row, ["rating", "score"]))
    chunk_count = clean_int(pick_first(row, ["chunk_count"]))
    source_row_id = clean_str(pick_first(row, ["source_row_id", "row_id"]))

    return ProjectNode(
        project_id=project_id,
        title=title,
        donor=donor,
        country=country,
        sector=sector,
        status=status,
        eval_year=eval_year,
        start_year=start_year,
        usd_commitment=usd_commitment,
        rating=rating,
        chunk_count=chunk_count,
        source_row_id=source_row_id,
    )


def build_chunk_record(metadata: dict[str, Any], text: str, default_chunk_index: Optional[int] = None) -> ChunkNode:
    raw_project_id = pick_first(metadata, ["project_id", "projectid", "id", "project_code", "project_uid"])
    if _is_null_like(raw_project_id):
        raise ValueError("Cannot build chunk without project_id.")

    project_id = normalize_project_id(raw_project_id)
    chunk_index = clean_int(pick_first(metadata, ["chunk_index", "chunk_id_num", "index"]))
    if chunk_index is None:
        chunk_index = default_chunk_index

    chunk_id = clean_str(pick_first(metadata, ["chunk_id"]))
    if chunk_id is None:
        chunk_id = f"{project_id}::chunk::{chunk_index if chunk_index is not None else 0}"

    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError(f"Chunk text is empty for project_id={project_id}")

    donor = normalize_upper_name(pick_first(metadata, ["donor", "donor_name", "donors"]))
    country = normalize_title_case_name(pick_first(metadata, ["country", "country_name", "recipient_country"]))
    sector = normalize_title_case_name(pick_first(metadata, ["sector", "sector_name", "theme_sector"]))
    source_doc = clean_str(pick_first(metadata, ["source_doc", "document_name", "file_name", "source_file"]))
    section_title = clean_str(pick_first(metadata, ["section_title", "section", "heading"]))
    page_num = clean_int(pick_first(metadata, ["page_num", "page", "page_number"]))

    return ChunkNode(
        chunk_id=chunk_id,
        project_id=project_id,
        text=clean_text,
        chunk_index=chunk_index,
        donor=donor,
        country=country,
        sector=sector,
        source_doc=source_doc,
        section_title=section_title,
        page_num=page_num,
    )