
from __future__ import annotations

from typing import Dict, List
from observability.logger import setup_custom_logger

logger = setup_custom_logger("EntityCatalog")

ENTITY_CATALOG: Dict[str, List[str]] = {
    "countries": [],
    "sectors": [],
    "donors": [],
}

def load_entity_catalogs(retriever) -> Dict[str, List[str]]:
    """
    Load all entity catalogs once from Neo4j.
    """

    global ENTITY_CATALOG

    try:
        ENTITY_CATALOG = {
            "countries": retriever.list_countries(),
            "sectors": retriever.list_sectors(),
            "donors": retriever.list_donors(),
        }

        logger.info(
            "Entity catalogs loaded | "
            f"countries={len(ENTITY_CATALOG['countries'])} "
            f"sectors={len(ENTITY_CATALOG['sectors'])} "
            f"donors={len(ENTITY_CATALOG['donors'])} "
        )

    except Exception as e:
        logger.error(f"Failed loading entity catalogs: {e}")

    return ENTITY_CATALOG

def get_entity_catalogs() -> Dict[str, List[str]]:
    return ENTITY_CATALOG