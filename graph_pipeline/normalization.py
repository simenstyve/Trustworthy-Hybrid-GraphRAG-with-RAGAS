# normalization.py

DONOR_CANONICAL_MAP = {
    "WB": "WB",
    "WORLD BANK": "WB",

    "ADB": "AsianDB",
    "ASIANDB": "AsianDB",
    "ASIAN DEVELOPMENT BANK": "AsianDB",

    "AFDB": "AfricanDB",
    "AFRICANDB": "AfricanDB",
    "AFRICAN DEVELOPMENT BANK": "AfricanDB",
}

DONOR_QUERY_EXPANSION = {
    "WB": ["WB", "World Bank"],
    "AsianDB": ["AsianDB", "ADB", "Asian Development Bank"],
    "AfricanDB": ["AfricanDB", "AFDB", "African Development Bank"],
}


SECTOR_CANONICAL_MAP = {

    "TRANSPORT & STORAGE":
        "Transport & Storage",

    "AGRICULTURE, FORESTRY AND FISHING":
        "Agriculture, Forestry, Fishing",
}


def normalize_donor(names):

    if not names:
        return []

    # support single string
    if isinstance(names, str):
        names = [names]

    normalized = []

    for name in names:

        if not name:
            continue

        upper = str(name).upper().strip()

        canonical = DONOR_CANONICAL_MAP.get(
            upper,
            upper,
        )

        normalized.append(canonical)

    # deduplicate
    return list(set(normalized))

def normalize_sector(name: str):

    if not name:
        return None

    upper = str(name).upper().strip()

    return SECTOR_CANONICAL_MAP.get(
        upper,
        name,
    )