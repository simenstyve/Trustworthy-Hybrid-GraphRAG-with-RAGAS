from pathlib import Path
import json
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

BENCHMARK_JSON = BASE_DIR / "datasets" / "ground_truth.json"

MODE_FILES = {
    "Text-only": [
        BASE_DIR / "results" / "text-only" / "vector-only score" / "text_only_run1_scores.csv",
        BASE_DIR / "results" / "text-only" / "vector-only score" / "text_only_run2_scores.csv",
        BASE_DIR / "results" / "text-only" / "vector-only score" / "text_only_run3_scores.csv",
        BASE_DIR / "results" / "text-only" / "vector-only score" / "text_only_run4_scores.csv",
    ],

    "Graph-only": [
        BASE_DIR / "results" / "graph-only" / "graph-only score" / "graph_only_run1_scores.csv",
        BASE_DIR / "results" / "graph-only" / "graph-only score" / "graph_only_run2_scores.csv",
        BASE_DIR / "results" / "graph-only" / "graph-only score" / "graph_only_run3_scores.csv",
        BASE_DIR.parent / "output" / "graph_only_run4_scores.csv",
    ],

    "Hybrid": [
        BASE_DIR / "results" / "hybrid" / "hybrid score" / "run1_scores.csv",
        BASE_DIR / "results" / "hybrid" / "hybrid score" / "run2_scores.csv",
        BASE_DIR / "results" / "hybrid" / "hybrid score" / "run3_scores.csv",
        BASE_DIR / "results" / "hybrid" / "hybrid score" / "run4_scores.csv",
    ],
}

OUTPUT_DIR = BASE_DIR / "query_type_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]

# Expected benchmark size
EXPECTED_QUERIES = 20
EXPECTED_RUNS = 4


# ============================================================
# HELPERS
# ============================================================

def normalize_id(value):
    """Normalize IDs such as S001."""
    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.upper().startswith("S"):
        number = value[1:]
        if number.isdigit():
            return f"S{int(number):03d}"

    if value.isdigit():
        return f"S{int(value):03d}"

    return value


def find_column(df, candidates):
    """Find first matching column, case-insensitive."""
    lookup = {str(c).lower().strip(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def canonicalize_metric_columns(df):
    """
    Rename common RAGAS column variants to canonical names.
    """
    aliases = {
        "faithfulness": [
            "faithfulness",
            "Faithfulness",
        ],
        "answer_relevancy": [
            "answer_relevancy",
            "answer_relevance",
            "Answer Relevancy",
            "AnswerRelevancy",
        ],
        "context_precision": [
            "context_precision",
            "Context Precision",
            "ContextPrecision",
        ],
        "context_recall": [
            "context_recall",
            "Context Recall",
            "ContextRecall",
        ],
    }

    rename_map = {}

    for canonical, candidates in aliases.items():
        found = find_column(df, candidates)

        if found is None:
            raise ValueError(
                f"Cannot find metric '{canonical}'.\n"
                f"Available columns: {list(df.columns)}"
            )

        rename_map[found] = canonical

    return df.rename(columns=rename_map)


# ============================================================
# BENCHMARK PARSING
# ============================================================

def recursively_find_benchmark_items(obj):
    """
    Recursively find dictionaries containing both:
      - query/sample identifier
      - query_type
    """

    found = []

    if isinstance(obj, dict):

        id_keys = [
            "sample_id",
            "query_id",
            "id",
            "sample",
        ]

        id_value = None

        for key in id_keys:
            if key in obj:
                id_value = obj[key]
                break

        query_type = (
            obj.get("query_type")
            or obj.get("type")
        )

        if id_value is not None and query_type is not None:
            found.append({
                "sample_id": normalize_id(id_value),
                "query_type": str(query_type).strip(),
            })

        for value in obj.values():
            found.extend(
                recursively_find_benchmark_items(value)
            )

    elif isinstance(obj, list):

        for item in obj:
            found.extend(
                recursively_find_benchmark_items(item)
            )

    return found


def load_benchmark_mapping(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = recursively_find_benchmark_items(data)

    mapping = pd.DataFrame(items)

    if mapping.empty:
        raise ValueError(
            "No benchmark items containing sample_id/query_type "
            "could be found."
        )

    mapping = (
        mapping
        .dropna()
        .drop_duplicates(subset=["sample_id"])
        .sort_values("sample_id")
        .reset_index(drop=True)
    )

    print("\n=== BENCHMARK QUERY TYPES ===")
    print(mapping["query_type"].value_counts())

    if len(mapping) != EXPECTED_QUERIES:
        print(
            f"\nWARNING: expected {EXPECTED_QUERIES} queries, "
            f"found {len(mapping)}."
        )

    return mapping


# ============================================================
# SCORE FILE LOADING
# ============================================================

def load_score_file(path, mode, run_number):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Missing file for {mode}, run {run_number}: {path}"
        )

    df = pd.read_csv(path)

    # --------------------------------------------
    # Identify query ID column
    # --------------------------------------------

    id_col = find_column(
        df,
        [
            "sample_id",
            "query_id",
            "id",
            "sample",
            "benchmark_id",
        ],
    )

    if id_col is None:
        raise ValueError(
            f"\nCannot identify query ID in {path}.\n"
            f"Available columns:\n{list(df.columns)}"
        )

    df = df.rename(columns={id_col: "sample_id"})

    df["sample_id"] = df["sample_id"].apply(normalize_id)

    # --------------------------------------------
    # Metrics
    # --------------------------------------------

    df = canonicalize_metric_columns(df)

    keep = ["sample_id"] + METRICS

    df = df[keep].copy()

    for metric in METRICS:
        df[metric] = pd.to_numeric(
            df[metric],
            errors="coerce",
        )

    if df["sample_id"].duplicated().any():
        duplicates = df.loc[
            df["sample_id"].duplicated(keep=False),
            "sample_id",
        ].tolist()

        raise ValueError(
            f"Duplicate query IDs in {path}: {duplicates}"
        )

    if len(df) != EXPECTED_QUERIES:
        print(
            f"WARNING: {path} contains {len(df)} rows "
            f"instead of {EXPECTED_QUERIES}."
        )

    df["mode"] = mode
    df["run"] = run_number

    return df


# ============================================================
# LOAD ALL RUNS
# ============================================================

benchmark = load_benchmark_mapping(BENCHMARK_JSON)

all_runs = []

for mode, files in MODE_FILES.items():

    if len(files) != EXPECTED_RUNS:
        raise ValueError(
            f"{mode} must contain exactly "
            f"{EXPECTED_RUNS} scored runs."
        )

    print(f"\n=== LOADING {mode} ===")

    for run_number, filepath in enumerate(files, start=1):

        df = load_score_file(
            filepath,
            mode=mode,
            run_number=run_number,
        )

        print(
            f"Run {run_number}: "
            f"{len(df)} queries loaded"
        )

        all_runs.append(df)


all_runs = pd.concat(
    all_runs,
    ignore_index=True,
)


# ============================================================
# VALIDATION
# ============================================================

print("\n=== VALIDATION ===")

expected_ids = set(benchmark["sample_id"])

for mode in MODE_FILES:

    subset = all_runs[
        all_runs["mode"] == mode
    ]

    runs = sorted(subset["run"].unique())

    if runs != list(range(1, EXPECTED_RUNS + 1)):
        raise ValueError(
            f"{mode}: expected runs 1-{EXPECTED_RUNS}, "
            f"found {runs}"
        )

    for run in runs:

        run_df = subset[
            subset["run"] == run
        ]

        run_ids = set(run_df["sample_id"])

        missing = expected_ids - run_ids
        extra = run_ids - expected_ids

        if missing or extra:

            print(
                f"\n{mode} run {run}: ID mismatch"
            )

            if missing:
                print("Missing:", sorted(missing))

            if extra:
                print("Extra:", sorted(extra))

            raise ValueError(
                "Benchmark/score-file query mismatch."
            )

print(
    "All modes contain four runs with matching "
    "benchmark query IDs."
)


# ============================================================
# ADD QUERY TYPE
# ============================================================

all_runs = all_runs.merge(
    benchmark,
    on="sample_id",
    how="left",
    validate="many_to_one",
)

if all_runs["query_type"].isna().any():

    missing = all_runs.loc[
        all_runs["query_type"].isna(),
        "sample_id",
    ].unique()

    raise ValueError(
        f"Missing query_type for: {missing}"
    )


# ============================================================
# STEP 1:
# MEAN ACROSS 4 RUNS FOR EACH INDIVIDUAL QUERY
# ============================================================

query_level = (
    all_runs
    .groupby(
        [
            "mode",
            "sample_id",
            "query_type",
        ],
        as_index=False,
    )[METRICS]
    .mean()
)


# Make sure every query actually had 4 runs
run_counts = (
    all_runs
    .groupby(
        ["mode", "sample_id"]
    )
    .size()
)

bad_counts = run_counts[
    run_counts != EXPECTED_RUNS
]

if not bad_counts.empty:
    raise ValueError(
        "Some query/mode combinations do not have "
        f"exactly {EXPECTED_RUNS} runs:\n{bad_counts}"
    )


# ============================================================
# STEP 2:
# AGGREGATE QUERY-LEVEL MEANS BY QUERY TYPE
# ============================================================

query_type_means = (
    query_level
    .groupby(
        [
            "query_type",
            "mode",
        ],
        as_index=False,
    )[METRICS]
    .mean()
)


# Number of UNIQUE benchmark queries per query type
n_queries = (
    benchmark
    .groupby("query_type")["sample_id"]
    .nunique()
    .rename("n_queries")
    .reset_index()
)

query_type_means = query_type_means.merge(
    n_queries,
    on="query_type",
    how="left",
)


# ============================================================
# SD ACROSS UNIQUE QUERY-LEVEL MEANS
# descriptive only
# ============================================================

query_type_sd = (
    query_level
    .groupby(
        [
            "query_type",
            "mode",
        ]
    )[METRICS]
    .std()
    .reset_index()
)

query_type_sd = query_type_sd.rename(
    columns={
        metric: f"{metric}_sd"
        for metric in METRICS
    }
)

summary = query_type_means.merge(
    query_type_sd,
    on=["query_type", "mode"],
    how="left",
)


# ============================================================
# MANUSCRIPT-FRIENDLY TABLE: MEAN ONLY
# ============================================================

pretty_names = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
}

paper_table = query_type_means.copy()

paper_table = paper_table[
    [
        "query_type",
        "n_queries",
        "mode",
        *METRICS,
    ]
]

paper_table = paper_table.rename(
    columns={
        "query_type": "Query type",
        "n_queries": "n",
        "mode": "Retrieval mode",
        **pretty_names,
    }
)

for col in pretty_names.values():
    paper_table[col] = paper_table[col].round(4)


# ============================================================
# MEAN ± SD TABLE
# ============================================================

formatted_rows = []

for _, row in summary.iterrows():

    result = {
        "Query type": row["query_type"],
        "n": int(row["n_queries"]),
        "Retrieval mode": row["mode"],
    }

    for metric in METRICS:

        mean = row[metric]
        sd = row[f"{metric}_sd"]

        if pd.isna(sd):
            # Happens for n=1, e.g. risk_extraction
            value = f"{mean:.4f}"
        else:
            value = f"{mean:.4f} ± {sd:.4f}"

        result[pretty_names[metric]] = value

    formatted_rows.append(result)

paper_table_mean_sd = pd.DataFrame(
    formatted_rows
)


# ============================================================
# OPTIONAL: HYBRID DELTAS
# ============================================================

wide = query_type_means.pivot(
    index="query_type",
    columns="mode",
    values=METRICS,
)

delta_rows = []

for query_type in wide.index:

    n = int(
        n_queries.loc[
            n_queries["query_type"] == query_type,
            "n_queries",
        ].iloc[0]
    )

    row = {
        "query_type": query_type,
        "n_queries": n,
    }

    for metric in METRICS:

        if (
            (metric, "Hybrid") in wide.columns
            and (metric, "Text-only") in wide.columns
        ):
            row[
                f"{metric}_hybrid_minus_text"
            ] = (
                wide.loc[
                    query_type,
                    (metric, "Hybrid")
                ]
                -
                wide.loc[
                    query_type,
                    (metric, "Text-only")
                ]
            )

        if (
            (metric, "Hybrid") in wide.columns
            and (metric, "Graph-only") in wide.columns
        ):
            row[
                f"{metric}_hybrid_minus_graph"
            ] = (
                wide.loc[
                    query_type,
                    (metric, "Hybrid")
                ]
                -
                wide.loc[
                    query_type,
                    (metric, "Graph-only")
                ]
            )

    delta_rows.append(row)

deltas = pd.DataFrame(delta_rows)


# ============================================================
# SAVE OUTPUTS
# ============================================================

all_runs.to_csv(
    OUTPUT_DIR / "all_runs_with_query_types.csv",
    index=False,
)

query_level.to_csv(
    OUTPUT_DIR / "query_level_four_run_means.csv",
    index=False,
)

summary.to_csv(
    OUTPUT_DIR / "query_type_descriptive_statistics.csv",
    index=False,
)

paper_table.to_csv(
    OUTPUT_DIR / "query_type_paper_table_means.csv",
    index=False,
)

paper_table_mean_sd.to_csv(
    OUTPUT_DIR / "query_type_paper_table_mean_sd.csv",
    index=False,
)

deltas.to_csv(
    OUTPUT_DIR / "query_type_hybrid_deltas.csv",
    index=False,
)


# ============================================================
# DISPLAY
# ============================================================

print("\n")
print("=" * 100)
print("QUERY-TYPE PERFORMANCE — MEANS")
print("=" * 100)

print(
    paper_table.to_string(index=False)
)

print("\n")
print("=" * 100)
print("QUERY-TYPE PERFORMANCE — MEAN ± SD")
print("=" * 100)

print(
    paper_table_mean_sd.to_string(index=False)
)

print("\n")
print("=" * 100)
print("HYBRID DELTAS")
print("=" * 100)

print(
    deltas.round(4).to_string(index=False)
)

print(
    f"\nOutputs written to: {OUTPUT_DIR.resolve()}"
)