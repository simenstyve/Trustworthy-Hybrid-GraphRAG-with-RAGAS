import pandas as pd
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

# ============================================================
# CONFIGURATION
# ============================================================

CONFIGS = {
    "Hybrid + Shadow Judge": [
        "output/run1_raw.csv",
        "output/run2_raw.csv",
        "output/run3_raw.csv",
        "output/run4_raw.csv",
    ],
    "Hybrid without Shadow Judge": [
        "output/no_shadow_run1_raw.csv",
        "output/no_shadow_run2_raw.csv",
        "output/no_shadow_run3_raw.csv",
        "output/no_shadow_run4_raw.csv",
    ],
}

METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]

ALPHA = 0.05


# ============================================================
# LOAD + AGGREGATE
# ============================================================

def load_config(files, config_name):
    """
    Load 4 runs and calculate one mean score per sample/query.
    """

    runs = []

    for run_idx, file in enumerate(files, start=1):
        df = pd.read_csv(file)

        required = {"sample_id", *METRICS}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{file}: missing required columns: {missing}"
            )

        df = df[["sample_id", *METRICS]].copy()

        # Ensure one row per sample
        if df["sample_id"].duplicated().any():
            duplicates = df.loc[
                df["sample_id"].duplicated(), "sample_id"
            ].tolist()
            raise ValueError(
                f"{file}: duplicate sample IDs: {duplicates}"
            )

        df["run"] = run_idx
        runs.append(df)

    combined = pd.concat(runs, ignore_index=True)

    # Number of observations per benchmark query
    counts = combined.groupby("sample_id")["run"].nunique()

    if not (counts == len(files)).all():
        bad = counts[counts != len(files)]
        raise ValueError(
            f"{config_name}: some samples do not have exactly "
            f"{len(files)} runs:\n{bad}"
        )

    # Average the four runs for each benchmark query
    query_means = (
        combined
        .groupby("sample_id")[METRICS]
        .mean()
        .sort_index()
    )

    return query_means


# ============================================================
# HOLM CORRECTION
# ============================================================

def holm_adjust(pvalues):
    """
    Holm step-down correction.
    Returns adjusted p-values in original order.
    """

    pvalues = np.asarray(pvalues, dtype=float)

    order = np.argsort(pvalues)
    sorted_p = pvalues[order]

    m = len(pvalues)

    adjusted_sorted = np.empty(m)

    running_max = 0.0

    for i, p in enumerate(sorted_p):
        adjusted = (m - i) * p
        running_max = max(running_max, adjusted)
        adjusted_sorted[i] = min(running_max, 1.0)

    adjusted = np.empty(m)

    for idx, original_idx in enumerate(order):
        adjusted[original_idx] = adjusted_sorted[idx]

    return adjusted


# ============================================================
# LOAD ALL CONFIGURATIONS
# ============================================================

data = {}

for config_name, files in CONFIGS.items():
    data[config_name] = load_config(files, config_name)

# Make sure all configurations contain exactly the same queries
sample_sets = {
    name: set(df.index)
    for name, df in data.items()
}

reference_samples = sample_sets["Hybrid"]

for name, sample_set in sample_sets.items():
    if sample_set != reference_samples:
        raise ValueError(
            f"Sample IDs differ between Hybrid and {name}"
        )

sample_ids = sorted(reference_samples)

print("=" * 70)
print("STATISTICAL RETRIEVAL-MODE COMPARISON")
print("=" * 70)

print(f"\nPaired benchmark queries: {len(sample_ids)}")
print("Samples:")
print(sample_ids)

print("\nEach query score = mean across 4 independent runs.")


# ============================================================
# DESCRIPTIVE QUERY-LEVEL MEANS
# ============================================================

print("\n" + "=" * 70)
print("QUERY-LEVEL MEANS ACROSS CONFIGURATIONS")
print("=" * 70)

for metric in METRICS:

    print(f"\n--- {metric.upper()} ---")

    for config_name in CONFIGS:

        values = data[config_name].loc[sample_ids, metric]

        print(
            f"{config_name:12s}: "
            f"mean={values.mean():.4f}, "
            f"SD={values.std(ddof=1):.4f}"
        )


# ============================================================
# FRIEDMAN + PAIRWISE WILCOXON
# ============================================================

all_results = []

comparisons = [
    ("Hybrid", "Text-only"),
    ("Hybrid", "Graph-only"),
    ("Graph-only", "Text-only"),
]

for metric in METRICS:

    print("\n" + "=" * 70)
    print(metric.upper())
    print("=" * 70)

    text = data["Text-only"].loc[sample_ids, metric].to_numpy()
    graph = data["Graph-only"].loc[sample_ids, metric].to_numpy()
    hybrid = data["Hybrid"].loc[sample_ids, metric].to_numpy()

    # --------------------------------------------------------
    # Friedman omnibus test
    # --------------------------------------------------------

    stat, p_friedman = friedmanchisquare(
        text,
        graph,
        hybrid,
    )

    # Kendall's W effect size for Friedman
    n = len(sample_ids)
    k = 3

    kendalls_w = stat / (n * (k - 1))

    print(
        f"\nFriedman χ²({k - 1}) = {stat:.4f}"
    )
    print(
        f"p = {p_friedman:.6f}"
    )
    print(
        f"Kendall's W = {kendalls_w:.4f}"
    )

    if p_friedman < ALPHA:
        print("Result: SIGNIFICANT overall difference")
    else:
        print("Result: no significant overall difference")

    # --------------------------------------------------------
    # Pairwise Wilcoxon tests
    # --------------------------------------------------------

    raw_ps = []
    pairwise_rows = []

    for a, b in comparisons:

        x = data[a].loc[sample_ids, metric].to_numpy()
        y = data[b].loc[sample_ids, metric].to_numpy()

        diff = x - y

        # Count exact zero differences
        nonzero = np.count_nonzero(diff)

        if nonzero == 0:
            w_stat = 0.0
            p_raw = 1.0
        else:
            result = wilcoxon(
                x,
                y,
                alternative="two-sided",
                zero_method="wilcox",
                method="auto",
            )

            w_stat = result.statistic
            p_raw = result.pvalue

        raw_ps.append(p_raw)

        pairwise_rows.append({
            "metric": metric,
            "comparison": f"{a} vs {b}",
            "mean_a": np.mean(x),
            "mean_b": np.mean(y),
            "mean_difference": np.mean(diff),
            "wilcoxon_W": w_stat,
            "p_raw": p_raw,
            "nonzero_pairs": nonzero,
        })

    adjusted_ps = holm_adjust(raw_ps)

    print("\nPairwise Wilcoxon signed-rank tests:")
    print("-" * 70)

    for row, p_holm in zip(pairwise_rows, adjusted_ps):

        row["p_holm"] = p_holm
        row["significant_holm"] = p_holm < ALPHA

        print(
            f"{row['comparison']:27s} "
            f"Δ={row['mean_difference']:+.4f} | "
            f"W={row['wilcoxon_W']:.4f} | "
            f"p={row['p_raw']:.6f} | "
            f"Holm p={p_holm:.6f} | "
            f"{'SIGNIFICANT' if p_holm < ALPHA else 'ns'}"
        )

        all_results.append(row)


# ============================================================
# EXPORT RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "output/shadow_latency_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)

print(
    f"\nPairwise statistical results saved to:\n{output_file}"
)