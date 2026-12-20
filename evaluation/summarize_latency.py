import pandas as pd

CONFIGS = {
    "Text-only": [
        "output/text_only_run1_raw.csv",
        "output/text_only_run2_raw.csv",
        "output/text_only_run3_raw.csv",
        "output/text_only_run4_raw.csv",
    ],
    "Graph-only": [
        "output/graph_only_run1_raw.csv",
        "output/graph_only_run2_raw.csv",
        "output/graph_only_run3_raw.csv",
        "output/graph_only_run4_raw.csv",
    ],
    "Hybrid": [
        "output/run1_raw.csv",
        "output/run2_raw.csv",
        "output/run3_raw.csv",
        "output/run4_raw.csv",
    ],
}

results = []

for config_name, files in CONFIGS.items():
    all_runs = []

    for run_idx, file in enumerate(files, start=1):
        df = pd.read_csv(file)

        if "duration_sec" not in df.columns:
            raise ValueError(
                f"{file}: colonne 'duration_sec' absente"
            )

        if "error" in df.columns:
            df = df[
                df["error"].fillna("").astype(str).str.strip() == ""
            ].copy()

        df["duration_sec"] = pd.to_numeric(
            df["duration_sec"],
            errors="coerce"
        )

        df = df.dropna(subset=["duration_sec"])

        if len(df) != 20:
            print(
                f"WARNING: {file} contains "
                f"{len(df)} valid duration values instead of 20"
            )

        run_mean = df["duration_sec"].mean()

        print(
            f"{config_name:12s} | run {run_idx} | "
            f"n={len(df):2d} | mean={run_mean:.3f}s"
        )

        temp = df[["sample_id", "duration_sec"]].copy()
        temp["run"] = run_idx
        all_runs.append(temp)

    combined = pd.concat(all_runs, ignore_index=True)

    query_means = (
        combined
        .groupby("sample_id")["duration_sec"]
        .mean()
        .sort_index()
    )

    results.append({
        "configuration": config_name,
        "mean_seconds_per_query": query_means.mean(),
        "sd_seconds_per_query": query_means.std(ddof=1),
        "median_seconds_per_query": query_means.median(),
        "n_queries": len(query_means),
    })

results_df = pd.DataFrame(results)

print("\n" + "=" * 75)
print("OPERATIONAL EFFICIENCY — QUERY-LEVEL MEANS ACROSS 4 RUNS")
print("=" * 75)

for _, row in results_df.iterrows():
    print(
        f"{row['configuration']:12s}: "
        f"{row['mean_seconds_per_query']:.2f} ± "
        f"{row['sd_seconds_per_query']:.2f} s/query "
        f"(median={row['median_seconds_per_query']:.2f}s, "
        f"n={int(row['n_queries'])})"
    )

results_df.to_csv(
    "output/retrieval_mode_latency_summary.csv",
    index=False
)

print(
    "\nSaved to: "
    "output/retrieval_mode_latency_summary.csv"
)