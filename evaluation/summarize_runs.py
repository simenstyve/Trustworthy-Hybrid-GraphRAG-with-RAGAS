import pandas as pd
import numpy as np

files = [
    "output/run1_scores.csv",
    "output/run2_scores.csv",
    "output/run3_scores.csv",
    "output/run4_scores.csv",
]

metrics = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]

run_means = []

for f in files:
    df = pd.read_csv(f)

    row = {}
    for m in metrics:
        row[m] = df[m].mean()

    run_means.append(row)

runs_df = pd.DataFrame(run_means)

print("\n=== RUN-LEVEL MEANS ===")
print(runs_df)

print("\n=== MEAN ± SAMPLE SD ACROSS 4 RUNS ===")
for m in metrics:
    mean = runs_df[m].mean()
    sd = runs_df[m].std(ddof=1)

    print(f"{m:20s}: {mean:.4f} ± {sd:.4f}")