#!/usr/bin/env python3
"""
Summarize Shadow Judge / Guardrail behavior from existing evaluation logs.

Run from the project root, e.g.:
    python evaluation/summarize_guardrail_behavior.py

Expected default locations:
    logs/run_with_shadow_1.log ... logs/run_with_shadow_4.log
    evaluation/datasets/ground_truth.json

Outputs:
    output/guardrail_query_run_summary.csv
    output/guardrail_query_stability.csv
    output/guardrail_failure_reasons.csv
    output/guardrail_summary.md

No API calls are made.
"""

from pathlib import Path
import argparse
import csv
import json
import re
from collections import Counter, defaultdict

Q_HEADER = re.compile(
    r"=+\n🔹 Q(\d+)/20 \[HYBRID\] (.*?)\n=+",
    re.S,
)

PASS_RE = re.compile(r"PASS \(Score:\s*([0-9.]+)\)")
FAIL_RE = re.compile(r"FAIL \(Score:\s*([0-9.]+)\):\s*(.*?)(?:\"[,}]|$)")
QUOTE_RE = re.compile(r"Quote validation kept=(\d+) rejected=(\d+)")

def normalize_space(s):
    return " ".join((s or "").split())

def load_ground_truth(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def split_query_blocks(text):
    matches = list(Q_HEADER.finditer(text))
    blocks = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        blocks.append(
            {
                "qnum": int(m.group(1)),
                "question_in_log": normalize_space(m.group(2)),
                "body": text[start:end],
            }
        )
    return blocks

def classify_failure(reason):
    r = (reason or "").lower()

    if "rating" in r or "highly rated" in r or "high rating" in r:
        return "missing_or_incomplete_rating_constraint"

    if any(k in r for k in [
        "country", "sector", "donor", "evaluation year",
        "metadata", "constraint", "required by the query"
    ]):
        return "metadata_or_query_constraint"

    if any(k in r for k in [
        "not aligned", "irrelevant", "does not explicitly mention",
        "unsupported", "not supported"
    ]):
        return "evidence_alignment_or_relevance"

    if any(k in r for k in [
        "incomplete coverage", "does not fully meet",
        "fails to mention", "missing"
    ]):
        return "incomplete_coverage"

    return "other"

def parse_one_log(path, run_number, ground_truth):
    text = path.read_text(encoding="utf-8", errors="ignore")
    blocks = split_query_blocks(text)
    rows = []
    failure_rows = []

    gt_by_position = {i + 1: item for i, item in enumerate(ground_truth)}

    for block in blocks:
        qnum = block["qnum"]
        body = block["body"]
        gt = gt_by_position.get(qnum, {})

        sample_id = gt.get("sample_id", f"Q{qnum:02d}")
        query_type = gt.get("query_type", "")
        question = gt.get("question", block["question_in_log"])

        pass_scores = []
        fail_scores = []
        fail_reasons = []
        quote_events = []

        for line in body.splitlines():
            if "GuardrailAgent" in line and "PASS (Score:" in line:
                m = PASS_RE.search(line)
                if m:
                    pass_scores.append(float(m.group(1)))

            if "GuardrailAgent" in line and "FAIL (Score:" in line:
                m = FAIL_RE.search(line)
                if m:
                    score = float(m.group(1))
                    reason = m.group(2).strip()
                    fail_scores.append(score)
                    fail_reasons.append(reason)
                    failure_rows.append(
                        {
                            "run": run_number,
                            "qnum": qnum,
                            "sample_id": sample_id,
                            "query_type": query_type,
                            "failure_score": score,
                            "failure_category": classify_failure(reason),
                            "failure_reason": reason,
                        }
                    )

            if "Quote validation kept=" in line:
                m = QUOTE_RE.search(line)
                if m:
                    quote_events.append((int(m.group(1)), int(m.group(2))))

        retrieval_failure = "Retrieval failure detected" in body

        # Final outcome = last Guardrail PASS/FAIL or retrieval-failure event in the block.
        ordered_events = []
        for m in re.finditer(
            r"PASS \(Score:\s*([0-9.]+)\)|"
            r"FAIL \(Score:\s*([0-9.]+)\)|"
            r"Retrieval failure detected",
            body,
        ):
            if m.group(1):
                outcome = "PASS"
                score = float(m.group(1))
            elif m.group(2):
                outcome = "FAIL"
                score = float(m.group(2))
            else:
                outcome = "ABSTAIN"
                score = None
            ordered_events.append((m.start(), outcome, score))

        final_outcome = ordered_events[-1][1] if ordered_events else "NONE"
        final_score = ordered_events[-1][2] if ordered_events else None

        rows.append(
            {
                "run": run_number,
                "qnum": qnum,
                "sample_id": sample_id,
                "query_type": query_type,
                "question": question,
                "final_outcome": final_outcome,
                "final_guardrail_score": final_score,
                "pass_attempts": len(pass_scores),
                "fail_attempts": len(fail_scores),
                "guardrail_attempts": len(pass_scores) + len(fail_scores),
                "retrieval_failure": int(retrieval_failure),
                "quote_kept": sum(k for k, _ in quote_events),
                "quote_rejected": sum(r for _, r in quote_events),
                "quote_validation_events": len(quote_events),
                "failure_reasons": " || ".join(fail_reasons),
            }
        )

    return rows, failure_rows

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument(
        "--ground-truth",
        default="evaluation/datasets/ground_truth.json",
    )
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    output_dir = Path(args.output_dir)
    gt_path = Path(args.ground_truth)

    log_files = sorted(logs_dir.glob("run_with_shadow_*.log"))
    if not log_files:
        raise SystemExit(
            f"No run_with_shadow_*.log files found in {logs_dir.resolve()}"
        )

    ground_truth = load_ground_truth(gt_path)

    all_rows = []
    all_failure_rows = []

    for run_number, log_path in enumerate(log_files, start=1):
        rows, failure_rows = parse_one_log(
            log_path, run_number, ground_truth
        )
        all_rows.extend(rows)
        all_failure_rows.extend(failure_rows)

    # ---------- Query-run output ----------
    query_run_fields = [
        "run", "qnum", "sample_id", "query_type", "question",
        "final_outcome", "final_guardrail_score",
        "pass_attempts", "fail_attempts", "guardrail_attempts",
        "retrieval_failure", "quote_kept", "quote_rejected",
        "quote_validation_events", "failure_reasons",
    ]
    write_csv(
        output_dir / "guardrail_query_run_summary.csv",
        all_rows,
        query_run_fields,
    )

    # ---------- Failure-reason output ----------
    failure_fields = [
        "run", "qnum", "sample_id", "query_type",
        "failure_score", "failure_category", "failure_reason",
    ]
    write_csv(
        output_dir / "guardrail_failure_reasons.csv",
        all_failure_rows,
        failure_fields,
    )

    # ---------- Stability by sample ----------
    grouped = defaultdict(list)
    for row in all_rows:
        grouped[row["sample_id"]].append(row)

    stability_rows = []
    for sample_id, rows in sorted(
        grouped.items(), key=lambda kv: min(r["qnum"] for r in kv[1])
    ):
        counts = Counter(r["final_outcome"] for r in rows)
        stability_rows.append(
            {
                "qnum": rows[0]["qnum"],
                "sample_id": sample_id,
                "query_type": rows[0]["query_type"],
                "runs": len(rows),
                "pass_runs": counts["PASS"],
                "fail_runs": counts["FAIL"],
                "abstain_runs": counts["ABSTAIN"],
                "total_fail_attempts": sum(r["fail_attempts"] for r in rows),
                "quote_kept": sum(r["quote_kept"] for r in rows),
                "quote_rejected": sum(r["quote_rejected"] for r in rows),
                "stable_pass": int(counts["PASS"] == len(rows)),
                "stable_fail": int(counts["FAIL"] == len(rows)),
                "stable_abstention": int(counts["ABSTAIN"] == len(rows)),
            }
        )

    stability_fields = [
        "qnum", "sample_id", "query_type", "runs",
        "pass_runs", "fail_runs", "abstain_runs",
        "total_fail_attempts", "quote_kept", "quote_rejected",
        "stable_pass", "stable_fail", "stable_abstention",
    ]
    write_csv(
        output_dir / "guardrail_query_stability.csv",
        stability_rows,
        stability_fields,
    )

    # ---------- Paper-ready summary ----------
    final_counts = Counter(r["final_outcome"] for r in all_rows)
    total_query_runs = len(all_rows)
    pass_n = final_counts["PASS"]
    fail_n = final_counts["FAIL"]
    abstain_n = final_counts["ABSTAIN"]

    pass_attempts = sum(r["pass_attempts"] for r in all_rows)
    fail_attempts = sum(r["fail_attempts"] for r in all_rows)
    kept = sum(r["quote_kept"] for r in all_rows)
    rejected = sum(r["quote_rejected"] for r in all_rows)
    quote_total = kept + rejected

    type_rows = defaultdict(list)
    for r in all_rows:
        type_rows[r["query_type"]].append(r)

    failure_categories = Counter(
        r["failure_category"] for r in all_failure_rows
    )

    md = []
    md.append("# Shadow Judge / Guardrail Behaviour Summary\n")
    md.append(
        f"- Query-runs analysed: **{total_query_runs}** "
        f"({len(log_files)} runs × "
        f"{total_query_runs // len(log_files)} queries)\n"
    )
    md.append(
        f"- Final outcomes: **PASS {pass_n} "
        f"({100*pass_n/total_query_runs:.1f}%)**, "
        f"**FAIL {fail_n} ({100*fail_n/total_query_runs:.1f}%)**, "
        f"**ABSTAIN {abstain_n} "
        f"({100*abstain_n/total_query_runs:.1f}%)**\n"
    )
    md.append(
        f"- Guardrail attempts: **{pass_attempts} PASS attempts**, "
        f"**{fail_attempts} FAIL attempts**\n"
    )
    md.append(
        f"- Quote validation: **{kept} kept**, **{rejected} rejected** "
        f"({100*rejected/quote_total:.2f}% rejected) "
        f"across {quote_total} candidate facts/citations\n"
        if quote_total else "- Quote validation: no quote events found\n"
    )

    md.append("\n## Final outcome by query type\n")
    md.append("| Query type | Query-runs | PASS | FAIL | ABSTAIN | Quote rejected |\n")
    md.append("|---|---:|---:|---:|---:|---:|\n")
    for qt in sorted(type_rows):
        rs = type_rows[qt]
        c = Counter(r["final_outcome"] for r in rs)
        md.append(
            f"| {qt} | {len(rs)} | {c['PASS']} | {c['FAIL']} | "
            f"{c['ABSTAIN']} | {sum(r['quote_rejected'] for r in rs)} |\n"
        )

    md.append("\n## Recurrent non-PASS samples\n")
    md.append("| Sample | Type | PASS runs | FAIL runs | ABSTAIN runs | FAIL attempts |\n")
    md.append("|---|---|---:|---:|---:|---:|\n")
    for row in stability_rows:
        if row["fail_runs"] or row["abstain_runs"]:
            md.append(
                f"| {row['sample_id']} | {row['query_type']} | "
                f"{row['pass_runs']} | {row['fail_runs']} | "
                f"{row['abstain_runs']} | {row['total_fail_attempts']} |\n"
            )

    md.append("\n## Failure-attempt categories\n")
    for cat, n in failure_categories.most_common():
        md.append(f"- {cat}: **{n}**\n")

    md.append(
        "\n## Interpretation note\n"
        "Guardrail PASS/FAIL counts above distinguish **final query-run outcomes** "
        "from **validation attempts**. A query may trigger several FAIL attempts "
        "because the workflow retries/refines the response. Therefore, FAIL attempts "
        "must not be reported as independent failed queries.\n"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "guardrail_summary.md").write_text(
        "".join(md), encoding="utf-8"
    )

    print("Saved:")
    for name in [
        "guardrail_query_run_summary.csv",
        "guardrail_query_stability.csv",
        "guardrail_failure_reasons.csv",
        "guardrail_summary.md",
    ]:
        print(" -", output_dir / name)

if __name__ == "__main__":
    main()
