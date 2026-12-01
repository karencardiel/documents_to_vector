"""Benchmark every model/configuration on the same labeled query set.

    python evaluation/run_benchmark.py            (from the project root, API on :8001)
    docker compose exec api python evaluation/run_benchmark.py --api http://localhost:8000

Reads evaluation/queries.csv (column relevant_chunks, filled by label_helper.py merge), calls
POST /api/u3/search for each configuration (top 10) and writes:
    evaluation/benchmark_results.csv   one row per query x configuration
    evaluation/benchmark_table.md      the single comparison table + breakdowns + hardest queries
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.u3_metrics import first_relevant_rank, length_bucket, mrr_at_k, ndcg_at_k, parse_labels, recall_at_k  # noqa: E402

CONFIGS = ["own_simcse", "multilingual_minilm", "e5_correct", "e5_no_prefix", "e5_swapped"]
LABELS = {
    "own_simcse": "U2T02 SimCSE (own)",
    "multilingual_minilm": "Multilingual MiniLM (symmetric)",
    "e5_correct": "E5 correct (passage:/query:)",
    "e5_no_prefix": "E5 WRONG: no prefixes",
    "e5_swapped": "E5 WRONG: swapped prefixes",
}
METRICS = ["recall_at_5", "mrr_at_10", "ndcg_at_10"]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def table(rows, key=None):
    """rows: list of dicts; returns markdown table of mean metrics per configuration (optionally per group)."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r[key] if key else "all", r["config"])].append(r)
    names = sorted({g for g, _ in groups})
    head = "| Configuration |" + "".join(f" {g} (n={len({r['query_id'] for r in groups[(g, CONFIGS[0])]}) if (g, CONFIGS[0]) in groups else 0}) R@5 | MRR@10 | nDCG@10 |" for g in names)
    sep = "|---|" + "---:|---:|---:|" * len(names)
    lines = [head, sep]
    for c in CONFIGS:
        cells = []
        for g in names:
            sub = groups.get((g, c), [])
            cells += [f"{mean([x[m] for x in sub]):.3f}" for m in METRICS]
        lines.append(f"| {LABELS[c]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="evaluation/queries.csv")
    ap.add_argument("--output", default="evaluation/benchmark_results.csv")
    ap.add_argument("--table", default="evaluation/benchmark_table.md")
    ap.add_argument("--api", default="http://localhost:8001")
    ap.add_argument("--configs", nargs="*", default=CONFIGS)
    args = ap.parse_args()

    queries = list(csv.DictReader(open(args.queries, encoding="utf-8-sig")))
    labeled = [q for q in queries if parse_labels(q.get("relevant_chunks", ""))]
    print(f"{len(labeled)} labeled queries of {len(queries)}")
    if len(labeled) < 20:
        print("WARNING: the assignment asks for at least 20 labeled queries.")
    if not labeled:
        raise SystemExit("No labeled queries. Run evaluation/label_helper.py (pool, judge, merge) first.")

    rows = []
    for q in labeled:
        rel = parse_labels(q["relevant_chunks"])
        for cfg in args.configs:
            r = requests.post(args.api + "/api/u3/search", json={"query": q["query"], "model_key": cfg, "top_k": 10}, timeout=300)
            r.raise_for_status()
            hits = r.json()["results"]
            if not hits:
                raise SystemExit(f"{cfg} returned no results: are the documents active and indexed with this configuration?")
            ranked = [h["ref"] for h in hits]
            rows.append(
                {
                    "query_id": q["query_id"], "query": q["query"], "language": q.get("language", ""),
                    "query_type": q.get("query_type", ""), "length": length_bucket(q["query"]), "config": cfg,
                    "recall_at_5": recall_at_k(ranked, rel, 5), "mrr_at_10": mrr_at_k(ranked, rel, 10),
                    "ndcg_at_10": ndcg_at_k(ranked, rel, 10), "first_relevant_rank": first_relevant_rank(ranked, rel) or "",
                    "top1": ranked[0], "top1_similarity": round(hits[0]["similarity"], 4),
                }
            )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    md = ["# Benchmark results", "", f"{len(labeled)} labeled queries; metrics averaged over queries (macro).",
          "Recall@5, MRR@10, nDCG@10 (graded gains 2^g-1).", "", "## Overall (the one table)", "", table(rows), ""]
    for key, title in [("language", "By query language"), ("length", "By query length (short <= 6 words)"), ("query_type", "By query type")]:
        if len({r[key] for r in rows}) > 1:
            md += [f"## {title}", "", table(rows, key), ""]

    by_q = defaultdict(dict)
    for r in rows:
        by_q[r["query_id"]][r["config"]] = r
    if "e5_correct" in args.configs:
        md += ["## Cost of the wrong E5 configurations, per query (nDCG@10 correct minus wrong)", "",
               "| Query | E5 correct | no prefix | swapped | cost no-prefix | cost swapped |", "|---|---:|---:|---:|---:|---:|"]
        for qid, d in by_q.items():
            c = d["e5_correct"]["ndcg_at_10"]
            npx = d.get("e5_no_prefix", {}).get("ndcg_at_10", float("nan"))
            sw = d.get("e5_swapped", {}).get("ndcg_at_10", float("nan"))
            md.append(f"| {qid} | {c:.3f} | {npx:.3f} | {sw:.3f} | {c - npx:+.3f} | {c - sw:+.3f} |")
        md.append("")
    best = max((c for c in args.configs if c in LABELS), key=lambda c: mean([r["ndcg_at_10"] for r in rows if r["config"] == c]))
    md += [f"## Hardest queries for the best configuration ({LABELS[best]})", "",
           "Candidates for the Part 6 failure cases: right chunk exists but is ranked low or missing.", "",
           "| Query | First relevant rank | Top-1 returned | Query text |", "|---|---:|---|---|"]
    hard = sorted(((d[best]["first_relevant_rank"] or 99, qid, d[best]) for qid, d in by_q.items()), reverse=True)[:6]
    for rank, qid, r in hard:
        md.append(f"| {qid} | {rank if rank != 99 else 'not in top 10'} | {r['top1']} | {r['query']} |")
    Path(args.table).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:14]))
    print(f"\nSaved {args.output} and {args.table}")


if __name__ == "__main__":
    main()
