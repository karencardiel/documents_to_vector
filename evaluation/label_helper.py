"""Build the labeled query set with a documented protocol (pooling + blind judging + merge).

Step 1 (pool)   python evaluation/label_helper.py pool
    For every query in queries.csv, collects the top-N chunks of EVERY configuration, adds a few random
    control chunks, removes duplicates and shuffles them (judges do not see which model returned what).
    Output: evaluation/judging_sheet.csv with empty columns judge1, judge2 (0 = no, 1 = answers, 2 = fully answers)
    and final. Give the sheet to two people; each fills their own column independently.

Step 2 (merge)  python evaluation/label_helper.py merge
    Computes agreement (percent and Cohen's kappa), requires `final` only where the judges disagree
    (resolve them by discussing the chunk text), writes relevant_chunks into queries.csv (backup kept) and
    evaluation/judging_summary.md: who judged, how many chunks each judge saw, how disagreements were resolved.
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

import requests

SHEET_FIELDS = ["query_id", "query", "ref", "filename", "position", "chunk_text", "judge1", "judge2", "final"]
CONFIGS = ["own_simcse", "multilingual_minilm", "e5_correct", "e5_no_prefix", "e5_swapped"]


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def all_chunks(api):
    out = []
    for d in requests.get(api + "/api/u3/documents", timeout=60).json():
        if d["index_status"] != "COMPLETED" or not d["active"]:
            continue
        for c in requests.get(f"{api}/api/u3/documents/{d['id']}/chunks", params={"limit": 500}, timeout=60).json()["chunks"]:
            out.append({"ref": f"{d['filename']}#{c['position']}", "filename": d["filename"], "position": c["position"], "chunk_text": c["chunk_text"]})
    return out


def pool(args):
    queries = read_csv(args.queries)
    everything = all_chunks(args.api)
    rows = []
    for q in queries:
        cand = {}
        for cfg in CONFIGS:
            r = requests.post(args.api + "/api/u3/search", json={"query": q["query"], "model_key": cfg, "top_k": args.per_model}, timeout=300)
            r.raise_for_status()
            for h in r.json()["results"]:
                cand[h["ref"]] = {"ref": h["ref"], "filename": h["filename"], "position": h["position"], "chunk_text": h["chunk_text"]}
        rng = random.Random(q["query_id"])
        extras = [c for c in everything if c["ref"] not in cand]
        for c in rng.sample(extras, min(args.control, len(extras))):  # random controls reduce pooling bias
            cand[c["ref"]] = c
        items = list(cand.values())
        rng.shuffle(items)
        rows += [{"query_id": q["query_id"], "query": q["query"], **c, "judge1": "", "judge2": "", "final": ""} for c in items]
    write_csv(args.sheet, rows, SHEET_FIELDS)
    per_q = len(rows) / max(1, len(queries))
    print(f"Wrote {args.sheet}: {len(rows)} (query, chunk) pairs, about {per_q:.0f} chunks per query for each judge.")


def grade(v):
    v = (v or "").strip()
    return int(v) if v.isdigit() else None


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def merge(args):
    sheet = read_csv(args.sheet)
    seen1 = sum(grade(r["judge1"]) is not None for r in sheet)
    seen2 = sum(grade(r["judge2"]) is not None for r in sheet)
    pairs, disagreements, unresolved, labels = [], 0, [], {}
    for r in sheet:
        j1, j2, fin = grade(r["judge1"]), grade(r["judge2"]), grade(r["final"])
        if j1 is not None and j2 is not None:
            pairs.append((int(j1 > 0), int(j2 > 0)))
            if (j1 > 0) != (j2 > 0):
                disagreements += 1
                if fin is None:
                    unresolved.append((r["query_id"], r["ref"]))
                    continue
            elif fin is None:
                fin = max(j1, j2) if j1 == j2 else round((j1 + j2) / 2)
        elif fin is None:
            fin = j1 if j1 is not None else j2
        if fin and fin > 0:
            labels.setdefault(r["query_id"], {})[r["ref"]] = fin
    if unresolved:
        raise SystemExit(f"{len(unresolved)} disagreements have no `final` grade yet, e.g. {unresolved[:3]}")
    queries = read_csv(args.queries)
    shutil.copy(args.queries, args.queries + ".bak")
    for q in queries:
        q["relevant_chunks"] = ";".join(f"{ref}:{g}" for ref, g in labels.get(q["query_id"], {}).items())
    write_csv(args.queries, queries, ["query_id", "query", "language", "query_type", "relevant_chunks"])
    agree = sum(a == b for a, b in pairs) / len(pairs) if pairs else float("nan")
    n_with = sum(1 for q in queries if q["relevant_chunks"])
    summary = f"""# Judging protocol and outcome (generated)

* Queries: {len(queries)} ({n_with} with at least one relevant chunk).
* Judges: **<<WRITE THE NAMES OF JUDGE 1 AND JUDGE 2>>**, working independently on `judging_sheet.csv`.
* Chunks seen: judge 1 graded {seen1} (query, chunk) pairs, judge 2 graded {seen2}. Candidates were pooled from the top-N
  of every model/configuration plus random control chunks, de-duplicated and shuffled; judges did not know which model returned a chunk.
* Grades: 0 = does not answer, 1 = answers the query, 2 = fully and directly answers it. Relevant = grade >= 1.
* Agreement on relevant/not relevant: {agree:.1%} over {len(pairs)} doubly-judged pairs; Cohen's kappa = {kappa(pairs):.3f}.
* Disagreements: {disagreements}. Resolution: the two judges re-read the chunk text together and agreed a `final` grade.
* Known bias: pooling favours systems that contributed to the pool; random controls were added to limit it.
"""
    Path(args.summary).write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["pool", "merge"])
    ap.add_argument("--api", default="http://localhost:8001")
    ap.add_argument("--queries", default="evaluation/queries.csv")
    ap.add_argument("--sheet", default="evaluation/judging_sheet.csv")
    ap.add_argument("--summary", default="evaluation/judging_summary.md")
    ap.add_argument("--per-model", type=int, default=10)
    ap.add_argument("--control", type=int, default=5)
    a = ap.parse_args()
    pool(a) if a.command == "pool" else merge(a)
