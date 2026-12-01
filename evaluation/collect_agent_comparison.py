"""Run >= 5 questions through direct search and through the agent; write the side-by-side comparison.

Edit evaluation/agent_comparison_template.csv first so the questions fit YOUR corpus (include at least one
question the corpus cannot answer and one that needs several chunks). Then:
    docker compose exec api python evaluation/collect_agent_comparison.py --api http://localhost:8000
Fill the two judgment columns by hand in evaluation/agent_comparison_results.csv afterwards.
"""
import argparse
import csv
import json

import requests

p = argparse.ArgumentParser()
p.add_argument("--api", default="http://localhost:8001")
p.add_argument("--input", default="evaluation/agent_comparison_template.csv")
p.add_argument("--output", default="evaluation/agent_comparison_results.csv")
p.add_argument("--model-key", default="e5_correct")
a = p.parse_args()

rows = [r for r in csv.DictReader(open(a.input, encoding="utf-8-sig")) if r.get("question")]
for row in rows:
    direct = requests.post(a.api + "/api/u3/search", json={"query": row["question"], "model_key": a.model_key, "top_k": 5}, timeout=300)
    direct.raise_for_status()
    agent = requests.post(a.api + "/api/u3/agent", json={"question": row["question"], "model_key": a.model_key}, timeout=600)
    agent.raise_for_status()
    agent = agent.json()
    row["direct_search_top5"] = " | ".join(f"{h['ref']} ({h['similarity']:.3f})" for h in direct.json()["results"])
    row["agent_answer"] = agent["answer"]
    row["agent_tool_calls"] = agent["tool_calls"]
    row["agent_queries"] = " | ".join(t["query"] for t in agent["trace"])
    row["agent_valid_citations"] = ", ".join(f"{c['filename']}#{c['chunk']}" for c in agent["citations"]["valid"])
    row["agent_invalid_citations"] = ", ".join(f"{c['filename']}#{c['chunk']}" for c in agent["citations"]["invalid"])
    row.setdefault("agent_added_value", "")
    row.setdefault("plain_search_sufficient", "")
    print(f"{row['query_id']}: {agent['tool_calls']} tool call(s), {len(agent['citations']['valid'])} valid citation(s)")

fields = ["query_id", "question", "direct_search_top5", "agent_answer", "agent_tool_calls", "agent_queries",
          "agent_valid_citations", "agent_invalid_citations", "agent_added_value", "plain_search_sufficient"]
with open(a.output, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
print("Saved", a.output, "- now fill agent_added_value and plain_search_sufficient by hand.")
