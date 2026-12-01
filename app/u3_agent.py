"""RAG agent: an LLM with a `search_documents` tool (OpenAI-compatible tool calling).

The model decides whether to search, with which query, and when it has enough evidence.
The loop is bounded by AGENT_MAX_TOOL_CALLS. Every corpus-derived claim must cite
`[filename, chunk #N]`; citations are verified against the chunks actually retrieved.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

from app.config import settings
from app.u3_store import semantic_search

TOOL_NAME = "search_documents"

SYSTEM_PROMPT = (
    "You are a retrieval-grounded assistant for a private collection of documents. "
    "Use the search_documents tool for any question about the collection; you may call it several "
    "times with different focused queries if the first results are not enough, and you decide when you "
    "have enough evidence. Never invent facts, numbers, file names or chunk numbers. "
    "Cite EVERY claim that comes from the collection with the exact format [filename, chunk #N], "
    "for example [manual.pdf, chunk #3]; several sources are written as separate brackets. "
    "If the retrieved chunks do not contain the answer, say clearly that the collection does not contain "
    "enough information. Answer general questions that clearly have nothing to do with the collection "
    "without citations. Reply in the same language as the user's question."
)

CITATION_RE = re.compile(
    r"([^\[\]\n;,]+?\.[A-Za-z0-9]{2,5}),\s*(chunk\s*#?\s*\d+(?:\s*,\s*(?:chunk\s*)?#?\s*\d+)*)",
    re.IGNORECASE,
)


def tool_schema() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": TOOL_NAME,
                "description": "Semantic search over the active documents. Returns the most relevant chunks "
                "with their document name, chunk number and similarity score.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "Focused natural-language search query."}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def extract_citations(answer: str) -> list[tuple[str, int]]:
    seen, out = set(), []
    for fname, chunks_part in CITATION_RE.findall(answer or ""):
        clean_name = fname.strip()
        for pos in re.findall(r"\d+", chunks_part):
            key = (clean_name, int(pos))
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out


def make_client():
    from openai import OpenAI

    return OpenAI(api_key=settings.LLM_API_KEY, base_url=settings.LLM_BASE_URL or None)


def run_agent(
    question: str,
    model_key: str = "e5_correct",
    *,
    client: Any = None,
    search_fn: Optional[Callable[..., list]] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tool_calls: Optional[int] = None,
    top_k: Optional[int] = None,
) -> dict:
    client = client or make_client()
    search_fn = search_fn or semantic_search
    model = model or settings.LLM_MODEL
    temperature = settings.LLM_TEMPERATURE if temperature is None else temperature
    max_tool_calls = settings.AGENT_MAX_TOOL_CALLS if max_tool_calls is None else max_tool_calls
    top_k = settings.AGENT_TOP_K if top_k is None else top_k

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    trace: list[dict] = []
    retrieved: dict[tuple[str, int], dict] = {}
    calls = 0

    while True:
        tools_allowed = calls < max_tool_calls
        kwargs: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
        if tools_allowed:
            kwargs.update(tools=tool_schema(), tool_choice="auto")
        msg = client.chat.completions.create(**kwargs).choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls or not tools_allowed:
            answer = (msg.content or "").strip() or "The model returned no answer."
            break

        messages.append(
            {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in tool_calls
                ],
            }
        )
        for tc in tool_calls:
            if calls >= max_tool_calls:
                content = "Tool-call budget exhausted. Answer using only the evidence already retrieved."
            elif tc.function.name != TOOL_NAME:
                content = f"Unknown tool {tc.function.name}."
            else:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                query = str(args.get("query") or question)
                hits = search_fn(query, model_key, top_k, active_only=True)
                calls += 1
                for h in hits:
                    retrieved[(h["filename"], int(h["position"]))] = h
                trace.append(
                    {
                        "step": calls,
                        "query": query,
                        "results": [
                            {"ref": f"{h['filename']}#{h['position']}", "filename": h["filename"], "chunk": int(h["position"]),
                             "chunk_id": h.get("chunk_id"), "similarity": round(float(h["similarity"]), 4)}
                            for h in hits
                        ],
                    }
                )
                content = json.dumps(
                    [
                        {"document": h["filename"], "chunk": int(h["position"]), "similarity": round(float(h["similarity"]), 4), "text": h["chunk_text"]}
                        for h in hits
                    ],
                    ensure_ascii=False,
                )
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})

    cited = extract_citations(answer)
    valid = [{"filename": f, "chunk": p} for f, p in cited if (f, p) in retrieved]
    invalid = [{"filename": f, "chunk": p} for f, p in cited if (f, p) not in retrieved]
    return {
        "answer": answer,
        "model": model,
        "retrieval_model_key": model_key,
        "tool_calls": calls,
        "trace": trace,
        "citations": {"valid": valid, "invalid": invalid},
        "sources": [
            {"filename": f, "chunk": p, "similarity": round(float(h["similarity"]), 4), "text": h["chunk_text"]}
            for (f, p), h in retrieved.items()
        ],
        "settings": {"temperature": temperature, "max_tool_calls": max_tool_calls, "top_k": top_k},
    }
