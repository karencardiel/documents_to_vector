"""Tool-calling loop tests with a fake OpenAI-compatible client (no network, no key)."""
import json
from types import SimpleNamespace as NS

from app.u3_agent import SYSTEM_PROMPT, TOOL_NAME, extract_citations, run_agent


def tool_call(query, call_id="c1", name=TOOL_NAME):
    return NS(id=call_id, function=NS(name=name, arguments=json.dumps({"query": query})))


class FakeClient:
    """Replays scripted assistant messages and records every request."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return NS(choices=[NS(message=self.script.pop(0))])


def msg(content=None, tool_calls=None):
    return NS(content=content, tool_calls=tool_calls)


HITS = [
    {"chunk_id": 11, "position": 3, "chunk_text": "El plazo es 30 días.", "filename": "contrato.pdf", "similarity": 0.83},
    {"chunk_id": 12, "position": 4, "chunk_text": "Multa del 5%.", "filename": "contrato.pdf", "similarity": 0.71},
]
CALLS = []


def fake_search(query, model_key, top_k, active_only=True):
    CALLS.append((query, model_key, top_k, active_only))
    return HITS[:top_k]


def setup_function():
    CALLS.clear()


def test_answers_without_searching_when_model_does_not_call_the_tool():
    client = FakeClient([msg("Hola, ¿en qué te ayudo?")])
    out = run_agent("hola", client=client, search_fn=fake_search)
    assert out["tool_calls"] == 0 and CALLS == [] and out["trace"] == []
    assert client.requests[0]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}


def test_search_then_answer_with_verified_citations():
    client = FakeClient([
        msg(None, [tool_call("plazo del contrato")]),
        msg("El plazo es de 30 días [contrato.pdf, chunk #3] y hay multa [contrato.pdf, chunk #4]."),
    ])
    out = run_agent("¿Cuál es el plazo?", "own_simcse", client=client, search_fn=fake_search, top_k=2)
    assert CALLS == [("plazo del contrato", "own_simcse", 2, True)]  # active-only retrieval, chosen model
    assert out["tool_calls"] == 1 and out["trace"][0]["query"] == "plazo del contrato"
    assert out["citations"]["valid"] == [{"filename": "contrato.pdf", "chunk": 3}, {"filename": "contrato.pdf", "chunk": 4}]
    assert out["citations"]["invalid"] == []
    # the tool result sent back to the model carries document, chunk number and text
    tool_msg = [m for m in client.requests[1]["messages"] if m["role"] == "tool"][0]
    assert json.loads(tool_msg["content"])[0] == {"document": "contrato.pdf", "chunk": 3, "similarity": 0.83, "text": "El plazo es 30 días."}


def test_fabricated_citations_are_flagged():
    client = FakeClient([msg(None, [tool_call("x")]), msg("Dato [inventado.pdf, chunk #9] y real [contrato.pdf, chunk #3].")])
    out = run_agent("q", client=client, search_fn=fake_search)
    assert out["citations"]["invalid"] == [{"filename": "inventado.pdf", "chunk": 9}]
    assert out["citations"]["valid"] == [{"filename": "contrato.pdf", "chunk": 3}]


def test_tool_call_budget_is_enforced_and_final_request_offers_no_tools():
    client = FakeClient([
        msg(None, [tool_call("a", "c1")]),
        msg(None, [tool_call("b", "c2")]),
        msg("Respuesta con lo recuperado [contrato.pdf, chunk #3]."),
    ])
    out = run_agent("q", client=client, search_fn=fake_search, max_tool_calls=2)
    assert out["tool_calls"] == 2 and len(CALLS) == 2
    assert "tools" in client.requests[0] and "tools" in client.requests[1] and "tools" not in client.requests[2]
    assert out["answer"].startswith("Respuesta")


def test_parallel_tool_calls_beyond_budget_are_refused_not_executed():
    client = FakeClient([msg(None, [tool_call("a", "c1"), tool_call("b", "c2"), tool_call("c", "c3")]), msg("ok")])
    out = run_agent("q", client=client, search_fn=fake_search, max_tool_calls=1)
    assert len(CALLS) == 1 and out["tool_calls"] == 1
    refused = [m for m in client.requests[1]["messages"] if m["role"] == "tool"][1:]
    assert all("budget" in m["content"] for m in refused)


def test_model_can_refine_with_a_second_query():
    client = FakeClient([msg(None, [tool_call("uno")]), msg(None, [tool_call("dos", "c2")]), msg("fin")])
    out = run_agent("q", client=client, search_fn=fake_search, max_tool_calls=3)
    assert [t["query"] for t in out["trace"]] == ["uno", "dos"] and out["tool_calls"] == 2


def test_unknown_tool_and_bad_arguments_do_not_crash():
    bad = NS(id="c1", function=NS(name=TOOL_NAME, arguments="{not json"))
    other = NS(id="c2", function=NS(name="delete_everything", arguments="{}"))
    client = FakeClient([msg(None, [bad, other]), msg("listo")])
    out = run_agent("mi pregunta", client=client, search_fn=fake_search)
    assert CALLS[0][0] == "mi pregunta"  # falls back to the user's question
    assert out["answer"] == "listo"


def test_declared_settings_are_reported():
    client = FakeClient([msg("hola")])
    out = run_agent("q", client=client, search_fn=fake_search, model="m", temperature=0.0, max_tool_calls=2, top_k=4)
    assert out["settings"] == {"temperature": 0.0, "max_tool_calls": 2, "top_k": 4} and out["model"] == "m"
    assert client.requests[0]["temperature"] == 0.0 and client.requests[0]["model"] == "m"


def test_citation_parser():
    text = (
        "A [manual v2.pdf, chunk #12] y [notas.txt, Chunk 3]. Repetido [notas.txt, chunk #3]. "
        "Agrupadas [doc.pdf, chunk #4, chunk #16] y [ia.pdf, chunk #436, #437]."
    )
    assert extract_citations(text) == [
        ("manual v2.pdf", 12),
        ("notas.txt", 3),
        ("doc.pdf", 4),
        ("doc.pdf", 16),
        ("ia.pdf", 436),
        ("ia.pdf", 437),
    ]


def test_endpoint_returns_503_without_key(monkeypatch):
    from fastapi.testclient import TestClient

    from app.config import settings
    from app.main import app

    monkeypatch.setattr(settings, "LLM_API_KEY", "")
    r = TestClient(app).post("/api/u3/agent", json={"question": "hola"})
    assert r.status_code == 503 and ".env" in r.json()["detail"]
