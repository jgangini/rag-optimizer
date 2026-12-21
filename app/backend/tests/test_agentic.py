from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_calibrator.models import Citation, SearchHit
from rag_calibrator.providers import OpenAIAgenticSearch, ProviderUnavailable, _agent_sources
from rag_calibrator.retrieval import CorpusTools, build_lexical_index


class CountingResponses:
    input_tokens = SimpleNamespace(count=lambda **kw: SimpleNamespace(input_tokens=100))


def test_agent_sources_match_exact_routes_across_versions_and_deduplicate():
    readings = [
        Citation(doc_id="old", quote="Introduction"),
        Citation(doc_id="similar", quote="POST /v2/tasks/start-test"),
        Citation(doc_id="old", quote="POST /v1/tasks/start"),
        Citation(doc_id="update", quote="POST /v2/tasks/start"),
        Citation(doc_id="update", quote="Notes"),
    ]
    answer = "POST /v2/tasks/start (previously POST /v1/tasks/start)"
    assert _agent_sources(answer, {"old"}, readings) == [readings[3], readings[2]]
    assert _agent_sources(answer, {"unread"}, readings) == []
    assert _agent_sources("See [update]", None, readings) == [readings[3]]
    assert _agent_sources("POST /v1/tasks/start", {"old"}, readings) == [readings[2]]


@pytest.mark.parametrize("tool_limit,second_count", [(1, 250), (8, 1_100)])
def test_agent_reserves_final_answer_and_limits_tool_result(
    tool_limit: int, second_count: int
) -> None:
    calls = []
    counts = iter([100, second_count])
    counter = SimpleNamespace(count=lambda **kw: SimpleNamespace(input_tokens=next(counts)))

    def create(**request):
        calls.append(request)
        if len(calls) == 1:
            return SimpleNamespace(
                output=[
                    SimpleNamespace(
                        type="function_call",
                        name="read_document",
                        arguments='{"document_id":"dsid_1"}',
                        call_id="call_1",
                    )
                ],
                usage=SimpleNamespace(input_tokens=100, output_tokens=40),
            )
        assert request["tool_choice"] == "none"
        assert request["max_output_tokens"] + 140 + second_count <= 2_000
        data = json.loads(request["input"][-1]["output"])
        assert data["truncated"] and data["quote"]
        return SimpleNamespace(
            output=[],
            output_text="answer [dsid_1]",
            usage=SimpleNamespace(input_tokens=second_count, output_tokens=150),
        )

    tools = SimpleNamespace(
        read_document=lambda **kw: json.dumps({"doc_id": "dsid_1", "quote": "á" * 25_000})
    )
    agent = OpenAIAgenticSearch(
        tools=tools,
        client=SimpleNamespace(responses=SimpleNamespace(create=create, input_tokens=counter)),
        max_tokens=2_000,
        max_tool_calls=tool_limit,
    )
    _, citations, trace, usage = agent.answer("question")
    assert len(calls) == 2 and len(trace) == 1 and len(citations) == 1
    assert usage["remote_calls"] == 4
    assert usage["input_tokens"] + usage["output_tokens"] <= 2_000


def test_replay_is_rejected_before_an_over_budget_generation() -> None:
    counts = iter([444, 14_749])
    counter = SimpleNamespace(count=lambda **kw: SimpleNamespace(input_tokens=next(counts)))
    calls = []

    def create(**request):
        calls.append(request)
        return SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="function_call", name="list_documents", arguments="{}", call_id="tool"
                )
            ],
            usage=SimpleNamespace(input_tokens=444, output_tokens=39),
        )

    agent = OpenAIAgenticSearch(
        tools=SimpleNamespace(list_documents=lambda: "[]"),
        client=SimpleNamespace(responses=SimpleNamespace(create=create, input_tokens=counter)),
        max_tokens=9_345,
    )
    with pytest.raises(ProviderUnavailable, match="token budget"):
        agent.answer("question")
    assert len(calls) == 1
    assert agent.last_usage["input_tokens"] == 444


def _tools(tmp_path: Path) -> CorpusTools:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    document = {
        "doc_id": "dsid_1",
        "title": "Limits",
        "text": "Per-file limit: 10 MiB.\nTotal limit: 50 MiB.",
        "source_type": "github",
        "path": "github/limits.json",
        "content_hash": "hash",
    }
    (corpus / "corpus.jsonl").write_text(json.dumps(document) + "\n", encoding="utf-8")
    (corpus / "manifest.json").write_text(
        json.dumps({"sha256": {"corpus.jsonl": "abc"}}), encoding="utf-8"
    )
    index = tmp_path / "index"
    build_lexical_index(corpus, index)
    return CorpusTools(index / "documents.sqlite")


def test_agentic_search_uses_bounded_tools_and_verified_citation(tmp_path: Path) -> None:
    responses = [
        SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="search_documents",
                    arguments=json.dumps({"query": "limit", "source_type": None, "limit": 10}),
                    call_id="call_1",
                )
            ],
            output_text="",
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        ),
        SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="read_document",
                    arguments=json.dumps({"document_id": "dsid_1", "offset": 1, "limit": 20}),
                    call_id="call_2",
                )
            ],
            output_text="",
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        ),
        SimpleNamespace(
            output=[],
            output_text="The limits are 10 MiB and 50 MiB [dsid_1].",
            usage=SimpleNamespace(input_tokens=20, output_tokens=10),
        ),
    ]

    class FakeResponses(CountingResponses):
        def create(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs["store"] is False
            assert kwargs["include"] == ["reasoning.encrypted_content"]
            assert int(kwargs["max_output_tokens"]) <= 4_000
            assert kwargs["parallel_tool_calls"] is False
            assert kwargs["text"]["format"]["name"] == "agentic_search_answer"
            return responses.pop(0)

    client = SimpleNamespace(responses=FakeResponses())
    answer, citations, trace, usage = OpenAIAgenticSearch(
        tools=_tools(tmp_path), client=client
    ).answer("What are the limits?")

    assert answer.startswith("The limits")
    assert citations[0].doc_id == "dsid_1"
    assert citations[0].quote.startswith("Per-file")
    assert [item["tool"] for item in trace] == ["search_documents", "read_document"]
    assert trace[1]["document_id"] == "dsid_1"
    assert trace[1]["success"] is True
    assert usage["input_tokens"] == 220
    assert usage["remote_calls"] == 6


def test_agentic_search_uses_structured_verified_citations_without_inline_markers(
    tmp_path: Path,
) -> None:
    responses = [
        SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="read_document",
                    arguments=json.dumps({"document_id": "dsid_1", "offset": 1, "limit": 20}),
                    call_id="call_1",
                )
            ],
            output_text="",
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        ),
        SimpleNamespace(
            output=[],
            output_text=json.dumps(
                {
                    "answer": "The limits are 10 MiB and 50 MiB.",
                    "citations": [
                        {"doc_id": "dsid_1"},
                        {"doc_id": "not-read"},
                    ],
                }
            ),
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        ),
    ]

    class FakeResponses(CountingResponses):
        def create(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs["text"]["format"]["schema"]["required"] == [
                "answer",
                "citations",
            ]
            return responses.pop(0)

    answer, citations, trace, _usage = OpenAIAgenticSearch(
        tools=_tools(tmp_path),
        client=SimpleNamespace(responses=FakeResponses()),
    ).answer("What are the limits?")

    assert answer == "The limits are 10 MiB and 50 MiB."
    assert [citation.doc_id for citation in citations] == ["dsid_1"]
    assert citations[0].quote.startswith("Per-file")
    assert trace[0]["success"] is True


@pytest.mark.parametrize("dense", [False, True])
def test_revision_clues_are_evidence_not_deadlines(tmp_path, monkeypatch, dense):
    db = _tools(tmp_path).database
    hits = [
        SearchHit(doc_id="policy", text="x" * 700 + "\nRevised on 2026-01-02", score=1),
        SearchHit(doc_id="deadline", text="Payment due 2030-01-01", score=0.9),
    ]
    method = "search_dense" if dense else "search_lexical"
    monkeypatch.setattr(f"rag_calibrator.retrieval.{method}", lambda *a, **kw: hits)
    kwargs = dict(dense_index_dir=db.parent, dense_embed=lambda *_: None) if dense else {}
    tools = CorpusTools(db, **kwargs)
    results = json.loads(tools.search_documents("policy"))
    assert results[0]["revision_clues"] == ["Revised on 2026-01-02"]
    assert results[1]["revision_clues"] == []


@pytest.mark.parametrize("budget", [2, 3])
def test_related_revision_is_read_and_counted_only_with_room(budget):
    results = [
        dict(doc_id="original", title="Storage upload limits"),
        dict(doc_id="other", title="Storage billing plan", revision_clues=["Updated 2030-01-02"]),
        dict(
            doc_id="update",
            title="Storage upload limits draft",
            revision_clues=["Updated 2027-01-02"],
        ),
    ]
    tools = SimpleNamespace(
        search_documents=lambda **kw: json.dumps(results),
        read_document=lambda document_id, **kw: json.dumps(
            dict(doc_id=document_id, quote="x" * 20000)
        ),
    )
    calls = iter([("search_documents", {}), ("read_document", {"document_id": "original"}), None])

    def create(**request):
        call = next(calls)
        usage = SimpleNamespace(input_tokens=100, output_tokens=10)
        if call:
            item = SimpleNamespace(
                type="function_call", name=call[0], arguments=json.dumps(call[1]), call_id=call[0]
            )
            return SimpleNamespace(output=[item], usage=usage)
        evidence = json.loads(request["input"][-1]["output"])
        assert ("versions_to_compare" in evidence) == (budget == 3)
        if budget == 3:
            update, original = evidence["versions_to_compare"]
            assert update["doc_id"] == "update" and original["doc_id"] == "original"
            assert update["truncated"] and original["truncated"]
            assert "two short parts" in request["instructions"]
        return SimpleNamespace(output=[], usage=usage, output_text="[original] [other] [update]")

    agent = OpenAIAgenticSearch(
        tools=tools,
        max_tool_calls=budget,
        client=SimpleNamespace(
            responses=SimpleNamespace(create=create, input_tokens=CountingResponses.input_tokens)
        ),
    )
    _, refs, trace, _ = agent.answer("What are the upload limits?")
    assert len(trace) == budget
    assert {ref.doc_id for ref in refs} == ({"original", "update"} if budget == 3 else {"original"})


def test_dense_documents_tool_reuses_the_canonical_sqlite_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lexical_tools = _tools(tmp_path)
    calls: dict[str, object] = {}

    def fake_dense_search(
        index_dir: Path,
        database: Path,
        query: str,
        embed: object,
        top_k: int,
    ) -> list[SearchHit]:
        calls.update(index_dir=index_dir, database=database, query=query, embed=embed, top_k=top_k)
        return [
            SearchHit(
                doc_id="dsid_1",
                title="Limits",
                text="Per-file limit: 10 MiB.",
                source_type="github",
                path="github/limits.json",
                score=0.9,
            )
        ]

    monkeypatch.setattr("rag_calibrator.retrieval.search_dense", fake_dense_search)

    def dense_embed(_texts: object, _input_type: object) -> None:
        return None

    tools = CorpusTools(
        lexical_tools.database,
        dense_index_dir=lexical_tools.database.parent,
        dense_embed=dense_embed,
    )

    result = json.loads(tools.search_documents("quota", limit=5))

    assert result[0]["doc_id"] == "dsid_1"
    assert calls == {
        "index_dir": lexical_tools.database.parent,
        "database": lexical_tools.database,
        "query": "quota",
        "embed": dense_embed,
        "top_k": 5,
    }


def test_agentic_search_returns_only_citations_used_in_the_final_answer(
    tmp_path: Path,
) -> None:
    responses = [
        SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="read_document",
                    arguments=json.dumps({"document_id": "dsid_1", "offset": 1, "limit": 20}),
                    call_id="call_1",
                )
            ],
            output_text="",
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        ),
        SimpleNamespace(
            output=[],
            output_text="The limits are 10 MiB and 50 MiB without a citation.",
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        ),
    ]

    class FakeResponses(CountingResponses):
        def create(self, **_kwargs: object) -> SimpleNamespace:
            return responses.pop(0)

    answer, citations, trace, _usage = OpenAIAgenticSearch(
        tools=_tools(tmp_path),
        client=SimpleNamespace(responses=FakeResponses()),
    ).answer("What are the limits?")

    assert answer.startswith("The limits")
    assert citations == []
    assert trace[0]["document_id"] == "dsid_1"
    assert trace[0]["success"] is True


def test_agentic_search_enforces_token_budget_and_cancellation(tmp_path: Path) -> None:
    class FakeResponses(CountingResponses):
        def create(self, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                output=[],
                output_text="answer",
                usage=SimpleNamespace(input_tokens=8, output_tokens=8),
            )

    client = SimpleNamespace(responses=FakeResponses())
    with pytest.raises(ProviderUnavailable, match="token budget"):
        OpenAIAgenticSearch(
            tools=_tools(tmp_path),
            client=client,
            max_tokens=10,
        ).answer("question")

    cancelled = tmp_path / "cancelled"
    cancelled.mkdir()
    with pytest.raises(InterruptedError, match="cancelled"):
        OpenAIAgenticSearch(
            tools=_tools(cancelled),
            client=client,
            should_cancel=lambda: True,
        ).answer("question")

    late = tmp_path / "late-cancelled"
    late.mkdir()
    state = {"cancelled": False}

    class LateCancelResponses(CountingResponses):
        def create(self, **_kwargs: object) -> SimpleNamespace:
            state["cancelled"] = True
            return SimpleNamespace(
                output=[],
                output_text="answer",
                usage=SimpleNamespace(input_tokens=100, output_tokens=10),
            )

    with pytest.raises(InterruptedError, match="cancelled"):
        OpenAIAgenticSearch(
            tools=_tools(late),
            client=SimpleNamespace(responses=LateCancelResponses()),
            should_cancel=lambda: state["cancelled"],
        ).answer("question")
