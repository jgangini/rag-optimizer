from __future__ import annotations

import ssl
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rag_calibrator.models import SearchHit
from rag_calibrator.providers import (
    BGE_REVISION,
    NOMIC_CODE_REVISION,
    NOMIC_MAX_SEQ_LENGTH,
    NOMIC_REVISION,
    OPENAI_GENERATION_MODEL,
    BgeReranker,
    CohereReranker,
    NomicEmbedder,
    OpenAIAgenticSearch,
    OpenAIAnswerer,
    OpenAIAnswerJudge,
    OpenAIEmbedder,
    ProviderUnavailable,
    cites_document,
    create_openai_client,
)


def _hits() -> list[SearchHit]:
    return [
        SearchHit(doc_id="a", title="A", text="first", source_type="slack", score=0.1),
        SearchHit(doc_id="b", title="B", text="second", source_type="github", score=0.2),
    ]


def test_nomic_embedder_adds_input_prefix_and_normalizes() -> None:
    received: list[str] = []

    def encoder(texts: list[str]) -> np.ndarray:
        received.extend(texts)
        return np.asarray([[3.0, 4.0]], dtype=np.float32)

    vectors = NomicEmbedder(encoder=encoder).embed(["hello   world"], "search_query")

    assert received == ["search_query: hello world"]
    assert vectors.tolist() == [[0.6000000238418579, 0.800000011920929]]


@pytest.mark.parametrize(
    ("message", "attempts"),
    [
        ("Cannot send a request, as the client has been closed.", 2),
        ("Model weights are invalid", 1),
    ],
)
def test_nomic_load_retries_only_after_hub_session_closed(
    monkeypatch: pytest.MonkeyPatch, message: str, attempts: int
) -> None:
    encoder = Mock()
    encoder.encode.return_value = np.asarray([[3.0, 4.0]], dtype=np.float32)
    load = Mock(side_effect=[RuntimeError(message), encoder])
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=load)
    )
    embedder = NomicEmbedder(cache_folder="local-models")

    if attempts == 2:
        assert embedder.embed(["test"], "search_query").tolist() == [
            [0.6000000238418579, 0.800000011920929]
        ]
        assert load.call_args_list[0] == load.call_args_list[1]
        assert encoder.max_seq_length == NOMIC_MAX_SEQ_LENGTH
    else:
        with pytest.raises(RuntimeError, match=message):
            embedder.embed(["test"], "search_query")
    assert load.call_count == attempts


def test_openai_embedder_batches_plain_text_and_sorts_returned_vectors() -> None:
    captured: dict[str, object] = {}

    class Embeddings:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.0, 4.0]),
                    SimpleNamespace(index=0, embedding=[3.0, 0.0]),
                ]
            )

    client = SimpleNamespace(embeddings=Embeddings())
    vectors = OpenAIEmbedder(client=client).embed(["first", " second  text "], "search_document")

    assert captured == {
        "model": "text-embedding-3-small",
        "input": ["first", "second text"],
    }
    assert vectors.tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_openai_embedder_default_batch_stays_below_provider_token_cap() -> None:
    embedder = OpenAIEmbedder()

    assert embedder.batch_size * embedder.max_seq_length < 300_000


def test_local_model_defaults_are_reproducible_and_project_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "RAG_CALIBRATOR_EMBED_REVISION",
        "RAG_CALIBRATOR_EMBED_CODE_REVISION",
        "RAG_CALIBRATOR_RERANK_REVISION",
        "RAG_CALIBRATOR_MODEL_CACHE",
        "RAG_CALIBRATOR_EMBED_MAX_SEQ_LENGTH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RAG_CALIBRATOR_HOME", "local-data")

    embedder = NomicEmbedder()
    reranker = BgeReranker()

    assert embedder.revision == NOMIC_REVISION
    assert embedder.code_revision == NOMIC_CODE_REVISION
    assert embedder.max_seq_length == NOMIC_MAX_SEQ_LENGTH
    assert reranker.revision == BGE_REVISION
    assert embedder.cache_folder == str(Path("local-data") / "models")
    assert reranker.cache_folder == embedder.cache_folder


def test_only_exact_verified_citation_ids_are_accepted():
    assert cites_document("[doc_id: a.1]", "a.1")
    for marker in ("a.1", "[a.10]", "[doc_id: A.1]", "[DOCUMENT ax1]", "[unrelated a.1]"):
        assert not cites_document(marker, "a.1")


def test_bge_reranker_preserves_hits() -> None:
    reranked = BgeReranker(scorer=lambda pairs: [0.2, 0.9]).rerank("question", _hits())

    assert [hit.doc_id for hit in reranked] == ["b", "a"]
    assert reranked[0].score == 0.9


def test_bge_reranker_scores_only_the_first_fifty_candidates() -> None:
    hits = [
        SearchHit(doc_id=str(index), title="", text="text", source_type="", score=0)
        for index in range(51)
    ]

    reranked = BgeReranker(scorer=lambda pairs: range(len(pairs))).rerank("question", hits, top_n=3)

    assert [hit.doc_id for hit in reranked] == ["49", "48", "47"]


def test_interactive_bge_shortlists_twice_top_k_and_limits_pair_length(monkeypatch):
    model = Mock()
    model.predict.side_effect = lambda pairs: list(range(len(pairs)))
    loader = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=loader))
    reranker = BgeReranker(interactive=True)
    hits = [SearchHit(doc_id=str(i), text="example", score=0) for i in range(50)]
    for _ in range(2):
        ranked = reranker.rerank("question", hits, top_n=10)
        assert [hit.doc_id for hit in ranked] == [str(i) for i in range(19, 9, -1)]
    loader.assert_called_once()
    assert model.max_seq_length == 192
    assert len(model.predict.call_args.args[0]) == 20


def test_cohere_reranker_uses_returned_indices() -> None:
    class FakeClient:
        def rerank(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs["model"] == "rerank-v4.0-fast"
            assert len(kwargs["documents"]) == 2
            return SimpleNamespace(
                results=[
                    SimpleNamespace(index=1, relevance_score=0.95),
                    SimpleNamespace(index=0, relevance_score=0.25),
                ]
            )

    reranker = CohereReranker(client=FakeClient())
    reranked = reranker.rerank("question", _hits())

    assert [hit.doc_id for hit in reranked] == ["b", "a"]
    assert reranker.last_remote_calls == 1
    assert reranker.last_external_chars == len("question") + sum(
        len(f"Title: {hit.title}\nSource: {hit.source_type}\n{hit.text}") for hit in _hits()
    )


def test_cohere_reranker_enforces_total_egress_and_rejects_bad_indices() -> None:
    captured: dict[str, object] = {}

    class FakeClient:
        def rerank(self, **kwargs: object) -> SimpleNamespace:
            captured.update(kwargs)
            return SimpleNamespace(results=[SimpleNamespace(index=99, relevance_score=0.5)])

    reranker = CohereReranker(client=FakeClient(), max_document_chars=100, max_external_chars=20)

    with pytest.raises(ValueError, match="invalid candidate index"):
        reranker.rerank("query", _hits())
    assert reranker.last_remote_calls == 1
    assert reranker.last_external_chars <= 20
    assert len(captured["documents"]) == 1


def test_windows_openai_trusts_system_roots_and_verifies_tls(monkeypatch: pytest.MonkeyPatch):
    import httpx
    import openai

    context = httpx.create_ssl_context(trust_env=False)
    load_roots = Mock(wraps=context.load_default_certs)
    monkeypatch.setattr(context, "load_default_certs", load_roots)
    monkeypatch.setattr(httpx, "create_ssl_context", lambda: context)
    transport = Mock()
    monkeypatch.setattr(openai, "DefaultHttpxClient", transport)
    monkeypatch.setattr(openai, "OpenAI", Mock())
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    create_openai_client("test", timeout=5.0)

    load_roots.assert_called_once_with()
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    transport.assert_called_once_with(verify=context)
    openai.OpenAI.assert_called_once_with(
        api_key="test", timeout=5.0, http_client=transport.return_value
    )


@pytest.mark.parametrize("override", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
def test_openai_respects_explicit_ca_settings(monkeypatch: pytest.MonkeyPatch, override: str):
    import openai

    monkeypatch.setattr(openai, "OpenAI", Mock())
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv(override, "explicit-trust-store")
    create_openai_client("test")
    openai.OpenAI.assert_called_once_with(api_key="test")


def test_openai_answerer_disables_storage() -> None:
    class FakeResponses:
        def create(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs["store"] is False
            return SimpleNamespace(
                output_text="Answer [a]",
                usage=SimpleNamespace(input_tokens=10, output_tokens=3),
            )

    client = SimpleNamespace(responses=FakeResponses())
    answer, usage = OpenAIAnswerer(client=client).answer("question", _hits())

    assert answer == "Answer [a]"
    assert usage["input_tokens"] == 10
    assert usage["remote_calls"] == 1
    assert usage["external_context_chars"] > 0


def test_openai_answerer_without_context_makes_no_remote_call() -> None:
    answer, usage = OpenAIAnswerer(client=object()).answer("question", [])

    assert answer.startswith("No se encontro")
    assert usage["remote_calls"] == 0


def test_openai_answer_judge_is_blind_fixed_and_validates_scores() -> None:
    captured: dict[str, object] = {}

    class FakeResponses:
        def create(self, **kwargs: object) -> SimpleNamespace:
            captured.update(kwargs)
            return SimpleNamespace(
                output_text=(
                    '{"correctness":0.75,"completeness":0.5,"rationale":"partial"}'
                ),
                usage=SimpleNamespace(input_tokens=20, output_tokens=8),
            )

    result = OpenAIAnswerJudge(
        model_name="judge-model", client=SimpleNamespace(responses=FakeResponses())
    ).evaluate(
        question="question",
        gold_answer="reference",
        answer_facts=["fact"],
        answer="candidate [a]",
        evidence=[{"doc_id": "a", "quote": "fact"}],
    )

    assert result["correctness"] == 0.75
    assert result["completeness"] == 0.5
    assert result["model"] == "judge-model"
    assert captured["store"] is False
    assert "temperature" not in captured
    assert "strategy" not in str(captured["input"]).casefold()
    assert captured["text"] == {
        "format": {
            "type": "json_schema",
            "name": "answer_evaluation",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "correctness": {"type": "number", "minimum": 0, "maximum": 1},
                    "completeness": {"type": "number", "minimum": 0, "maximum": 1},
                    "rationale": {"type": "string"},
                },
                "required": ["correctness", "completeness", "rationale"],
                "additionalProperties": False,
            },
        }
    }


def test_openai_answer_judge_rejects_out_of_range_scores() -> None:
    responses = SimpleNamespace(
        create=lambda **_kwargs: SimpleNamespace(
            output_text='{"correctness":1.1,"completeness":0.5}', usage=None
        )
    )
    with pytest.raises(ProviderUnavailable, match="out-of-range correctness"):
        OpenAIAnswerJudge(client=SimpleNamespace(responses=responses)).evaluate(
            question="q",
            gold_answer="g",
            answer_facts=[],
            answer="a",
            evidence=[],
        )


def test_openai_answer_judge_retries_a_response_truncated_by_output_limit() -> None:
    calls: list[int] = []

    class FakeResponses:
        def create(self, **kwargs: object) -> SimpleNamespace:
            calls.append(int(kwargs["max_output_tokens"]))
            if len(calls) == 1:
                return SimpleNamespace(
                    status="incomplete",
                    incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                    output_text="",
                    usage=None,
                )
            return SimpleNamespace(
                status="completed",
                output_text='{"correctness":1,"completeness":1,"rationale":"complete"}',
                usage=None,
            )

    result = OpenAIAnswerJudge(client=SimpleNamespace(responses=FakeResponses())).evaluate(
        question="q",
        gold_answer="g",
        answer_facts=[],
        answer="a",
        evidence=[],
    )

    assert result["correctness"] == 1
    assert calls == [1_500, 3_000]


def test_answer_judge_empty_override_falls_back_to_generation_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "generation-model")
    monkeypatch.setenv("RAG_CALIBRATOR_EVAL_MODEL", "")

    assert OpenAIAnswerJudge().model_name == "generation-model"


def test_openai_generation_defaults_are_consistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("RAG_CALIBRATOR_EVAL_MODEL", raising=False)

    assert OPENAI_GENERATION_MODEL == "gpt-5.4-nano"
    assert OpenAIAnswerer().model_name == OPENAI_GENERATION_MODEL
    assert OpenAIAnswerJudge().model_name == OPENAI_GENERATION_MODEL
    assert OpenAIAgenticSearch(tools=SimpleNamespace()).model_name == OPENAI_GENERATION_MODEL
