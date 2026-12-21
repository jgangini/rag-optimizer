from __future__ import annotations

from pathlib import Path

import pytest

from rag_calibrator import services
from rag_calibrator.models import ChatComparisonRequest, ChatRequest, SearchHit
from rag_calibrator.services import ChatService
from rag_calibrator.storage import ProjectStore


class FakeEngine:
    def search(self, question: str, strategy_id: str, top_k: int):
        assert question == "What is the limit?"
        assert strategy_id == "lexical_bm25"
        return (
            [
                SearchHit(
                    doc_id="dsid_1",
                    title="Limits",
                    text="The limit is 10 MiB.",
                    source_type="github",
                    path="github/limits.json",
                    score=1,
                )
            ],
            {"retrieval_ms": 4.0, "rerank_ms": 0.0, "external_context_chars": 0.0},
        )


class FakeAnswerer:
    client = None

    def answer(self, question: str, hits: list[SearchHit]):
        return "The limit is 10 MiB [dsid_1].", {
            "input_tokens": 12,
            "output_tokens": 8,
            "external_context_chars": 100,
        }


class UncitedAnswerer(FakeAnswerer):
    def answer(self, question: str, hits: list[SearchHit]):
        answer, usage = super().answer(question, hits)
        return answer.replace(" [dsid_1]", ""), usage


def test_agentic_dense_uses_openai_dense_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {}

    class Store:
        def project_dir(self, _project_id: str) -> Path:
            return tmp_path

        def update_run_progress(self, *_args: object) -> None:
            pass

    class OpenAIEmbedder:
        def embed(self, *_args: object) -> list[object]:
            return []

    class CapturingTools:
        def __init__(self, database: Path, **kwargs: object) -> None:
            observed["database"] = database
            observed.update(kwargs)

    class Agent:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def answer(self, _question: str):
            return "answer", [], [], {
                "input_tokens": 0,
                "output_tokens": 0,
                "external_context_chars": 0,
            }

    monkeypatch.setattr(services, "OpenAIEmbedder", OpenAIEmbedder)
    monkeypatch.setattr(services, "CorpusTools", CapturingTools)
    service = ChatService(Store(), answerer=FakeAnswerer(), agent_factory=Agent)

    service._agentic(
        "project",
        ChatRequest(question="Question", strategy_id="agentic_dense"),
        "conversation",
        "run",
        0.0,
    )

    assert observed["database"] == tmp_path / "index" / "documents.sqlite"
    assert observed["dense_index_dir"] == tmp_path / "index" / "dense-openai"
    assert callable(observed["dense_embed"])


@pytest.mark.parametrize("marker", ["[dsid_1]", "[DOCUMENT dsid_1]", "[doc_id: dsid_1]"])
def test_chat_service_persists_shared_contract(tmp_path: Path, marker: str) -> None:
    class MarkedAnswerer(FakeAnswerer):
        def answer(self, question, hits):
            answer, usage = super().answer(question, hits)
            return answer.replace("[dsid_1]", marker) + " [DOCUMENT unknown]", usage

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    store.set_index_revision(project.id, "revision")
    service = ChatService(
        store,
        answerer=MarkedAnswerer(),
        engine_factory=lambda _path: FakeEngine(),
    )

    response = service.ask(
        project.id,
        ChatRequest(
            question="What is the limit?",
            strategy_id="lexical_bm25",
            allow_external_processing=True,
        ),
    )

    assert response.answer.startswith("The limit")
    assert response.citations[0].doc_id == "dsid_1"
    assert len(response.citations) == 1
    assert store.get_run(response.run_id)["result"]["citations"][0]["doc_id"] == "dsid_1"
    assert response.metrics.input_tokens == 12
    assert store.get_run(response.run_id)["status"] == "completed"
    assert store.get_run(response.run_id)["config"]["top_k"] == 10


def test_chat_reuses_only_the_interactive_bge_model(tmp_path: Path) -> None:
    service = ChatService(ProjectStore(tmp_path))
    first = service.engine_factory(tmp_path / "first")
    second = service.engine_factory(tmp_path / "second")
    assert first.bge is second.bge and first.bge.interactive
    assert first.database != second.database


def test_chat_comparison_stores_one_question_and_each_strategy_response(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    store.set_index_revision(project.id, "revision")

    class ComparisonEngine(FakeEngine):
        def search(self, question: str, strategy_id: str, top_k: int):
            assert question == "What is the limit?"
            assert strategy_id in {"lexical_bm25", "hybrid_rrf"}
            assert top_k == 7
            return super().search(question, "lexical_bm25", top_k)

    service = ChatService(
        store,
        answerer=FakeAnswerer(),
        engine_factory=lambda _path: ComparisonEngine(),
    )
    result = service.compare(
        project.id,
        ChatComparisonRequest(
            question="What is the limit?",
            strategy_ids=["lexical_bm25", "hybrid_rrf"],
            top_k=7,
            allow_external_processing=True,
        ),
    )

    assert [response.strategy_id for response in result.responses] == [
        "lexical_bm25",
        "hybrid_rrf",
    ]
    detail = store.get_conversation(result.conversation_id)
    assert [message.role for message in detail.messages] == ["user", "assistant", "assistant"]
    assert [message.strategy_id for message in detail.messages] == [
        None,
        "lexical_bm25",
        "hybrid_rrf",
    ]


def test_chat_comparison_exposes_conversation_before_running_strategies(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    store.set_index_revision(project.id, "revision")
    service = ChatService(
        store,
        answerer=FakeAnswerer(),
        engine_factory=lambda _path: FakeEngine(),
    )

    conversation_id, responses = service.compare_responses(
        project.id,
        ChatComparisonRequest(
            question="What is the limit?",
            strategy_ids=["lexical_bm25"],
            allow_external_processing=True,
        ),
    )

    assert [message.role for message in store.get_conversation(conversation_id).messages] == [
        "user"
    ]
    assert next(responses).strategy_id == "lexical_bm25"
    assert [message.role for message in store.get_conversation(conversation_id).messages] == [
        "user",
        "assistant",
    ]


def test_chat_rejects_unknown_strategy_before_creating_run(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    store.set_index_revision(project.id, "revision")
    service = ChatService(store, answerer=FakeAnswerer())

    with pytest.raises(ValueError, match="Unknown strategy"):
        service.ask(project.id, ChatRequest(question="Question", strategy_id="unknown"))


def test_chat_requires_explicit_external_processing_consent(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    store.set_index_revision(project.id, "revision")

    with pytest.raises(ValueError, match="External answer generation is not authorized"):
        ChatService(store, answerer=FakeAnswerer()).ask(
            project.id,
            ChatRequest(question="Question", strategy_id="lexical_bm25"),
        )

    with store.connect() as connection:
        assert connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0


def test_chat_does_not_claim_uncited_evidence(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    store.set_index_revision(project.id, "revision")
    service = ChatService(
        store,
        answerer=UncitedAnswerer(),
        engine_factory=lambda _path: FakeEngine(),
    )

    response = service.ask(
        project.id,
        ChatRequest(
            question="What is the limit?",
            strategy_id="lexical_bm25",
            allow_external_processing=True,
        ),
    )

    assert response.citations == []
