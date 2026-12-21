from __future__ import annotations

from types import SimpleNamespace

from rag_calibrator.providers import OPENAI_EMBED_MODEL
from rag_calibrator.strategies import STRATEGIES, StrategyEngine, list_strategies, pipeline_snapshot


def test_strategy_availability_is_explicit_without_leaking_keys(monkeypatch) -> None:
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    profiles = {profile.id: profile for profile in list_strategies()}

    assert profiles["lexical_bm25"].available is True
    assert profiles["hybrid_rrf_cohere"].available is False
    assert profiles["hybrid_rrf_cohere"].location == "mixed"
    assert profiles["hybrid_rrf_cohere"].provider == "Cohere"
    assert profiles["dense_openai"].available is False
    assert profiles["dense_openai"].location == "remote"
    assert profiles["hybrid_rrf_openai"].available is False
    assert profiles["hybrid_rrf_openai"].location == "mixed"
    assert profiles["agentic_search"].available is False
    assert profiles["agentic_search"].location == "mixed"
    assert profiles["agentic_dense"].available is False
    assert profiles["agentic_dense"].requires_dense is True

    secret = "cohere-test-secret"
    monkeypatch.setenv("COHERE_API_KEY", secret)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-secret")
    serialized = [profile.model_dump(mode="json") for profile in list_strategies()]
    assert next(item for item in serialized if item["id"] == "hybrid_rrf_cohere")[
        "available"
    ] is True
    assert next(item for item in serialized if item["id"] == "dense_openai")["available"] is True
    assert next(item for item in serialized if item["id"] == "hybrid_rrf_openai")[
        "available"
    ] is True
    assert secret not in str(serialized)


def test_remote_strategies_are_unavailable_without_execution_permission(monkeypatch) -> None:
    monkeypatch.setenv("COHERE_API_KEY", "configured")
    monkeypatch.setenv("OPENAI_API_KEY", "configured")

    profiles = {
        profile.id: profile
        for profile in list_strategies(allow_remote_context=False)
    }

    assert profiles["hybrid_rrf_cohere"].available is False
    assert profiles["agentic_search"].available is False
    assert "no está autorizado" in profiles["agentic_search"].unavailable_reason


def test_all_strategy_snapshots_have_stable_valid_topologies() -> None:
    for strategy_id in STRATEGIES:
        first = pipeline_snapshot(strategy_id, "corpus-rev")
        second = pipeline_snapshot(strategy_id, "corpus-rev")
        stage_ids = {stage.id for stage in first.stages}

        assert first == second
        assert first.strategy_id == strategy_id
        assert first.corpus_revision == "corpus-rev"
        assert first.stages[0].id == "query"
        assert all(edge.source in stage_ids and edge.target in stage_ids for edge in first.edges)

    assert [
        stage.id for stage in pipeline_snapshot("agentic_search").stages
    ] == ["query", "agent", "documents", "evidence", "answer"]
    documents = pipeline_snapshot("agentic_search").stages[2]
    assert documents.label == "Documents (SQLite + FTS5)"
    assert documents.provider == "SQLite FTS5"
    dense_documents = pipeline_snapshot("agentic_dense").stages[2]
    assert dense_documents.label == "Documents (Dense)"
    assert dense_documents.provider == f"OpenAI · {OPENAI_EMBED_MODEL}"
    assert dense_documents.location == "remote"
    feedback = next(
        edge
        for edge in pipeline_snapshot("agentic_search").edges
        if (edge.source, edge.target) == ("evidence", "agent")
    )
    assert feedback.label == "iteración"
    assert pipeline_snapshot("hybrid_rrf_cohere").model_dump()["stages"][-2][
        "location"
    ] == "remote"
    openai_dense = pipeline_snapshot("dense_openai")
    assert [stage.id for stage in openai_dense.stages] == ["query", "openai_dense", "top_k"]
    assert openai_dense.stages[1].location == "remote"
    openai_hybrid = pipeline_snapshot("hybrid_rrf_openai")
    assert [stage.id for stage in openai_hybrid.stages] == [
        "query",
        "bm25",
        "openai_dense",
        "rrf",
        "top_k",
    ]


def test_openai_dense_strategy_uses_a_separate_embedding_index(tmp_path) -> None:
    local_embedder = object()
    openai_embedder = object()
    engine = StrategyEngine(
        tmp_path,
        embedder=local_embedder,
        openai_embedder=openai_embedder,
    )

    index_dir, embedder = engine._dense_resources("dense_openai")

    assert index_dir == tmp_path / "dense-openai"
    assert embedder is openai_embedder

    hybrid_index_dir, hybrid_embedder = engine._dense_resources("hybrid_rrf_openai")
    assert hybrid_index_dir == index_dir
    assert hybrid_embedder is openai_embedder


def test_openai_hybrid_search_uses_the_openai_index(tmp_path, monkeypatch) -> None:
    local_embedder = object()
    openai_embedder = SimpleNamespace(last_external_chars=37)
    engine = StrategyEngine(
        tmp_path,
        embedder=local_embedder,
        openai_embedder=openai_embedder,
    )
    engine.database.touch()
    openai_index = tmp_path / "dense-openai"
    openai_index.mkdir()
    for filename in ("dense.manifest.json", "embeddings.f16.npy", "dense.ids.jsonl"):
        (openai_index / filename).touch()
    observed: dict[str, object] = {}

    def candidates(question, candidate_k, dense_index_dir, dense_embedder, dense_stage):
        observed.update(
            question=question,
            candidate_k=candidate_k,
            dense_index_dir=dense_index_dir,
            dense_embedder=dense_embedder,
            dense_stage=dense_stage,
        )
        return []

    monkeypatch.setattr(engine, "_hybrid_candidates", candidates)

    hits, metrics = engine.search("question", "hybrid_rrf_openai")

    assert hits == []
    assert observed == {
        "question": "question",
        "candidate_k": 50,
        "dense_index_dir": openai_index,
        "dense_embedder": openai_embedder,
        "dense_stage": "openai_dense",
    }
    assert metrics["external_context_chars"] == 37
