from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_calibrator import calibration as calibration_module
from rag_calibrator.calibration import (
    CalibrationService,
    ndcg_at_k,
    pareto_front,
    recall_at_k,
    recommend,
)
from rag_calibrator.models import (
    CalibrationRequest,
    CalibrationWeights,
    StrategyMetrics,
    StrategyRunConfig,
)


class FakeAnswerer:
    model_name = "generator-model"
    client = None

    def __init__(self) -> None:
        self.calls = 0

    def answer(self, _question: str, hits: list[object]):
        self.calls += 1
        doc_id = str(getattr(hits[0], "doc_id", "")) if hits else ""
        return (
            f"answer [{doc_id}]" if doc_id else "no evidence",
            {
                "input_tokens": 8,
                "output_tokens": 2,
                "external_context_chars": 25 if hits else 0,
                "remote_calls": 1 if hits else 0,
            },
        )


class FakeJudge:
    model_name = "judge-model"
    rubric_version = "test-rubric-v1"

    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, **_kwargs: object) -> dict[str, object]:
        self.calls += 1
        return {"correctness": 0.8, "completeness": 0.6}


def test_agentic_dense_calibration_uses_openai_dense_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {}

    class CapturingTools:
        def __init__(self, database: Path, **kwargs: object) -> None:
            observed["database"] = database
            observed.update(kwargs)

    class Agent:
        def __init__(self, **_kwargs: object) -> None:
            pass

    monkeypatch.setattr(calibration_module, "CorpusTools", CapturingTools)
    monkeypatch.setattr(calibration_module, "OpenAIAgenticSearch", Agent)

    def embed(*_args: object) -> list[object]:
        return []

    openai_embedder = SimpleNamespace(embed=embed)
    engine = SimpleNamespace(
        database=tmp_path / "documents.sqlite",
        index_dir=tmp_path / "index",
        openai_embedder=openai_embedder,
    )

    CalibrationService(store=object(), answerer=FakeAnswerer())._agent_for_strategy(
        engine, "agentic_dense"
    )

    assert observed["database"] == engine.database
    assert observed["dense_index_dir"] == engine.index_dir / "dense-openai"
    assert observed["dense_embed"] is embed


def _metrics(
    strategy_id: str,
    recall: float,
    ndcg: float,
    latency: float,
    external: float,
    *,
    remote_calls: float = 0,
    tokens: float = 0,
) -> StrategyMetrics:
    return StrategyMetrics(
        strategy_id=strategy_id,
        recall_at_10=recall,
        ndcg_at_10=ndcg,
        latency_p50_ms=latency * 0.8,
        latency_p95_ms=latency,
        average_tokens=tokens,
        average_remote_calls=remote_calls,
        external_context_chars=external,
    )


def test_retrieval_metrics() -> None:
    expected = {"a", "b"}

    assert recall_at_k(expected, ["a", "x", "b"], 2) == 0.5
    assert ndcg_at_k(expected, ["a", "x", "b"], 3) == pytest.approx(
        (1 + 1 / 2) / (1 + 1 / 1.584962500721156)
    )
    assert ndcg_at_k({"a": 1, "b": 3}, ["a", "b"], 2) < ndcg_at_k({"a": 1, "b": 3}, ["b", "a"], 2)


def test_recommendation_applies_privacy_constraint_before_scoring() -> None:
    local = _metrics("hybrid_rrf", 0.8, 0.8, 120, 0)
    remote = _metrics("hybrid_rrf_cohere", 0.95, 0.95, 100, 50_000)

    result = recommend([local, remote], CalibrationWeights(), allow_remote_context=False)

    assert result.recommended_strategy == "hybrid_rrf"
    assert "hybrid_rrf_cohere" in result.excluded


def test_pareto_front_keeps_non_dominated_tradeoffs() -> None:
    quality = _metrics("hybrid_rrf_cohere", 0.95, 0.95, 180, 50_000)
    local = _metrics("hybrid_rrf", 0.80, 0.80, 90, 0)
    dominated = _metrics("dense_local", 0.70, 0.70, 200, 10_000)

    assert pareto_front([quality, local, dominated]) == [
        "hybrid_rrf",
        "hybrid_rrf_cohere",
    ]


def test_cost_proxy_distinguishes_remote_reranking_without_token_usage() -> None:
    local = _metrics("hybrid_rrf", 0.8, 0.8, 100, 0)
    remote = _metrics("hybrid_rrf_cohere", 0.8, 0.8, 100, 0, remote_calls=1, tokens=0)

    result = recommend(
        [local, remote],
        CalibrationWeights(quality=0, latency=0, cost=1, privacy=0, stability=0),
    )

    assert local.cost_proxy == 0
    assert remote.cost_proxy == 1
    assert remote.model_dump()["cost_proxy"] == 1
    assert result.recommended_strategy == "hybrid_rrf"
    assert pareto_front([local, remote]) == ["hybrid_rrf"]


def test_agentic_strategy_can_be_measured_when_explicitly_requested() -> None:
    class FakeAgent:
        def answer(self, question: str):
            assert question == "question"
            return (
                "answer",
                [SimpleNamespace(doc_id="a")],
                [
                    {
                        "tool": "read_document",
                        "document_id": "a",
                        "success": True,
                    }
                ],
                {
                    "input_tokens": 8,
                    "output_tokens": 2,
                    "external_context_chars": 25,
                    "remote_calls": 3,
                },
            )

    service = CalibrationService(store=object(), agent_factory=lambda _database: FakeAgent())
    engine = SimpleNamespace(database=Path("documents.sqlite"))

    metrics = service._measure(
        engine,
        [{"query_id": "q1", "text": "question"}],
        {"q1": {"a"}},
        "agentic_dense",
    )

    assert metrics.recall_at_10 == 1
    assert metrics.average_tokens == 10
    assert metrics.average_remote_calls == 3
    assert metrics.cost_proxy == 3.01
    assert metrics.external_context_chars == 25


def test_agentic_limits_and_progress_are_applied_to_each_query() -> None:
    progress = []
    evidence = []

    class FakeAgent:
        def answer(self, question: str):
            assert question == "question"
            assert self.max_tool_calls == 7
            assert self.timeout_seconds == 9
            assert self.max_tokens == 12_345
            self.stage_callback("agent")
            self.stage_callback("tools")
            self.stage_callback("evidence")
            self.stage_callback("answer")
            return (
                "answer",
                [SimpleNamespace(doc_id="a")],
                [
                    {"tool": "search_documents"},
                    {
                        "tool": "read_document",
                        "document_id": "a",
                        "success": True,
                    },
                ],
                {
                    "input_tokens": 8,
                    "output_tokens": 2,
                    "external_context_chars": 25,
                    "remote_calls": 3,
                },
            )

    service = CalibrationService(store=object(), agent_factory=lambda _database: FakeAgent())
    metrics = service._measure(
        SimpleNamespace(database=Path("documents.sqlite")),
        [{"query_id": "q1", "text": "question"}],
        {"q1": {"a"}},
        "agentic_dense",
        request=CalibrationRequest(
            agentic_max_tool_calls=7,
            agentic_timeout_seconds=9,
            agentic_token_budget=12_345,
        ),
        on_progress=lambda state, snapshot: progress.append((state, snapshot)),
        agentic_evidence=evidence,
    )

    assert metrics.tools_used == ["read_document", "search_documents"]
    assert metrics.average_citations == 1
    assert progress[0][0].stage_id == "query"
    assert progress[-1][0].stage_id == "answer"
    assert progress[-1][0].completed_queries == 1
    assert progress[-1][1].strategy_id == "agentic_dense"
    assert evidence[0].strategy_id == "agentic_dense"
    assert evidence[0].query_id == "q1"
    assert evidence[0].answer == "answer"
    assert evidence[0].citations[0].doc_id == "a"
    assert evidence[0].remote_calls == 3
    assert evidence[0].cost_proxy == 3.01


def test_agentic_failure_counts_zero_quality_and_preserves_partial_usage() -> None:
    evidence = []

    class FailingAgent:
        last_trace = [
            {
                "tool": "read_document",
                "document_id": "a",
                "success": True,
            }
        ]
        last_usage = {
            "input_tokens": 30_000,
            "output_tokens": 2_000,
            "external_context_chars": 200,
            "remote_calls": 4,
        }

        def answer(self, _question: str):
            raise RuntimeError("Agentic execution exceeded its token budget")

    metrics = CalibrationService(
        store=object(), agent_factory=lambda _database: FailingAgent()
    )._measure(
        SimpleNamespace(database=Path("documents.sqlite")),
        [{"query_id": "q1", "text": "question"}],
        {"q1": {"a"}},
        "agentic_search",
        gold={"q1": {"gold_answer": "answer", "answer_facts": []}},
        agentic_evidence=evidence,
    )

    assert metrics.correctness == 0
    assert metrics.completeness == 0
    assert metrics.recall_at_10 == 0
    assert metrics.ndcg_at_10 == 0
    assert metrics.failure_rate == 1
    assert metrics.stability == 0
    assert metrics.average_tokens == 32_000
    assert metrics.average_remote_calls == 4
    assert metrics.external_context_chars == 200
    assert metrics.cost_proxy == 36
    assert evidence[0].evidence_doc_ids == ["a"]
    assert evidence[0].input_tokens == 30_000
    assert evidence[0].output_tokens == 2_000
    assert evidence[0].remote_calls == 4
    assert evidence[0].error == "Agentic execution exceeded its token budget"


def test_agentic_calibration_uses_the_full_selected_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "configured")
    (tmp_path / "corpus.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text(
        "".join(
            json.dumps({"query_id": f"q{index}", "text": "question"}) + "\n" for index in range(10)
        ),
        encoding="utf-8",
    )
    (tmp_path / "qrels.jsonl").write_text(
        "".join(json.dumps({"query_id": f"q{index}", "doc_id": "a"}) + "\n" for index in range(10)),
        encoding="utf-8",
    )
    (tmp_path / "gold.jsonl").write_text(
        "".join(
            json.dumps({"query_id": f"q{index}", "gold_answer": "answer", "answer_facts": []})
            + "\n"
            for index in range(10)
        ),
        encoding="utf-8",
    )

    class FakeStore:
        def get_project(self, _project_id: str):
            return SimpleNamespace(
                id="project",
                index_revision="index-rev",
                corpus_revision="corpus-rev",
                corpus_path=str(tmp_path),
            )

        def project_dir(self, _project_id: str) -> Path:
            return tmp_path

    class FakeAgent:
        calls = 0

        def answer(self, _question: str):
            self.calls += 1
            return (
                "answer",
                [SimpleNamespace(doc_id="a")],
                [],
                {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "external_context_chars": 1,
                    "remote_calls": 1,
                },
            )

    agent = FakeAgent()
    result = CalibrationService(
        FakeStore(),
        engine_factory=lambda _path: SimpleNamespace(database=tmp_path / "index.sqlite"),
        agent_factory=lambda _database: agent,
        judge=FakeJudge(),
    ).run(
        "project",
        CalibrationRequest(
            strategies=["agentic_search"],
            sample_size=10,
            allow_agentic_processing=True,
        ),
    )

    assert agent.calls == 10
    assert result["agentic_sample_size"] == 10
    assert len(result["metrics"]) == 1
    assert len(result["agentic_metrics"]) == 1


def test_cohere_measurement_uses_provider_call_counter() -> None:
    class FakeEngine:
        database = Path("documents.sqlite")
        cohere = SimpleNamespace(last_remote_calls=0)

        def search(self, question: str, strategy_id: str, top_k: int, *, candidate_k: int):
            assert (question, strategy_id, top_k) == ("question", "hybrid_rrf_cohere", 7)
            assert candidate_k == 30
            self.cohere.last_remote_calls = 1
            return [SimpleNamespace(doc_id="a")], {"external_context_chars": 25}

    service = CalibrationService(store=object(), answerer=FakeAnswerer())
    metrics = service._measure(
        FakeEngine(),
        [{"query_id": "q1", "text": "question"}],
        {"q1": {"a"}},
        "hybrid_rrf_cohere",
        strategy_config=StrategyRunConfig(top_k=7, candidate_k=30),
    )

    assert metrics.average_tokens == 10
    assert metrics.average_remote_calls == 2
    assert metrics.cost_proxy == 2.01


def test_retrieval_only_measurement_skips_answer_generation_and_judge() -> None:
    class RetrievalEngine:
        stage_callback = None

        def search(self, _question: str, _strategy_id: str, top_k: int, *, candidate_k: int):
            assert (top_k, candidate_k) == (10, 50)
            return [SimpleNamespace(doc_id="a")], {"external_context_chars": 0}

    class ForbiddenAnswerer:
        model_name = "forbidden"

        def answer(self, *_args, **_kwargs):
            raise AssertionError("retrieval-only trials must not generate an answer")

    observations: list[dict[str, object]] = []
    metrics = CalibrationService(store=object(), answerer=ForbiddenAnswerer())._measure(
        RetrievalEngine(),
        [{"query_id": "q1", "text": "question", "question_type": "fact"}],
        {"q1": {"a": 1.0}},
        "lexical_bm25",
        gold={"q1": {"gold_answer": "answer", "answer_facts": []}},
        retrieval_only=True,
        on_observation=observations.append,
    )

    assert metrics.recall_at_10 == 1
    assert metrics.correctness is None
    assert metrics.average_tokens == 0
    assert observations[0]["answer"] == ""
    assert observations[0]["correctness"] is None


def test_failed_evaluable_query_counts_as_zero_quality_and_preserves_egress() -> None:
    class FakeEngine:
        database = Path("documents.sqlite")
        cohere = SimpleNamespace(last_remote_calls=0, last_external_chars=0)

        def search(self, _question: str, _strategy_id: str, top_k: int, *, candidate_k: int):
            assert top_k == 10
            assert candidate_k == 50
            self.cohere.last_remote_calls = 1
            self.cohere.last_external_chars = 321
            raise RuntimeError("remote rate limit")

    metrics = CalibrationService(store=object())._measure(
        FakeEngine(),
        [{"query_id": "q1", "text": "question"}],
        {"q1": {"a"}},
        "hybrid_rrf_cohere",
    )

    assert metrics.recall_at_10 == 0
    assert metrics.ndcg_at_10 == 0
    assert metrics.failure_rate == 1
    assert metrics.average_remote_calls == 1
    assert metrics.external_context_chars == 321


def test_calibration_never_runs_remote_strategy_without_reranking_consent(
    tmp_path: Path,
) -> None:
    (tmp_path / "corpus.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text(
        json.dumps({"query_id": "q1", "text": "question"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "qrels.jsonl").write_text(
        json.dumps({"query_id": "q1", "doc_id": "a"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "gold.jsonl").write_text(
        json.dumps({"query_id": "q1", "gold_answer": "answer", "answer_facts": []}) + "\n",
        encoding="utf-8",
    )

    class FakeStore:
        def get_project(self, _project_id: str):
            return SimpleNamespace(index_revision="rev", corpus_path=str(tmp_path))

        def project_dir(self, _project_id: str) -> Path:
            raise AssertionError("engine must not be created for a disallowed strategy")

    service = CalibrationService(FakeStore())

    with pytest.raises(ValueError, match="External reranking is not authorized"):
        service.run(
            "project",
            CalibrationRequest(strategies=["hybrid_rrf_cohere"]),
        )


def test_calibration_uses_exact_sample_and_rejects_missing_queries(tmp_path: Path) -> None:
    (tmp_path / "corpus.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text(
        "".join(
            json.dumps({"query_id": f"q{index}", "text": "question"}) + "\n" for index in range(2)
        ),
        encoding="utf-8",
    )
    (tmp_path / "qrels.jsonl").write_text(
        "".join(json.dumps({"query_id": f"q{index}", "doc_id": "a"}) + "\n" for index in range(2)),
        encoding="utf-8",
    )
    (tmp_path / "gold.jsonl").write_text(
        "".join(
            json.dumps({"query_id": f"q{index}", "gold_answer": "answer", "answer_facts": []})
            + "\n"
            for index in range(2)
        ),
        encoding="utf-8",
    )

    class FakeStore:
        def get_project(self, _project_id: str):
            return SimpleNamespace(
                id="project",
                index_revision="revision",
                corpus_revision="corpus-revision",
                corpus_path=str(tmp_path),
            )

        def project_dir(self, _project_id: str) -> Path:
            return tmp_path

    class FakeEngine:
        database = tmp_path / "documents.sqlite"
        calls = 0

        def search(self, _question: str, _strategy_id: str, top_k: int, *, candidate_k: int):
            assert (top_k, candidate_k) == (10, 50)
            self.calls += 1
            return [SimpleNamespace(doc_id="a")], {"external_context_chars": 0}

    engine = FakeEngine()
    answerer = FakeAnswerer()
    service = CalibrationService(
        FakeStore(),
        engine_factory=lambda _path: engine,
        answerer=answerer,
        judge=FakeJudge(),
    )
    result = service.run(
        "project",
        CalibrationRequest(strategies=["lexical_bm25"], sample_size=2),
    )

    assert engine.calls == 2
    assert answerer.calls == 2
    assert result["sample_size"] == 2
    result = service.run(
        "project",
        CalibrationRequest(strategies=["lexical_bm25"], sample_size=3),
    )
    assert result["sample_size"] == 2


def test_calibration_allows_gold_only_queries_without_qrels(tmp_path: Path) -> None:
    (tmp_path / "corpus.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text(
        json.dumps({"query_id": "q1", "text": "question", "question_type": "info_not_found"})
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "qrels.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "gold.jsonl").write_text(
        json.dumps({"query_id": "q1", "gold_answer": "insufficient evidence", "answer_facts": []})
        + "\n",
        encoding="utf-8",
    )

    class FakeStore:
        def get_project(self, _project_id: str):
            return SimpleNamespace(
                id="project",
                index_revision="revision",
                corpus_revision="corpus-revision",
                corpus_path=str(tmp_path),
            )

        def project_dir(self, _project_id: str) -> Path:
            return tmp_path

    class FakeEngine:
        database = tmp_path / "documents.sqlite"

        def search(self, _question: str, _strategy_id: str, top_k: int, *, candidate_k: int):
            assert (top_k, candidate_k) == (10, 50)
            return [], {"external_context_chars": 0}

    observations: list[dict[str, object]] = []
    result = CalibrationService(
        FakeStore(),
        engine_factory=lambda _path: FakeEngine(),
        answerer=FakeAnswerer(),
        judge=FakeJudge(),
    ).run(
        "project",
        CalibrationRequest(strategies=["lexical_bm25"], sample_size=1),
        query_ids=["q1"],
        on_observation=observations.append,
    )

    assert result["metrics"][0]["recall_at_10"] is None
    assert result["metrics"][0]["ndcg_at_10"] is None
    assert result["metrics"][0]["correctness"] == pytest.approx(0.8)
    assert observations[0]["recall_at_10"] is None


def test_selected_dense_api_strategy_remains_eligible_for_recommendation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "configured")
    for filename, row in {
        "corpus.jsonl": {},
        "queries.jsonl": {"query_id": "q1", "text": "question"},
        "qrels.jsonl": {"query_id": "q1", "doc_id": "a", "relevance": 1},
        "gold.jsonl": {
            "query_id": "q1",
            "gold_answer": "answer",
            "answer_facts": ["fact"],
        },
    }.items():
        (tmp_path / filename).write_text(json.dumps(row) + "\n", encoding="utf-8")

    class FakeStore:
        def get_project(self, _project_id: str):
            return SimpleNamespace(
                id="project",
                index_revision="index",
                corpus_revision="revision",
                corpus_path=str(tmp_path),
                benchmark_status="ready",
            )

        def project_dir(self, _project_id: str) -> Path:
            return tmp_path

    class FakeEngine:
        database = tmp_path / "documents.sqlite"

        def search(self, *_args: object, **_kwargs: object):
            return [SimpleNamespace(doc_id="a", title="A", text="fact", source_type="test")], {
                "external_context_chars": 4
            }

    result = CalibrationService(
        FakeStore(),
        engine_factory=lambda _path: FakeEngine(),
        answerer=FakeAnswerer(),
        judge=FakeJudge(),
    ).run(
        "project",
        CalibrationRequest(strategies=["dense_openai"], sample_size=1),
    )

    assert result["recommendation"]["recommended_strategy"] == "dense_openai"
    assert "dense_openai" not in result["recommendation"]["excluded"]


def test_answer_judgments_are_cached_and_averaged() -> None:
    cache: dict[str, dict[str, object]] = {}
    puts: list[dict[str, object]] = []
    judge = FakeJudge()

    def put(cache_key: str, **kwargs: object) -> None:
        puts.append({"cache_key": cache_key, **kwargs})
        cache[cache_key] = dict(kwargs["result"])  # type: ignore[arg-type]

    class FakeEngine:
        database = Path("documents.sqlite")

        def search(self, _question: str, _strategy_id: str, top_k: int, *, candidate_k: int):
            assert (top_k, candidate_k) == (10, 50)
            return [SimpleNamespace(doc_id="a", title="A", text="fact", source_type="test")], {
                "external_context_chars": 0
            }

    service = CalibrationService(
        store=object(),
        answerer=FakeAnswerer(),
        judge=judge,
        evaluation_getter=cache.get,
        evaluation_putter=put,
    )
    kwargs = {
        "gold": {"q1": {"gold_answer": "answer", "answer_facts": ["fact"]}},
        "project_id": "project",
        "corpus_revision": "revision",
    }
    first = service._measure(
        FakeEngine(),
        [{"query_id": "q1", "text": "question"}],
        {"q1": {"a": 2}},
        "lexical_bm25",
        **kwargs,
    )
    second = service._measure(
        FakeEngine(),
        [{"query_id": "q1", "text": "question"}],
        {"q1": {"a": 2}},
        "lexical_bm25",
        **kwargs,
    )

    assert first.correctness == second.correctness == 0.8
    assert first.completeness == second.completeness == 0.6
    assert judge.calls == 1
    assert len(puts) == 1
    assert puts[0]["judge_model"] == "judge-model"


def test_agentic_recall_uses_successful_read_order_instead_of_final_citations() -> None:
    class FakeAgent:
        def answer(self, _question: str):
            return (
                "answer",
                [SimpleNamespace(doc_id="b")],
                [
                    {
                        "tool": "read_document",
                        "document_id": "missing",
                        "success": False,
                    },
                    {"tool": "read_document", "document_id": "a", "success": True},
                    {"tool": "read_document", "document_id": "b", "success": True},
                ],
                {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "external_context_chars": 1,
                    "remote_calls": 1,
                },
            )

    metrics = CalibrationService(
        store=object(), agent_factory=lambda _database: FakeAgent()
    )._measure(
        SimpleNamespace(database=Path("documents.sqlite")),
        [{"query_id": "q1", "text": "question"}],
        {"q1": {"a": 3}},
        "agentic_search",
    )

    assert metrics.recall_at_10 == 1
    assert metrics.ndcg_at_10 == 1


def test_exploratory_corpus_is_blocked_inside_calibration_service() -> None:
    store = SimpleNamespace(
        get_project=lambda _project_id: SimpleNamespace(
            index_revision="index", benchmark_status="exploratory"
        )
    )

    with pytest.raises(ValueError, match="complete evaluation artifacts"):
        CalibrationService(store).run("project", CalibrationRequest())


def test_judge_failure_marks_run_incomplete_and_suppresses_recommendation(
    tmp_path: Path,
) -> None:
    for filename, row in {
        "corpus.jsonl": {},
        "queries.jsonl": {"query_id": "q1", "text": "question"},
        "qrels.jsonl": {"query_id": "q1", "doc_id": "a", "relevance": 1},
        "gold.jsonl": {
            "query_id": "q1",
            "gold_answer": "answer",
            "answer_facts": ["fact"],
        },
    }.items():
        (tmp_path / filename).write_text(json.dumps(row) + "\n", encoding="utf-8")

    class FailingJudge(FakeJudge):
        def evaluate(self, **_kwargs: object) -> dict[str, object]:
            raise RuntimeError("judge unavailable")

    class FakeStore:
        def get_project(self, _project_id: str):
            return SimpleNamespace(
                id="project",
                index_revision="index",
                corpus_revision="revision",
                corpus_path=str(tmp_path),
                benchmark_status="ready",
            )

        def project_dir(self, _project_id: str) -> Path:
            return tmp_path

    class FakeEngine:
        database = tmp_path / "documents.sqlite"

        def search(self, *_args: object, **_kwargs: object):
            return [SimpleNamespace(doc_id="a", title="A", text="fact")], {
                "external_context_chars": 0
            }

    observations = []
    result = CalibrationService(
        FakeStore(),
        engine_factory=lambda _path: FakeEngine(),
        answerer=FakeAnswerer(),
        judge=FailingJudge(),
    ).run(
        "project",
        CalibrationRequest(strategies=["lexical_bm25"], sample_size=1),
        on_observation=observations.append,
    )

    assert observations[0]["error"] == "Answer judge: judge unavailable"
    assert observations[0]["correctness"] is None
    assert result["metrics"][0]["failure_rate"] == 1
    assert result["incomplete"] is True
    assert result["evaluation_errors"][0]["query_id"] == "q1"
    assert result["recommendation"]["recommended_strategy"] is None
