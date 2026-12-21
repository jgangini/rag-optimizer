from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from rag_calibrator.models import (
    AgenticQueryEvidence,
    CalibrationRequest,
    CalibrationWeights,
    PipelineSnapshot,
    Recommendation,
    RunProgress,
    StrategyMetrics,
    StrategyRunConfig,
)
from rag_calibrator.providers import (
    OPENAI_GENERATION_MODEL,
    OpenAIAgenticSearch,
    OpenAIAnswerer,
    OpenAIAnswerJudge,
    cites_document,
)
from rag_calibrator.retrieval import CorpusTools
from rag_calibrator.storage import ProjectStore, validate_project_corpus
from rag_calibrator.strategies import (
    STRATEGIES,
    StrategyEngine,
    list_strategies,
    pipeline_snapshot,
    strategy_profile,
)

RelevanceJudgments = Mapping[str, float] | set[str]


def _graded_relevance(expected: RelevanceJudgments) -> dict[str, float]:
    if isinstance(expected, set):
        return {doc_id: 1.0 for doc_id in expected}
    return {
        str(doc_id): float(relevance)
        for doc_id, relevance in expected.items()
        if float(relevance) > 0
    }


def recall_at_k(expected: RelevanceJudgments, retrieved: Sequence[str], k: int = 10) -> float:
    relevant = _graded_relevance(expected)
    if not relevant:
        raise ValueError("Recall requires at least one relevant document")
    return len(set(retrieved[:k]).intersection(relevant)) / len(relevant)


def ndcg_at_k(expected: RelevanceJudgments, retrieved: Sequence[str], k: int = 10) -> float:
    relevant = _graded_relevance(expected)
    if not relevant:
        raise ValueError("NDCG requires at least one relevant document")
    dcg = sum(
        (2.0 ** relevant.get(doc_id, 0.0) - 1.0) / math.log2(rank + 2)
        for rank, doc_id in enumerate(retrieved[:k])
    )
    ideal = sum(
        (2.0**relevance - 1.0) / math.log2(rank + 2)
        for rank, relevance in enumerate(sorted(relevant.values(), reverse=True)[:k])
    )
    return dcg / ideal


def quality_score(metrics: StrategyMetrics | Mapping[str, object]) -> float | None:
    def component(name: str) -> object:
        return metrics.get(name) if isinstance(metrics, Mapping) else getattr(metrics, name)

    components = (
        (component("correctness"), 0.40),
        (component("completeness"), 0.30),
        (component("recall_at_10"), 0.20),
        (component("ndcg_at_10"), 0.10),
    )
    available = [(value, weight) for value, weight in components if value is not None]
    if not available:
        return None
    total = sum(weight for _value, weight in available)
    return sum(float(value) * weight for value, weight in available) / total


def pareto_front(metrics: Sequence[StrategyMetrics]) -> list[str]:
    viable = [item for item in metrics if quality_score(item) is not None]
    front = []
    for candidate in viable:
        if not any(_dominates(other, candidate) for other in viable if other is not candidate):
            front.append(candidate.strategy_id)
    return sorted(front)


def recommend(
    metrics: Sequence[StrategyMetrics],
    weights: CalibrationWeights,
    *,
    max_p95_ms: float | None = None,
    allow_remote_context: bool = True,
) -> Recommendation:
    excluded: dict[str, list[str]] = {}
    eligible = []
    for item in metrics:
        reasons = []
        if quality_score(item) is None:
            reasons.append("quality metrics unavailable")
        if max_p95_ms is not None and item.latency_p95_ms > max_p95_ms:
            reasons.append(f"p95 latency exceeds {max_p95_ms:.0f} ms")
        profile = STRATEGIES.get(item.strategy_id)
        if profile and profile.remote_context and not allow_remote_context:
            reasons.append("remote context is not allowed")
        if reasons:
            excluded[item.strategy_id] = reasons
        else:
            eligible.append(item)
    if not eligible:
        return Recommendation(
            recommended_strategy=None,
            excluded=excluded,
            rationale="No existe una estrategia factible para las restricciones indicadas.",
        )

    normalized_weights = weights.normalized()
    quality = {item.strategy_id: float(quality_score(item)) for item in eligible}
    latency = _inverse_normalize({item.strategy_id: item.latency_p95_ms for item in eligible})
    cost = _inverse_normalize({item.strategy_id: item.cost_proxy for item in eligible})
    privacy = _inverse_normalize(
        {item.strategy_id: item.external_context_chars for item in eligible}
    )
    scores = {
        item.strategy_id: (
            normalized_weights.quality * quality[item.strategy_id]
            + normalized_weights.latency * latency[item.strategy_id]
            + normalized_weights.cost * cost[item.strategy_id]
            + normalized_weights.privacy * privacy[item.strategy_id]
            + normalized_weights.stability * item.stability
        )
        for item in eligible
    }
    by_id = {item.strategy_id: item for item in eligible}
    ordered = sorted(
        scores,
        key=lambda strategy_id: (
            -scores[strategy_id],
            by_id[strategy_id].latency_p95_ms,
            strategy_id,
        ),
    )
    selected = ordered[0]
    alternative = ordered[1] if len(ordered) > 1 else None
    rationale = (
        f"{selected} obtiene {scores[selected]:.3f} con los pesos y restricciones del proyecto."
    )
    return Recommendation(
        recommended_strategy=selected,
        alternative_strategy=alternative,
        pareto_front=pareto_front(eligible),
        scores={key: round(value, 6) for key, value in scores.items()},
        excluded=excluded,
        rationale=rationale,
    )


def _dominates(left: StrategyMetrics, right: StrategyMetrics) -> bool:
    left_values = (
        float(quality_score(left)),
        -left.latency_p95_ms,
        -left.cost_proxy,
        -left.external_context_chars,
        -left.failure_rate,
    )
    right_values = (
        float(quality_score(right)),
        -right.latency_p95_ms,
        -right.cost_proxy,
        -right.external_context_chars,
        -right.failure_rate,
    )
    return all(a >= b for a, b in zip(left_values, right_values, strict=True)) and any(
        a > b for a, b in zip(left_values, right_values, strict=True)
    )


def _inverse_normalize(values: dict[str, float]) -> dict[str, float]:
    low = min(values.values())
    high = max(values.values())
    if high == low:
        return {key: 1.0 for key in values}
    return {key: 1.0 - (value - low) / (high - low) for key, value in values.items()}


def _external_consent_for(request: CalibrationRequest, strategy_id: str) -> bool:
    profile = STRATEGIES[strategy_id]
    if profile.reranker == "cohere":
        return request.allow_external_reranking
    if profile.agentic:
        return request.allow_agentic_processing
    return True


def _selected_strategies(request: CalibrationRequest) -> list[str]:
    strategies = request.strategies or [
        profile.id
        for profile in list_strategies()
        if profile.available and _external_consent_for(request, profile.id)
    ]
    unknown = [strategy_id for strategy_id in strategies if strategy_id not in STRATEGIES]
    if unknown:
        raise KeyError(f"Unknown calibration strategies: {unknown}")
    unknown_configs = [
        strategy_id for strategy_id in request.strategy_configs if strategy_id not in STRATEGIES
    ]
    if unknown_configs:
        raise KeyError(f"Unknown strategy configurations: {unknown_configs}")
    disallowed_reranking = [
        strategy_id
        for strategy_id in strategies
        if STRATEGIES[strategy_id].reranker == "cohere" and not request.allow_external_reranking
    ]
    if disallowed_reranking:
        raise ValueError(
            "External reranking is not authorized for requested strategies: "
            + ", ".join(disallowed_reranking)
        )
    disallowed_agentic = [
        strategy_id
        for strategy_id in strategies
        if STRATEGIES[strategy_id].agentic and not request.allow_agentic_processing
    ]
    if disallowed_agentic:
        raise ValueError(
            "Agentic processing is not authorized for requested strategies: "
            + ", ".join(disallowed_agentic)
        )
    unavailable = [
        profile
        for strategy_id in strategies
        if not (
            profile := strategy_profile(
                strategy_id,
                allow_remote_context=_external_consent_for(request, strategy_id),
            )
        ).available
    ]
    if unavailable:
        details = "; ".join(
            f"{profile.id}: {profile.unavailable_reason}" for profile in unavailable
        )
        raise ValueError(f"Requested strategies are unavailable: {details}")
    return strategies


class CalibrationService:
    def __init__(
        self,
        store: ProjectStore,
        engine_factory=StrategyEngine,
        agent_factory: Callable[[Path], OpenAIAgenticSearch] | None = None,
        answerer: OpenAIAnswerer | None = None,
        judge: OpenAIAnswerJudge | None = None,
        generation_model: str | None = None,
        evaluation_model: str | None = None,
        evaluation_getter: Callable[[str], dict[str, object] | None] | None = None,
        evaluation_putter: Callable[..., None] | None = None,
    ) -> None:
        self.store = store
        self.engine_factory = engine_factory
        selected_generation_model = (
            generation_model or os.getenv("OPENAI_MODEL") or OPENAI_GENERATION_MODEL
        )
        self.answerer = answerer or OpenAIAnswerer(model_name=selected_generation_model)
        self.judge = judge or OpenAIAnswerJudge(
            model_name=evaluation_model
            or os.getenv("RAG_CALIBRATOR_EVAL_MODEL")
            or selected_generation_model
        )
        self.agent_factory = agent_factory
        self.evaluation_getter = evaluation_getter or getattr(store, "get_answer_evaluation", None)
        self.evaluation_putter = evaluation_putter or getattr(store, "put_answer_evaluation", None)

    def run(
        self,
        project_id: str,
        request: CalibrationRequest,
        should_cancel: Callable[[], bool] | None = None,
        on_progress: Callable[[RunProgress, PipelineSnapshot], None] | None = None,
        *,
        query_ids: Sequence[str] | None = None,
        on_observation: Callable[[dict[str, object]], None] | None = None,
        retrieval_only: bool = False,
    ) -> dict[str, object]:
        project = self.store.get_project(project_id)
        if project.index_revision is None:
            raise ValueError(f"Project is not indexed: {project_id}")
        if getattr(project, "benchmark_status", "ready") != "ready":
            raise ValueError("Calibration requires a corpus with complete evaluation artifacts")
        validate_project_corpus(project, require_current_index=True)
        corpus = Path(project.corpus_path)
        strategies = _selected_strategies(request)
        _validate_retrieval_only(strategies, retrieval_only)
        query_rows = (
            _read_jsonl(self.store.resolve_calibration_sample(project_id, request.evaluation_file))
            if request.evaluation_file
            else _read_bundle_rows(corpus, "queries")
        )
        if query_ids is None:
            queries = _stratified_sample(query_rows, request.sample_size)
        else:
            requested_ids = list(dict.fromkeys(str(query_id) for query_id in query_ids))
            rows_by_id = {str(row["query_id"]): row for row in query_rows}
            missing = [query_id for query_id in requested_ids if query_id not in rows_by_id]
            if missing:
                raise ValueError(
                    "Evaluation sample is missing requested query ids: " + ", ".join(missing[:10])
                )
            queries = [rows_by_id[query_id] for query_id in requested_ids]
        if not queries:
            raise ValueError("Calibration requires at least one evaluation query")
        qrels = _qrels(_read_bundle_rows(corpus, "qrels"))
        gold = _gold(_read_bundle_rows(corpus, "gold"))
        selected_query_ids = [str(query["query_id"]) for query in queries]
        missing_gold = [query_id for query_id in selected_query_ids if query_id not in gold]
        if missing_gold:
            raise ValueError(
                "Evaluation gold is missing selected query ids: " + ", ".join(missing_gold[:10])
            )
        engine = self.engine_factory(self.store.project_dir(project_id) / "index")
        results: list[StrategyMetrics] = []
        agentic_results: list[StrategyMetrics] = []
        agentic_evidence: list[AgenticQueryEvidence] = []
        evaluation_errors: list[dict[str, str]] = []
        for strategy_id in strategies:
            if should_cancel and should_cancel():
                return self._cancelled_result(
                    project, queries, results, agentic_results, agentic_evidence
                )
            snapshot = pipeline_snapshot(strategy_id, project.corpus_revision)
            try:
                measured = self._measure(
                    engine,
                    queries,
                    qrels,
                    strategy_id,
                    request=request,
                    strategy_config=request.strategy_configs.get(strategy_id, StrategyRunConfig()),
                    should_cancel=should_cancel,
                    on_progress=on_progress,
                    snapshot=snapshot,
                    agentic_evidence=agentic_evidence,
                    gold=gold,
                    project_id=project_id,
                    corpus_revision=getattr(project, "corpus_revision", None),
                    evaluation_errors=evaluation_errors,
                    on_observation=on_observation,
                    retrieval_only=retrieval_only,
                )
            except InterruptedError:
                return self._cancelled_result(
                    project, queries, results, agentic_results, agentic_evidence
                )
            if STRATEGIES[strategy_id].agentic:
                agentic_results.append(measured)
            results.append(measured)
        recommendation = (
            Recommendation(
                recommended_strategy=None,
                rationale=(
                    "La evaluación automática quedó incompleta; reanude la calibración "
                    "para obtener una recomendación."
                ),
            )
            if evaluation_errors
            else recommend(
                results,
                request.weights,
                max_p95_ms=request.max_p95_ms,
                # Every selected remote strategy already passed its own consent gate.
                allow_remote_context=True,
            )
        )
        benchmark = {
            "corpus_revision": getattr(project, "corpus_revision", None),
            "query_ids_hash": _query_ids_sha256(queries),
            "generation_model": self.answerer.model_name,
            "evaluation_model": self.judge.model_name,
            "rubric_version": self.judge.rubric_version,
        }
        return {
            "project_id": project_id,
            "schema_version": getattr(project, "schema_version", 1),
            "corpus_revision": getattr(project, "corpus_revision", None),
            "manifest_hashes": getattr(project, "manifest_hashes", None),
            "sample_size": len(queries),
            "metrics": [item.model_dump(mode="json") for item in results],
            "agentic_sample_size": len(queries) if agentic_results else 0,
            "agentic_metrics": [item.model_dump(mode="json") for item in agentic_results],
            "agentic_evidence": [item.model_dump(mode="json") for item in agentic_evidence],
            "incomplete": bool(evaluation_errors),
            "evaluation_errors": evaluation_errors,
            "benchmark": benchmark,
            "benchmark_metadata": {
                **benchmark,
                "query_ids_sha256": benchmark["query_ids_hash"],
                "judge_model": benchmark["evaluation_model"],
            },
            "recommendation": recommendation.model_dump(mode="json"),
        }

    @staticmethod
    def _cancelled_result(
        project: object,
        queries: Sequence[dict[str, object]],
        results: Sequence[StrategyMetrics],
        agentic_results: Sequence[StrategyMetrics],
        agentic_evidence: Sequence[AgenticQueryEvidence],
    ) -> dict[str, object]:
        return {
            "project_id": getattr(project, "id", None),
            "schema_version": getattr(project, "schema_version", 1),
            "corpus_revision": getattr(project, "corpus_revision", None),
            "manifest_hashes": getattr(project, "manifest_hashes", None),
            "sample_size": len(queries),
            "cancelled": True,
            "metrics": [item.model_dump(mode="json") for item in results],
            "agentic_metrics": [item.model_dump(mode="json") for item in agentic_results],
            "agentic_evidence": [item.model_dump(mode="json") for item in agentic_evidence],
        }

    def _measure(
        self,
        engine: StrategyEngine,
        queries: Sequence[dict[str, object]],
        qrels: dict[str, dict[str, float]],
        strategy_id: str,
        *,
        request: CalibrationRequest | None = None,
        strategy_config: StrategyRunConfig | None = None,
        should_cancel: Callable[[], bool] | None = None,
        on_progress: Callable[[RunProgress, PipelineSnapshot], None] | None = None,
        snapshot: PipelineSnapshot | None = None,
        agentic_evidence: list[AgenticQueryEvidence] | None = None,
        gold: Mapping[str, dict[str, object]] | None = None,
        project_id: str | None = None,
        corpus_revision: str | None = None,
        evaluation_errors: list[dict[str, str]] | None = None,
        on_observation: Callable[[dict[str, object]], None] | None = None,
        retrieval_only: bool = False,
    ) -> StrategyMetrics:
        latencies: list[float] = []
        recalls: list[float] = []
        ndcgs: list[float] = []
        correctness_scores: list[float] = []
        completeness_scores: list[float] = []
        failures = 0
        external_chars: list[float] = []
        token_counts: list[float] = []
        remote_call_counts: list[float] = []
        citation_counts: list[float] = []
        tools_used: set[str] = set()
        active_config = strategy_config or StrategyRunConfig()
        profile = STRATEGIES[strategy_id]
        evaluation_gold = None if retrieval_only else gold
        agent = self._agent_for_strategy(engine, strategy_id) if profile.agentic else None
        if agent is not None:
            limits = request or CalibrationRequest()
            agent.max_tool_calls = (
                active_config.agentic_max_tool_calls or limits.agentic_max_tool_calls
            )
            agent.timeout_seconds = (
                active_config.agentic_timeout_seconds or limits.agentic_timeout_seconds
            )
            agent.max_tokens = active_config.agentic_token_budget or limits.agentic_token_budget
            agent.should_cancel = should_cancel
        cohere = getattr(engine, "cohere", None) if strategy_id == "hybrid_rrf_cohere" else None
        active_snapshot = snapshot or pipeline_snapshot(strategy_id)

        def emit(stage_id: str, completed_queries: int) -> None:
            if on_progress:
                on_progress(
                    RunProgress(
                        strategy_id=strategy_id,
                        stage_id=stage_id,
                        completed_queries=completed_queries,
                        total_queries=len(queries),
                    ),
                    active_snapshot,
                )

        previous_callback = getattr(engine, "stage_callback", None)
        engine.stage_callback = lambda stage_id: emit(stage_id, completed)
        if agent is not None:
            agent.stage_callback = lambda stage_id: emit(stage_id, completed)
        completed = 0
        for query in queries:
            if should_cancel and should_cancel():
                engine.stage_callback = previous_callback
                raise InterruptedError("Calibration was cancelled")
            emit("query", completed)
            started = perf_counter()
            remote_calls = 0.0
            retrieval_external_chars = 0
            answer = ""
            retrieved: list[str] = []
            citations: list[object] = []
            evidence: list[dict[str, object]] = []
            trace: list[dict[str, object]] = []
            usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "external_context_chars": 0,
                "remote_calls": 0,
            }
            failure_error: str | None = None
            latency_ms: float | None = None
            recall_score: float | None = None
            ndcg_score: float | None = None
            correctness_score: float | None = None
            completeness_score: float | None = None
            judge_rationale: str | None = None
            observation_external_chars = 0.0
            query_id = str(query["query_id"])
            question = str(query["text"])
            expected = qrels.get(query_id, {})
            if cohere is not None:
                cohere.last_remote_calls = 0
                cohere.last_external_chars = 0
            try:
                if agent is not None:
                    answer, citations, trace, usage = agent.answer(question)
                    retrieved = _agentic_retrieved_ids(trace)
                    evidence = _citation_evidence(citations)
                    citation_counts.append(float(len(citations)))
                    tools_used.update(str(item["tool"]) for item in trace if item.get("tool"))
                    remote_calls = float(usage["remote_calls"])
                else:
                    hits, timings = engine.search(
                        question,
                        strategy_id,
                        top_k=active_config.top_k,
                        candidate_k=active_config.candidate_k,
                    )
                    retrieved = [hit.doc_id for hit in hits]
                    retrieval_external_chars = int(timings["external_context_chars"])
                    answer, usage, evidence = _classic_answer(
                        self.answerer, question, hits, retrieval_only
                    )
                    citation_counts.append(float(len(evidence)))
                    remote_calls = float(getattr(cohere, "last_remote_calls", 0)) + float(
                        usage["remote_calls"]
                    )
                if expected:
                    recall_score = recall_at_k(expected, retrieved)
                    ndcg_score = ndcg_at_k(expected, retrieved)
                    recalls.append(recall_score)
                    ndcgs.append(ndcg_score)
            except InterruptedError:
                engine.stage_callback = previous_callback
                raise
            except Exception as exc:
                latency_ms = (perf_counter() - started) * 1_000
                failure_error = str(exc)
                failures += 1
                if expected:
                    recall_score = 0.0
                    ndcg_score = 0.0
                    recalls.append(recall_score)
                    ndcgs.append(ndcg_score)
                if agent is not None:
                    trace, retrieved, usage = _agentic_failure_state(agent, usage)
                    observation_external_chars = float(usage["external_context_chars"])
                    external_chars.append(observation_external_chars)
                    token_counts.append(float(usage["input_tokens"] + usage["output_tokens"]))
                    remote_calls = float(usage["remote_calls"])
                    citation_counts.append(0.0)
                else:
                    observation_external_chars = float(getattr(cohere, "last_external_chars", 0))
                    external_chars.append(observation_external_chars)
                    token_counts.append(0.0)
                    remote_calls = float(getattr(cohere, "last_remote_calls", 0))
                if evaluation_gold and query_id in evaluation_gold:
                    correctness_score = 0.0
                    completeness_score = 0.0
                    correctness_scores.append(correctness_score)
                    completeness_scores.append(completeness_score)
            else:
                latency_ms = (perf_counter() - started) * 1_000
                observation_external_chars = float(
                    retrieval_external_chars + usage["external_context_chars"]
                )
                external_chars.append(observation_external_chars)
                token_counts.append(float(usage["input_tokens"] + usage["output_tokens"]))
                reference = evaluation_gold.get(query_id) if evaluation_gold else None
                if reference is not None:
                    try:
                        evaluation = self._evaluate_answer(
                            project_id=project_id,
                            corpus_revision=corpus_revision,
                            query_id=query_id,
                            question=question,
                            gold_answer=str(reference.get("gold_answer", "")),
                            answer_facts=[
                                str(item) for item in reference.get("answer_facts", []) or []
                            ],
                            answer=answer,
                            evidence=evidence,
                        )
                        correctness_score = float(evaluation["correctness"])
                        completeness_score = float(evaluation["completeness"])
                        judge_rationale = str(evaluation.get("rationale", ""))
                        correctness_scores.append(correctness_score)
                        completeness_scores.append(completeness_score)
                    except Exception as exc:
                        failures += 1
                        failure_error = f"Answer judge: {exc}"
                        if evaluation_errors is not None:
                            evaluation_errors.append(
                                {
                                    "strategy_id": strategy_id,
                                    "query_id": query_id,
                                    "error": str(exc),
                                }
                            )
            remote_call_counts.append(remote_calls)
            if latency_ms is None:
                latency_ms = (perf_counter() - started) * 1_000
            latencies.append(latency_ms)
            if on_observation is not None:
                on_observation(
                    {
                        "strategy_id": strategy_id,
                        "query_id": query_id,
                        "question_type": str(query.get("question_type") or "unknown"),
                        "retrieved_doc_ids": list(retrieved),
                        "recall_at_10": recall_score,
                        "ndcg_at_10": ndcg_score,
                        "correctness": correctness_score,
                        "completeness": completeness_score,
                        "judge_rationale": judge_rationale,
                        "latency_ms": latency_ms,
                        "input_tokens": int(usage["input_tokens"]),
                        "output_tokens": int(usage["output_tokens"]),
                        "remote_calls": remote_calls,
                        "external_context_chars": observation_external_chars,
                        "citations": [dict(item) for item in evidence],
                        "answer": answer,
                        "error": failure_error,
                    }
                )
            if agent is not None and agentic_evidence is not None:
                agentic_evidence.append(
                    AgenticQueryEvidence.model_validate(
                        {
                            "strategy_id": strategy_id,
                            "query_id": query_id,
                            "answer": answer,
                            "evidence_doc_ids": retrieved,
                            "citations": [
                                {
                                    "doc_id": str(getattr(citation, "doc_id", "")),
                                    "title": str(getattr(citation, "title", "")),
                                    "path": str(getattr(citation, "path", "")),
                                    "source_type": str(getattr(citation, "source_type", "")),
                                    "quote": str(getattr(citation, "quote", "")),
                                }
                                for citation in citations
                            ],
                            "trace": trace,
                            "latency_ms": latency_ms,
                            "input_tokens": int(usage["input_tokens"]),
                            "output_tokens": int(usage["output_tokens"]),
                            "remote_calls": int(usage["remote_calls"]),
                            "external_context_chars": int(usage["external_context_chars"]),
                            "error": failure_error,
                        }
                    )
                )
            completed += 1
            emit("answer" if agent is not None else "top_k", completed)
        engine.stage_callback = previous_callback
        return StrategyMetrics(
            strategy_id=strategy_id,
            correctness=(fmean(correctness_scores) if correctness_scores else None),
            completeness=(fmean(completeness_scores) if completeness_scores else None),
            recall_at_10=fmean(recalls) if recalls else None,
            ndcg_at_10=fmean(ndcgs) if ndcgs else None,
            latency_p50_ms=float(np.percentile(latencies, 50)),
            latency_p95_ms=float(np.percentile(latencies, 95)),
            average_tokens=fmean(token_counts),
            average_remote_calls=fmean(remote_call_counts),
            external_context_chars=fmean(external_chars),
            failure_rate=failures / len(queries),
            stability=1.0 - failures / len(queries),
            tools_used=sorted(tools_used),
            average_citations=fmean(citation_counts) if citation_counts else 0,
        )

    def _evaluate_answer(
        self,
        *,
        project_id: str | None,
        corpus_revision: str | None,
        query_id: str,
        question: str,
        gold_answer: str,
        answer_facts: Sequence[str],
        answer: str,
        evidence: Sequence[dict[str, object]],
    ) -> dict[str, object]:
        cache_key = _evaluation_cache_key(
            corpus_revision=corpus_revision,
            query_id=query_id,
            question=question,
            gold_answer=gold_answer,
            answer_facts=answer_facts,
            answer=answer,
            evidence=evidence,
            judge_model=self.judge.model_name,
            rubric_version=self.judge.rubric_version,
        )
        cached = self.evaluation_getter(cache_key) if self.evaluation_getter else None
        if cached is not None:
            return _validated_evaluation(cached)
        result = _validated_evaluation(
            self.judge.evaluate(
                question=question,
                gold_answer=gold_answer,
                answer_facts=answer_facts,
                answer=answer,
                evidence=evidence,
            )
        )
        if self.evaluation_putter:
            self.evaluation_putter(
                cache_key,
                project_id=project_id,
                corpus_revision=corpus_revision,
                query_id=query_id,
                answer_hash=hashlib.sha256(answer.encode("utf-8")).hexdigest(),
                judge_model=self.judge.model_name,
                rubric_version=self.judge.rubric_version,
                result=result,
            )
        return result

    def _agent_for_strategy(self, engine: StrategyEngine, strategy_id: str) -> OpenAIAgenticSearch:
        if self.agent_factory is not None:
            return self.agent_factory(engine.database)
        dense = strategy_id == "agentic_dense"
        return OpenAIAgenticSearch(
            tools=CorpusTools(
                engine.database,
                dense_index_dir=engine.index_dir / "dense-openai" if dense else None,
                dense_embed=engine.openai_embedder.embed if dense else None,
            ),
            model_name=self.answerer.model_name,
            client=self.answerer.client,
        )


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _validate_retrieval_only(
    strategies: Sequence[str], retrieval_only: bool
) -> None:
    if retrieval_only and any(STRATEGIES[item].agentic for item in strategies):
        raise ValueError("Agentic strategies do not support retrieval-only trials")


def _read_bundle_rows(corpus: Path, artifact: str) -> list[dict[str, object]]:
    from rag_calibrator.corpus_io import read_rows

    return read_rows(corpus, artifact)  # type: ignore[arg-type, return-value]


def _qrels(rows: Iterable[dict[str, object]]) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        query_id = str(row["query_id"])
        doc_id = str(row["doc_id"])
        relevance = float(row.get("relevance", 1))
        output[query_id][doc_id] = max(relevance, output[query_id].get(doc_id, 0.0))
    return output


def _gold(rows: Iterable[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {str(row["query_id"]): row for row in rows}


def _query_ids_sha256(queries: Sequence[dict[str, object]]) -> str:
    value = json.dumps(
        [str(query["query_id"]) for query in queries],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _evaluation_cache_key(
    *,
    corpus_revision: str | None,
    query_id: str,
    question: str,
    gold_answer: str,
    answer_facts: Sequence[str],
    answer: str,
    evidence: Sequence[dict[str, object]],
    judge_model: str,
    rubric_version: str,
) -> str:
    payload = {
        "corpus_revision": corpus_revision,
        "query_id": query_id,
        "question": question,
        "gold_answer": gold_answer,
        "answer_facts": list(answer_facts),
        "answer": answer,
        "evidence": list(evidence),
        "judge_model": judge_model,
        "rubric_version": rubric_version,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validated_evaluation(result: Mapping[str, object]) -> dict[str, object]:
    value = dict(result)
    for field_name in ("correctness", "completeness"):
        score = value.get(field_name)
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"Cached answer evaluation has invalid {field_name}")
        if not 0 <= float(score) <= 1:
            raise ValueError(f"Cached answer evaluation has out-of-range {field_name}")
        value[field_name] = float(score)
    return value


def _agentic_retrieved_ids(trace: Sequence[dict[str, object]]) -> list[str]:
    document_ids = []
    for item in trace:
        if item.get("tool") != "read_document" or item.get("success") is not True:
            continue
        document_id = str(item.get("document_id", ""))
        if document_id and document_id not in document_ids:
            document_ids.append(document_id)
    return document_ids


def _agentic_failure_state(
    agent: object, default_usage: dict[str, int]
) -> tuple[list[dict[str, object]], list[str], dict[str, int]]:
    partial_trace = getattr(agent, "last_trace", [])
    trace = list(partial_trace) if isinstance(partial_trace, list) else []
    usage = dict(default_usage)
    partial_usage = getattr(agent, "last_usage", {})
    if isinstance(partial_usage, dict):
        for key in usage:
            value = partial_usage.get(key)
            if isinstance(value, int) and value >= 0:
                usage[key] = value
    return trace, _agentic_retrieved_ids(trace), usage


def _citation_evidence(citations: Sequence[object]) -> list[dict[str, object]]:
    return [
        {
            "doc_id": str(getattr(citation, "doc_id", "")),
            "title": str(getattr(citation, "title", "")),
            "quote": str(getattr(citation, "quote", ""))[:4_000],
        }
        for citation in citations
        if getattr(citation, "doc_id", None)
    ]


def _classic_answer(
    answerer: object,
    question: str,
    hits: Sequence[object],
    retrieval_only: bool,
) -> tuple[str, dict[str, int], list[dict[str, object]]]:
    if retrieval_only:
        return (
            "",
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "external_context_chars": 0,
                "remote_calls": 0,
            },
            [],
        )
    answer, usage = answerer.answer(question, hits)  # type: ignore[attr-defined]
    return answer, usage, _hit_evidence(answer, hits)


def _hit_evidence(answer: str, hits: Sequence[object]) -> list[dict[str, object]]:
    return [
        {
            "doc_id": str(getattr(hit, "doc_id", "")),
            "title": str(getattr(hit, "title", "")),
            "quote": str(getattr(hit, "text", ""))[:4_000],
        }
        for hit in hits
        if cites_document(answer, str(getattr(hit, "doc_id", "")))
    ]


def _stratified_sample(
    queries: Sequence[dict[str, object]], sample_size: int
) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for query in sorted(queries, key=lambda item: str(item["query_id"])):
        groups[str(query.get("question_type", "unknown"))].append(query)
    selected = []
    while len(selected) < min(sample_size, len(queries)):
        progressed = False
        for category in sorted(groups):
            if groups[category] and len(selected) < sample_size:
                selected.append(groups[category].pop(0))
                progressed = True
        if not progressed:
            break
    return selected
