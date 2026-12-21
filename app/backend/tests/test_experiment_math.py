from __future__ import annotations

import pytest

from rag_calibrator.experiment_math import (
    aggregate_observations,
    candidate_id,
    canonicalize_candidate,
    generate_candidates,
    paired_bootstrap,
    pareto_candidate_ids,
    resolve_optimization_policy,
    search_space,
    select_candidate,
    split_queries,
    successive_halving_rungs,
    weight_sensitivity,
)
from rag_calibrator.experiment_models import ExperimentStrategyMetrics
from rag_calibrator.models import CalibrationWeights, StrategyRunConfig


def _queries(count: int) -> list[dict[str, str]]:
    return [
        {
            "query_id": f"q-{index:03d}",
            "text": f"Question {index}",
            "question_type": ("fact" if index % 3 else "comparison"),
        }
        for index in range(count)
    ]


def _metric(
    candidate: str, strategy: str, quality: float, latency: float
) -> ExperimentStrategyMetrics:
    return ExperimentStrategyMetrics(
        candidate_id=candidate,
        strategy_id=strategy,
        correctness=quality,
        completeness=quality,
        recall_at_10=quality,
        ndcg_at_10=quality,
        latency_p50_ms=latency,
        latency_p95_ms=latency,
        average_tokens=100,
        average_remote_calls=0,
        external_context_chars=0,
        failure_rate=0,
        stability=1,
    )


def test_split_is_stable_stratified_and_keeps_holdout_hidden() -> None:
    first = split_queries(_queries(80), "balanced", seed=7, sample_size=60)
    second = split_queries(list(reversed(_queries(80))), "balanced", seed=7, sample_size=60)

    assert first == second
    assert first["mode"] == "statistical"
    assert len(first["query_ids"]) == 60
    assert not set(first["tuning_query_ids"]).intersection(first["holdout_query_ids"])
    assert set(first["tuning_query_ids"] + first["holdout_query_ids"]) == set(
        first["query_ids"]
    )


def test_split_uses_the_user_selected_sample_size_not_the_agent_mode() -> None:
    split = split_queries(_queries(80), "moderate", sample_size=75)

    assert len(split["query_ids"]) == 75
    assert split["mode"] == "statistical"


def test_small_samples_do_not_claim_statistical_optimization() -> None:
    assert split_queries(_queries(14), "balanced")["mode"] == "baseline"
    assert split_queries(_queries(20), "balanced")["mode"] == "exploratory"


@pytest.mark.parametrize(
    ("questions", "mode", "candidates", "holdout", "repetitions"),
    (
        (1, "baseline", 1, 0.0, 0),
        (14, "baseline", 1, 0.0, 0),
        (15, "exploratory", 2, 0.0, 0),
        (29, "exploratory", 2, 0.0, 0),
        (30, "statistical", 4, 0.25, 2),
        (99, "statistical", 4, 0.25, 2),
        (100, "statistical", 8, 0.30, 3),
    ),
)
def test_automatic_policy_is_derived_only_from_the_selected_question_count(
    questions: int,
    mode: str,
    candidates: int,
    holdout: float,
    repetitions: int,
) -> None:
    policy = resolve_optimization_policy(questions)

    assert policy.question_count == questions
    assert policy.mode == mode
    assert policy.max_candidates_per_strategy == candidates
    assert policy.holdout_fraction == holdout
    assert policy.final_repetitions == repetitions
    assert policy.source == "auto"


def test_candidates_are_canonical_bounded_and_deterministic() -> None:
    baseline = StrategyRunConfig(top_k=10, candidate_k=50)
    candidates = generate_candidates("hybrid_rrf", baseline, 4, seed=3)

    assert len(candidates) == 4
    assert candidates[0].source == "baseline"
    assert len({item.candidate_id for item in candidates}) == 4
    assert all(item.parameters["candidate_k"] >= item.parameters["top_k"] for item in candidates)
    assert candidates == generate_candidates("hybrid_rrf", baseline, 4, seed=3)
    assert canonicalize_candidate("lexical_bm25", baseline) == {"top_k": 10}
    assert candidate_id("lexical_bm25", {"top_k": 10}).startswith("cand_")


def test_candidate_space_is_a_bounded_neighbourhood_of_the_user_baseline() -> None:
    baseline = StrategyRunConfig(top_k=10, candidate_k=50)

    assert search_space("lexical_bm25", baseline)["top_k"] == [5, 8, 10, 13, 15, 20]
    hybrid = search_space("hybrid_rrf", baseline)
    assert hybrid["candidate_k"] == [25, 38, 50, 63, 75, 100]
    agentic = generate_candidates(
        "agentic_search",
        StrategyRunConfig(
            top_k=50,
            agentic_max_tool_calls=20,
            agentic_timeout_seconds=75,
            agentic_token_budget=32_000,
        ),
        8,
    )
    assert all("top_k" not in candidate.parameters for candidate in agentic)
    assert {candidate.parameters["agentic_timeout_seconds"] for candidate in agentic} == {75}


def test_hybrid_candidate_neighbours_never_drop_below_baseline_top_k() -> None:
    baseline = StrategyRunConfig(top_k=20, candidate_k=25)

    hybrid = search_space("hybrid_rrf", baseline)
    candidates = generate_candidates("hybrid_rrf", baseline, 8, seed=3)

    assert 13 not in hybrid["candidate_k"]
    assert all(value >= 20 for value in hybrid["candidate_k"])
    assert all(
        candidate.parameters["candidate_k"] >= candidate.parameters["top_k"]
        for candidate in candidates
    )


def test_successive_halving_only_adds_new_queries() -> None:
    rungs = successive_halving_rungs([f"q-{index}" for index in range(9)])
    assert [len(rung) for rung in rungs] == [3, 5, 9]
    assert set(rungs[0]).issubset(rungs[1])
    assert set(rungs[1]).issubset(rungs[2])


def test_observation_aggregation_preserves_operational_and_repeatability_metrics() -> None:
    observations = [
        {
            "candidate_id": "cand-a",
            "query_id": "q-1",
            "correctness": score,
            "completeness": score,
            "recall_at_10": 1,
            "ndcg_at_10": 1,
            "latency_ms": 10 + repetition,
            "input_tokens": 10,
            "output_tokens": 5,
            "remote_calls": 1,
            "external_context_chars": 20,
            "citations": [],
        }
        for repetition, score in enumerate((0.8, 1.0))
    ]
    result = aggregate_observations("lexical_bm25", observations)

    assert result.observation_count == 2
    assert result.stability == 1
    assert result.repeatability is not None and result.repeatability < 1
    assert result.dispersion is not None and result.dispersion > 0


def test_pareto_selection_and_weight_sensitivity_use_candidate_ids() -> None:
    quality = _metric("cand-quality", "lexical_bm25", 0.95, 100)
    speed = _metric("cand-speed", "dense_local", 0.75, 10)

    assert set(pareto_candidate_ids([quality, speed])) == {"cand-quality", "cand-speed"}
    decision = select_candidate(
        [quality, speed], CalibrationWeights(quality=1, latency=0, cost=0, privacy=0, stability=0)
    )
    assert decision["candidate_id"] == "cand-quality"
    sensitivity = weight_sensitivity([quality, speed])
    assert sensitivity["scenarios"] == 1001
    assert sum(sensitivity["winner_counts"].values()) == 1001


def test_paired_bootstrap_reports_an_inconclusive_overlap() -> None:
    left = [
        {"query_id": f"q-{index}", "correctness": score}
        for index, score in enumerate((1.0, 0.0, 1.0, 0.0))
    ]
    right = [
        {"query_id": f"q-{index}", "correctness": 0.5}
        for index in range(4)
    ]

    result = paired_bootstrap(left, right, samples=1_000, seed=9)

    assert result["paired_queries"] == 4
    assert result["inconclusive"] is True
    assert result["ci95"][0] <= 0 <= result["ci95"][1]


def test_paired_bootstrap_uses_weighted_quality_and_renormalizes_missing_parts() -> None:
    left = [{"query_id": "q-1", "correctness": 1.0, "recall_at_10": 0.0}]
    right = [{"query_id": "q-1", "correctness": 0.0, "recall_at_10": 0.0}]

    result = paired_bootstrap(left, right, samples=10, seed=1)

    assert result["delta"] == pytest.approx(2 / 3)
    assert result["ci95"] == pytest.approx([2 / 3, 2 / 3])
