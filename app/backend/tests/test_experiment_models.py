from __future__ import annotations

import pytest

from rag_calibrator.experiment_models import (
    ApplyRecommendationsRequest,
    ContextSuggestion,
    ExperimentProgress,
    ExperimentRequest,
    ParameterRecommendation,
    UseCaseContext,
    resolve_optimization_policy,
)
from rag_calibrator.models import CalibrationRequest


@pytest.mark.parametrize(
    ("questions", "mode", "candidates", "holdout", "repetitions"),
    [
        (14, "baseline", 1, 0, 0),
        (15, "exploratory", 2, 0, 0),
        (30, "statistical", 4, 0.25, 2),
        (100, "statistical", 8, 0.30, 3),
    ],
)
def test_automatic_policy_is_derived_from_user_question_count(
    questions: int,
    mode: str,
    candidates: int,
    holdout: float,
    repetitions: int,
) -> None:
    policy = resolve_optimization_policy(questions)

    assert policy.mode == mode
    assert policy.question_count == questions
    assert policy.max_candidates_per_strategy == candidates
    assert policy.holdout_fraction == holdout
    assert policy.final_repetitions == repetitions
    assert policy.source == "auto"


def test_experiment_request_defaults_to_auto_but_accepts_legacy_profile() -> None:
    automatic = ExperimentRequest(
        calibration=CalibrationRequest(sample_size=100),
        advisor_model="gpt-5.5",
    )
    legacy = ExperimentRequest(
        calibration=CalibrationRequest(sample_size=100),
        advisor_model="gpt-5.5",
        profile="moderate",
    )

    assert automatic.optimization_mode == "auto"
    assert automatic.profile is None
    assert automatic.resolved_policy.max_candidates_per_strategy == 8
    assert legacy.resolved_policy.source == "legacy_profile"
    assert legacy.resolved_policy.max_candidates_per_strategy == 2


def test_context_acceptance_is_limited_to_returned_allowed_suggestions() -> None:
    suggestion = ContextSuggestion(
        suggestion_id="ctx_quality",
        field="weights.quality",
        current_value=0.5,
        proposed_value=0.7,
        rationale="Prioriza exactitud.",
    )

    context = UseCaseContext(
        original_description="Responder preguntas regulatorias.",
        normalized_summary="Asistente regulatorio.",
        suggestions=[suggestion],
        accepted_suggestion_ids=["ctx_quality"],
        origin="user",
    )

    assert context.accepted_suggestion_ids == ["ctx_quality"]
    with pytest.raises(ValueError, match="Unknown accepted"):
        UseCaseContext.model_validate(
            {**context.model_dump(), "accepted_suggestion_ids": ["invented"]}
        )


def test_recommendation_and_apply_contract_require_real_ids() -> None:
    recommendation = ParameterRecommendation(
        recommendation_id="rec_1",
        strategy_id="lexical_bm25",
        kind="tested_finalist",
        current_parameters={"top_k": 10},
        proposed_parameters={"top_k": 20},
        hypothesis="Más cobertura.",
        reason="Mejoró recall en el benchmark.",
        reason_source="measured_evidence",
        expected_delta={"quality": 0.04},
        ci95={"lower": 0.01, "upper": 0.07},
        evidence_trial_ids=["trial_1"],
        confidence="high",
    )

    assert recommendation.proposed_parameters == {"top_k": 20}
    assert ApplyRecommendationsRequest(recommendation_ids=["rec_1"]).recommendation_ids == ["rec_1"]
    with pytest.raises(ValueError, match="unique"):
        ApplyRecommendationsRequest(recommendation_ids=["rec_1", "rec_1"])


def test_progress_contract_remains_compatible_with_legacy_payloads() -> None:
    progress = ExperimentProgress(
        experiment_id="experiment-1",
        status="running",
        completed_queries=2,
        total_queries=5,
    )

    assert progress.active_strategy_id is None
    assert progress.active_trial_id is None
    assert progress.completed_query_evaluations == 0
    assert progress.max_query_evaluations == 0
    assert progress.strategy_progress == []
