from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_calibrator.models import (
    CalibrationRequest,
    CalibrationWeights,
    ChatComparisonRequest,
    ChatRequest,
    StrategyRunConfig,
)


def test_calibration_weights_are_normalized() -> None:
    weights = CalibrationWeights(quality=5, latency=2, cost=1.5, privacy=1, stability=0.5)
    normalized = weights.normalized()

    assert sum(normalized.model_dump().values()) == pytest.approx(1)
    assert normalized.quality == pytest.approx(0.5)


def test_calibration_weights_reject_empty_profile() -> None:
    with pytest.raises(ValueError):
        CalibrationWeights(quality=0, latency=0, cost=0, privacy=0, stability=0).normalized()


def test_requests_normalize_user_input_and_reject_negative_weights() -> None:
    request = ChatRequest(question="  What is the limit?  ", strategy_id=" lexical_bm25 ")
    comparison = ChatComparisonRequest(
        question="  What is the limit?  ",
        strategy_ids=["lexical_bm25", " hybrid_rrf ", "lexical_bm25"],
    )
    calibration = CalibrationRequest(strategies=["lexical_bm25", " lexical_bm25 ", ""])

    assert request.question == "What is the limit?"
    assert request.strategy_id == "lexical_bm25"
    assert request.allow_external_processing is False
    assert comparison.question == "What is the limit?"
    assert comparison.strategy_ids == ["lexical_bm25", "hybrid_rrf"]
    assert calibration.strategies == ["lexical_bm25"]
    assert calibration.sample_size == 500
    with pytest.raises(ValidationError):
        CalibrationWeights(latency=-1)


def test_strategy_run_config_requires_candidate_pool_to_cover_top_k() -> None:
    assert StrategyRunConfig(top_k=7, candidate_k=30).model_dump(exclude_none=True) == {
        "top_k": 7,
        "candidate_k": 30,
    }
    assert StrategyRunConfig(
        top_k=5,
        candidate_k=10,
        agentic_max_tool_calls=8,
        agentic_timeout_seconds=45,
        agentic_token_budget=16_000,
    ).agentic_max_tool_calls == 8
    with pytest.raises(ValidationError, match="candidate_k"):
        StrategyRunConfig(top_k=20, candidate_k=10)
