from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from statistics import fmean, pstdev
from typing import Any

from rag_calibrator.calibration import quality_score, recommend
from rag_calibrator.experiment_models import (
    ExperimentCandidate,
    ExperimentProfile,
    ExperimentStrategyMetrics,
    resolve_optimization_policy,
)
from rag_calibrator.models import CalibrationWeights, StrategyMetrics, StrategyRunConfig
from rag_calibrator.strategies import STRATEGIES


def _object(value: object) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")  # type: ignore[union-attr]
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("Expected a mapping or Pydantic model")


def canonical_json(value: object) -> str:
    payload = _object(value) if hasattr(value, "model_dump") else value
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        default=_canonical_default,
    )


def _canonical_default(value: object) -> object:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")  # type: ignore[union-attr]
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def stable_hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


_NEIGHBOR_FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def _neighbor_values(value: int, lower: int, upper: int) -> list[int]:
    return sorted(
        {
            min(upper, max(lower, math.floor(value * factor + 0.5)))
            for factor in _NEIGHBOR_FACTORS
        }
    )


def search_space(
    strategy_id: str,
    baseline: StrategyRunConfig | Mapping[str, Any] | None = None,
) -> dict[str, list[int]]:
    profile = STRATEGIES.get(strategy_id)
    if profile is None:
        raise KeyError(f"Unknown strategy: {strategy_id}")
    active = canonicalize_candidate(strategy_id, baseline or StrategyRunConfig())
    if profile.agentic:
        return {
            "agentic_max_tool_calls": _neighbor_values(
                active["agentic_max_tool_calls"], 1, 100
            ),
            "agentic_token_budget": _neighbor_values(
                active["agentic_token_budget"], 1_000, 1_000_000
            ),
        }
    if strategy_id.startswith("hybrid_"):
        return {
            "top_k": _neighbor_values(active["top_k"], 1, 50),
            "candidate_k": _neighbor_values(
                active["candidate_k"], active["top_k"], 200
            ),
        }
    return {"top_k": _neighbor_values(active["top_k"], 1, 50)}


def canonicalize_candidate(
    strategy_id: str, config: StrategyRunConfig | Mapping[str, Any]
) -> dict[str, int]:
    profile = STRATEGIES.get(strategy_id)
    if profile is None:
        raise KeyError(f"Unknown strategy: {strategy_id}")
    active = (
        config
        if isinstance(config, StrategyRunConfig)
        else StrategyRunConfig.model_validate(config)
    )
    if profile.agentic:
        return {
            "agentic_max_tool_calls": active.agentic_max_tool_calls or 20,
            "agentic_timeout_seconds": active.agentic_timeout_seconds or 60,
            "agentic_token_budget": active.agentic_token_budget or 32_000,
        }
    if strategy_id.startswith("hybrid_"):
        return {"top_k": active.top_k, "candidate_k": active.candidate_k}
    return {"top_k": active.top_k}


def candidate_id(strategy_id: str, parameters: Mapping[str, int]) -> str:
    return "cand_" + stable_hash({"strategy_id": strategy_id, "parameters": dict(parameters)})[:24]


def trial_id(
    candidate: str,
    phase: str,
    repetition: int = 0,
    query_ids: Sequence[str] = (),
) -> str:
    return (
        "trial_"
        + stable_hash(
            {
                "candidate_id": candidate,
                "phase": phase,
                "repetition": repetition,
                "query_ids": list(query_ids),
            }
        )[:24]
    )


def generate_candidates(
    strategy_id: str,
    baseline: StrategyRunConfig | Mapping[str, Any],
    limit: int,
    seed: int = 42,
) -> list[ExperimentCandidate]:
    if limit < 1:
        return []
    baseline_parameters = canonicalize_candidate(strategy_id, baseline)
    output = [
        ExperimentCandidate(
            candidate_id=candidate_id(strategy_id, baseline_parameters),
            strategy_id=strategy_id,
            parameters=baseline_parameters,
            source="baseline",
        )
    ]
    space = search_space(strategy_id, baseline_parameters)
    names = list(space)
    choices: list[tuple[str, dict[str, int]]] = []
    # Explore one-dimensional neighbours first. This yields attributable deltas and
    # avoids spending a small campaign budget on arbitrary Cartesian combinations.
    for name in names:
        for value in space[name]:
            proposed = {**baseline_parameters, name: value}
            if proposed.get("candidate_k", proposed.get("top_k", 1)) < proposed.get("top_k", 1):
                continue
            canonical = canonicalize_candidate(strategy_id, proposed)
            identifier = candidate_id(strategy_id, canonical)
            if identifier != output[0].candidate_id:
                choices.append((identifier, canonical))
    choices.sort(
        key=lambda item: (
            sum(
                abs(item[1][name] - baseline_parameters[name])
                / max(1, baseline_parameters[name])
                for name in names
            ),
            stable_hash({"seed": seed, "candidate": item[0]}),
        )
    )
    seen = {output[0].candidate_id}
    for identifier, parameters in choices:
        if identifier in seen:
            continue
        output.append(
            ExperimentCandidate(
                candidate_id=identifier,
                strategy_id=strategy_id,
                parameters=parameters,
                source="grid",
            )
        )
        seen.add(identifier)
        if len(output) >= limit:
            break
    return output


def _row_key(row: Mapping[str, Any], seed: int, salt: str) -> str:
    return stable_hash({"seed": seed, "salt": salt, "query_id": str(row["query_id"])})


def _stratified_take(
    rows: Sequence[Mapping[str, Any]], count: int, seed: int, salt: str
) -> list[Mapping[str, Any]]:
    if count >= len(rows):
        return list(rows)
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("question_type") or "unknown")].append(row)
    for values in groups.values():
        values.sort(key=lambda row: _row_key(row, seed, salt))
    quotas = {name: count * len(values) / len(rows) for name, values in groups.items()}
    selected_counts = {name: math.floor(value) for name, value in quotas.items()}
    if count >= len(groups):
        for name in groups:
            selected_counts[name] = max(1, selected_counts[name])
    while sum(selected_counts.values()) > count:
        candidates = [name for name, value in selected_counts.items() if value > 0]
        name = min(candidates, key=lambda item: (quotas[item] - selected_counts[item], item))
        selected_counts[name] -= 1
    while sum(selected_counts.values()) < count:
        candidates = [
            name for name, values in groups.items() if selected_counts[name] < len(values)
        ]
        name = max(candidates, key=lambda item: (quotas[item] - selected_counts[item], item))
        selected_counts[name] += 1
    selected = [row for name, values in groups.items() for row in values[: selected_counts[name]]]
    return sorted(selected, key=lambda row: _row_key(row, seed, f"{salt}:order"))


def split_queries(
    rows: Sequence[Mapping[str, Any]],
    profile: ExperimentProfile | None = None,
    seed: int = 42,
    sample_size: int | None = None,
) -> dict[str, Any]:
    if sample_size is not None and sample_size < 1:
        raise ValueError("sample_size must be positive")
    selected = _stratified_take(rows, min(len(rows), sample_size or len(rows)), seed, "sample")
    query_ids = [str(row["query_id"]) for row in selected]
    policy = resolve_optimization_policy(len(selected), profile)
    if policy.mode == "baseline":
        return {
            "mode": "baseline",
            "query_ids": query_ids,
            "tuning_query_ids": query_ids,
            "holdout_query_ids": [],
            "optimization_policy": policy,
        }
    if policy.mode == "exploratory":
        return {
            "mode": "exploratory",
            "query_ids": query_ids,
            "tuning_query_ids": query_ids,
            "holdout_query_ids": [],
            "optimization_policy": policy,
        }
    holdout_count = max(1, round(len(selected) * policy.holdout_fraction))
    holdout_rows = _stratified_take(selected, holdout_count, seed, "holdout")
    holdout = {str(row["query_id"]) for row in holdout_rows}
    return {
        "mode": "statistical",
        "query_ids": query_ids,
        "tuning_query_ids": [query_id for query_id in query_ids if query_id not in holdout],
        "holdout_query_ids": [query_id for query_id in query_ids if query_id in holdout],
        "optimization_policy": policy,
    }


def successive_halving_rungs(query_ids: Sequence[str]) -> list[list[str]]:
    return [
        list(query_ids[: max(1, math.ceil(len(query_ids) * percent / 100))])
        for percent in (25, 50, 100)
    ]


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _mean_present(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return fmean(values) if values else None


def aggregate_observations(
    strategy_id: str,
    observations: Sequence[object],
    candidate: str | None = None,
) -> ExperimentStrategyMetrics:
    rows = [_object(item) for item in observations]
    if not rows:
        raise ValueError("At least one observation is required")
    identifier = candidate or str(rows[0].get("candidate_id") or "")
    if not identifier:
        raise ValueError("candidate_id is required")
    latencies = [float(row.get("latency_ms", 0)) for row in rows]
    per_query: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        parts = [
            float(row[key])
            for key in ("correctness", "completeness", "recall_at_10", "ndcg_at_10")
            if row.get(key) is not None
        ]
        if parts:
            per_query[str(row.get("query_id", ""))].append(fmean(parts))
    deviations = [pstdev(values) for values in per_query.values() if len(values) > 1]
    dispersion = fmean(deviations) if deviations else None
    failures = sum(1 for row in rows if row.get("error"))
    return ExperimentStrategyMetrics(
        candidate_id=identifier,
        strategy_id=strategy_id,
        observation_count=len(rows),
        correctness=_mean_present(rows, "correctness"),
        completeness=_mean_present(rows, "completeness"),
        recall_at_10=_mean_present(rows, "recall_at_10"),
        ndcg_at_10=_mean_present(rows, "ndcg_at_10"),
        latency_p50_ms=_percentile(latencies, 50),
        latency_p95_ms=_percentile(latencies, 95),
        average_tokens=fmean(
            float(row.get("input_tokens", 0)) + float(row.get("output_tokens", 0)) for row in rows
        ),
        average_remote_calls=fmean(float(row.get("remote_calls", 0)) for row in rows),
        external_context_chars=fmean(float(row.get("external_context_chars", 0)) for row in rows),
        failure_rate=failures / len(rows),
        stability=1.0 - failures / len(rows),
        average_citations=fmean(len(row.get("citations", []) or []) for row in rows),
        tools_used=sorted(
            {str(tool) for row in rows for tool in (row.get("tools_used", []) or []) if str(tool)}
        ),
        repeatability=(max(0.0, 1.0 - min(1.0, dispersion)) if dispersion is not None else None),
        dispersion=dispersion,
    )


def _metric_id(metric: ExperimentStrategyMetrics | Mapping[str, Any]) -> str:
    value = _object(metric)
    return str(value.get("candidate_id") or value.get("strategy_id") or "")


def _as_candidate_metrics(
    metrics: Sequence[ExperimentStrategyMetrics | Mapping[str, Any]],
) -> tuple[list[StrategyMetrics], dict[str, ExperimentStrategyMetrics]]:
    converted: list[StrategyMetrics] = []
    originals: dict[str, ExperimentStrategyMetrics] = {}
    for value in metrics:
        metric = (
            value
            if isinstance(value, ExperimentStrategyMetrics)
            else ExperimentStrategyMetrics.model_validate(value)
        )
        identifier = metric.candidate_id
        originals[identifier] = metric
        payload = metric.model_dump(
            exclude={"candidate_id", "observation_count", "repeatability", "dispersion"}
        )
        payload["strategy_id"] = identifier
        converted.append(StrategyMetrics.model_validate(payload))
    return converted, originals


def pareto_candidate_ids(
    metrics: Sequence[ExperimentStrategyMetrics | Mapping[str, Any]],
) -> list[str]:
    converted, _ = _as_candidate_metrics(metrics)
    from rag_calibrator.calibration import pareto_front

    return pareto_front(converted)


def select_candidate(
    metrics: Sequence[ExperimentStrategyMetrics | Mapping[str, Any]],
    weights: CalibrationWeights,
    max_p95_ms: float | None = None,
) -> dict[str, Any]:
    if not metrics:
        return {"candidate_id": None, "alternative_candidate_id": None, "scores": {}}
    converted, originals = _as_candidate_metrics(metrics)
    decision = recommend(converted, weights, max_p95_ms=max_p95_ms)
    selected = decision.recommended_strategy
    return {
        "candidate_id": selected,
        "strategy_id": originals[selected].strategy_id if selected else None,
        "alternative_candidate_id": decision.alternative_strategy,
        "scores": decision.scores,
        "pareto_front": decision.pareto_front,
        "excluded": decision.excluded,
        "inconclusive": selected is None,
    }


def _observation_value(row: Mapping[str, Any]) -> float:
    return quality_score(row) or 0.0


def paired_bootstrap(
    left: Sequence[object],
    right: Sequence[object],
    *,
    samples: int = 1_000,
    seed: int = 42,
) -> dict[str, Any]:
    left_rows: dict[str, list[float]] = defaultdict(list)
    right_rows: dict[str, list[float]] = defaultdict(list)
    for item in left:
        row = _object(item)
        left_rows[str(row.get("query_id"))].append(_observation_value(row))
    for item in right:
        row = _object(item)
        right_rows[str(row.get("query_id"))].append(_observation_value(row))
    query_ids = sorted(set(left_rows).intersection(right_rows))
    differences = [
        fmean(left_rows[query_id]) - fmean(right_rows[query_id]) for query_id in query_ids
    ]
    if not differences:
        return {"paired_queries": 0, "delta": None, "ci95": None, "inconclusive": True}
    rng = random.Random(seed)
    distribution = [
        fmean(differences[rng.randrange(len(differences))] for _ in differences)
        for _ in range(samples)
    ]
    low = _percentile(distribution, 2.5)
    high = _percentile(distribution, 97.5)
    return {
        "paired_queries": len(differences),
        "samples": samples,
        "delta": fmean(differences),
        "ci95": [low, high],
        "inconclusive": low <= 0 <= high,
    }


def weight_sensitivity(
    metrics: Sequence[ExperimentStrategyMetrics | Mapping[str, Any]],
    *,
    step: float = 0.1,
    max_p95_ms: float | None = None,
) -> dict[str, Any]:
    denominator = round(1 / step)
    if denominator < 1 or not math.isclose(denominator * step, 1.0):
        raise ValueError("Sensitivity step must divide 1 exactly")
    counts: dict[str, int] = defaultdict(int)
    scenarios = 0
    for quality in range(denominator + 1):
        for latency in range(denominator - quality + 1):
            for cost in range(denominator - quality - latency + 1):
                for privacy in range(denominator - quality - latency - cost + 1):
                    stability = denominator - quality - latency - cost - privacy
                    weights = CalibrationWeights(
                        quality=quality,
                        latency=latency,
                        cost=cost,
                        privacy=privacy,
                        stability=stability,
                    )
                    decision = select_candidate(metrics, weights, max_p95_ms)
                    if decision["candidate_id"]:
                        counts[str(decision["candidate_id"])] += 1
                    scenarios += 1
    ordered = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    return {
        "step": step,
        "scenarios": scenarios,
        "winner_counts": ordered,
        "winner_share": {identifier: count / scenarios for identifier, count in ordered.items()},
        "robust_candidate_id": next(iter(ordered), None),
    }
