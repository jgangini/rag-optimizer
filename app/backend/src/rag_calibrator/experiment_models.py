from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    field_validator,
    model_validator,
)

from rag_calibrator.models import (
    CalibrationRequest,
    CalibrationWeights,
    Citation,
    StrategyMetrics,
)

ExperimentProfile = Literal["moderate", "balanced", "exhaustive"]
OptimizationMode = Literal["auto"]
ExperimentMode = Literal["baseline", "exploratory", "statistical"]
ExperimentStatus = Literal[
    "planning",
    "awaiting_approval",
    "pending",
    "running",
    "pause_requested",
    "paused",
    "validating",
    "analyzing",
    "completed",
    "incomplete",
    "cancel_requested",
    "cancelled",
    "failed",
]
ExperimentPhase = Literal[
    "indices",
    "baseline",
    "exploration",
    "validation",
    "sensitivity",
    "report",
]
TrialStatus = Literal["pending", "running", "completed", "failed", "cancelled"]
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
BoundedText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
ContextSuggestionField = Literal[
    "weights.quality",
    "weights.latency",
    "weights.cost",
    "weights.privacy",
    "weights.stability",
    "max_p95_ms",
]


class ExperimentProfileLimits(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_candidates_per_strategy: int = Field(ge=1)
    holdout_fraction: float = Field(ge=0, lt=1)
    final_repetitions: int = Field(ge=0)


PROFILE_LIMITS: dict[ExperimentProfile, ExperimentProfileLimits] = {
    "moderate": ExperimentProfileLimits(
        max_candidates_per_strategy=2,
        holdout_fraction=0.20,
        final_repetitions=1,
    ),
    "balanced": ExperimentProfileLimits(
        max_candidates_per_strategy=4,
        holdout_fraction=0.25,
        final_repetitions=2,
    ),
    "exhaustive": ExperimentProfileLimits(
        max_candidates_per_strategy=8,
        holdout_fraction=0.30,
        final_repetitions=3,
    ),
}


class ResolvedOptimizationPolicy(BaseModel):
    """Backend-owned search policy derived from the frozen question count."""

    model_config = ConfigDict(frozen=True)

    mode: ExperimentMode
    rigor: Literal["descriptive", "exploratory", "statistical"]
    question_count: int = Field(ge=1)
    max_candidates_per_strategy: int = Field(ge=1)
    holdout_fraction: float = Field(ge=0, lt=1)
    final_repetitions: int = Field(ge=0)
    source: Literal["auto", "legacy_profile"] = "auto"

    @computed_field
    @property
    def limits(self) -> ExperimentProfileLimits:
        return ExperimentProfileLimits(
            max_candidates_per_strategy=self.max_candidates_per_strategy,
            holdout_fraction=self.holdout_fraction,
            final_repetitions=self.final_repetitions,
        )


def resolve_optimization_policy(
    question_count: int,
    profile: ExperimentProfile | None = None,
) -> ResolvedOptimizationPolicy:
    if question_count < 1:
        raise ValueError("question_count must be positive")
    if profile is not None:
        limits = PROFILE_LIMITS[profile]
        mode: ExperimentMode = (
            "baseline"
            if question_count < 15
            else "exploratory"
            if question_count < 30
            else "statistical"
        )
        return ResolvedOptimizationPolicy(
            mode=mode,
            rigor=(
                "descriptive"
                if mode == "baseline"
                else "exploratory"
                if mode == "exploratory"
                else "statistical"
            ),
            question_count=question_count,
            max_candidates_per_strategy=(
                1 if mode == "baseline" else limits.max_candidates_per_strategy
            ),
            holdout_fraction=(limits.holdout_fraction if mode == "statistical" else 0),
            final_repetitions=(limits.final_repetitions if mode == "statistical" else 0),
            source="legacy_profile",
        )
    if question_count < 15:
        values = ("baseline", "descriptive", 1, 0.0, 0)
    elif question_count < 30:
        values = ("exploratory", "exploratory", 2, 0.0, 0)
    elif question_count < 100:
        values = ("statistical", "statistical", 4, 0.25, 2)
    else:
        values = ("statistical", "statistical", 8, 0.30, 3)
    mode, rigor, candidates, holdout, repetitions = values
    return ResolvedOptimizationPolicy(
        mode=mode,
        rigor=rigor,
        question_count=question_count,
        max_candidates_per_strategy=candidates,
        holdout_fraction=holdout,
        final_repetitions=repetitions,
        source="auto",
    )


class ContextSuggestion(BaseModel):
    model_config = ConfigDict(frozen=True)

    suggestion_id: NonEmptyText
    field: ContextSuggestionField
    current_value: float | None = Field(default=None, allow_inf_nan=False)
    proposed_value: float = Field(allow_inf_nan=False)
    rationale: BoundedText

    @model_validator(mode="after")
    def valid_value_for_field(self) -> ContextSuggestion:
        if self.field.startswith("weights."):
            if not 0 <= self.proposed_value <= 1:
                raise ValueError("Suggested weights must be between 0 and 1")
            if self.current_value is not None and not 0 <= self.current_value <= 1:
                raise ValueError("Current weights must be between 0 and 1")
        elif self.proposed_value <= 0:
            raise ValueError("Suggested max_p95_ms must be positive")
        return self


class UseCaseContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    original_description: str = Field(default="", max_length=4_000)
    normalized_summary: BoundedText
    objectives: list[BoundedText] = Field(default_factory=list, max_length=12)
    priority_question_types: list[BoundedText] = Field(default_factory=list, max_length=12)
    suggestions: list[ContextSuggestion] = Field(default_factory=list, max_length=6)
    accepted_suggestion_ids: list[NonEmptyText] = Field(default_factory=list)
    origin: Literal["user", "inferred"]

    @field_validator("original_description")
    @classmethod
    def trim_description(cls, value: str) -> str:
        return value.strip()

    @field_validator("objectives", "priority_question_types")
    @classmethod
    def unique_text_values(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(values))

    @model_validator(mode="after")
    def accepted_suggestions_exist(self) -> UseCaseContext:
        suggestion_ids = [item.suggestion_id for item in self.suggestions]
        suggestion_fields = [item.field for item in self.suggestions]
        if len(suggestion_ids) != len(set(suggestion_ids)):
            raise ValueError("Context suggestion ids must be unique")
        if len(suggestion_fields) != len(set(suggestion_fields)):
            raise ValueError("Context suggestions must target unique fields")
        if len(self.accepted_suggestion_ids) != len(set(self.accepted_suggestion_ids)):
            raise ValueError("Accepted context suggestion ids must be unique")
        unknown = set(self.accepted_suggestion_ids).difference(suggestion_ids)
        if unknown:
            raise ValueError(f"Unknown accepted context suggestions: {sorted(unknown)}")
        if self.origin == "user" and not self.original_description:
            raise ValueError("User context requires an original description")
        return self


class UseCaseAnalysisRequest(BaseModel):
    description: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4_000)
    ]
    calibration: CalibrationRequest
    advisor_model: NonEmptyText


class UseCaseAnalysis(BaseModel):
    context: UseCaseContext
    fallback: bool = False


class ParameterRecommendation(BaseModel):
    model_config = ConfigDict(frozen=True)

    recommendation_id: NonEmptyText
    strategy_id: NonEmptyText
    kind: Literal["tested_finalist", "next_experiment"]
    current_parameters: dict[str, int] = Field(default_factory=dict)
    proposed_parameters: dict[str, int] = Field(default_factory=dict)
    parameter_ranges: dict[str, list[int]] = Field(default_factory=dict)
    hypothesis: NonEmptyText
    reason: NonEmptyText
    reason_source: Literal["user_context", "measured_evidence", "inferred_example"]
    expected_delta: dict[str, float] = Field(default_factory=dict)
    ci95: dict[str, float] | None = None
    evidence_trial_ids: list[NonEmptyText] = Field(default_factory=list)
    confidence: Literal["descriptive", "low", "medium", "high"] = "descriptive"
    status: Literal["pending", "applied", "rejected"] = "pending"

    @field_validator("evidence_trial_ids")
    @classmethod
    def unique_trial_ids(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Recommendation trial ids must be unique")
        return values


class ApplyRecommendationsRequest(BaseModel):
    recommendation_ids: list[NonEmptyText] = Field(min_length=1)

    @field_validator("recommendation_ids")
    @classmethod
    def unique_recommendation_ids(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Recommendation ids must be unique")
        return values


class ApplyRecommendationsResponse(BaseModel):
    experiment_id: NonEmptyText
    calibration: CalibrationRequest
    applied_recommendation_ids: list[NonEmptyText] = Field(default_factory=list)


class ExperimentRequest(BaseModel):
    calibration: CalibrationRequest
    optimization_mode: OptimizationMode = "auto"
    profile: ExperimentProfile | None = None
    advisor_model: NonEmptyText
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    use_case_context: UseCaseContext | None = None

    @computed_field
    @property
    def resolved_policy(self) -> ResolvedOptimizationPolicy:
        return resolve_optimization_policy(self.calibration.sample_size, self.profile)

    @computed_field
    @property
    def limits(self) -> ExperimentProfileLimits:
        return self.resolved_policy.limits


class ExperimentBudget(BaseModel):
    max_questions: int = Field(ge=1)
    max_query_evaluations: int = Field(default=0, ge=0)
    max_tokens: int = Field(default=0, ge=0)
    max_remote_calls: int = Field(default=0, ge=0)
    estimated_duration_seconds: float = Field(default=0, ge=0)


class ExperimentPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    experiment_id: NonEmptyText
    project_id: NonEmptyText
    plan_hash: NonEmptyText
    profile: ExperimentProfile | None = None
    limits: ExperimentProfileLimits
    optimization_policy: ResolvedOptimizationPolicy | None = None
    use_case_context: UseCaseContext | None = None
    corpus_revision: str | None = None
    corpus_sha256: str | None = None
    query_ids: list[NonEmptyText] = Field(default_factory=list)
    tuning_query_ids: list[NonEmptyText] = Field(default_factory=list)
    holdout_query_ids: list[NonEmptyText] = Field(default_factory=list)
    mode: ExperimentMode = "baseline"
    generator_model: NonEmptyText
    judge_model: NonEmptyText
    rubric_version: NonEmptyText
    advisor_model: NonEmptyText
    strategies: list[NonEmptyText] = Field(default_factory=list)
    strategy_configs: dict[str, dict[str, int]] = Field(default_factory=dict)
    weights: CalibrationWeights = Field(default_factory=CalibrationWeights)
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    constraints: dict[str, Any] = Field(default_factory=dict)
    search_spaces: dict[str, dict[str, list[int]]] = Field(default_factory=dict)
    budget: ExperimentBudget
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("query_ids", "tuning_query_ids", "holdout_query_ids", "strategies")
    @classmethod
    def unique_values(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Experiment plan identifiers must be unique")
        return values

    @model_validator(mode="after")
    def split_is_valid(self) -> ExperimentPlan:
        all_ids = set(self.query_ids)
        tuning = set(self.tuning_query_ids)
        holdout = set(self.holdout_query_ids)
        if tuning & holdout:
            raise ValueError("Tuning and holdout query ids must not overlap")
        if not tuning.union(holdout).issubset(all_ids):
            raise ValueError("Split query ids must belong to the frozen query set")
        if self.optimization_policy is not None:
            if self.limits != self.optimization_policy.limits:
                raise ValueError("Experiment limits must match the resolved policy")
        elif self.profile is not None and self.limits != PROFILE_LIMITS[self.profile]:
            raise ValueError("Experiment limits must match the selected legacy profile")
        return self


class ExperimentCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_id: NonEmptyText
    strategy_id: NonEmptyText
    parameters: dict[str, int]
    source: Literal["baseline", "grid", "advisor"] = "grid"


class ExperimentStrategyMetrics(StrategyMetrics):
    candidate_id: NonEmptyText
    observation_count: int = Field(default=0, ge=0)
    repeatability: float | None = Field(default=None, ge=0, le=1)
    dispersion: float | None = Field(default=None, ge=0)


class ExperimentTrial(BaseModel):
    experiment_id: NonEmptyText
    trial_id: NonEmptyText
    candidate_id: NonEmptyText
    strategy_id: NonEmptyText
    parameters: dict[str, int]
    phase: Literal["baseline", "retrieval", "exploration", "validation"] = "exploration"
    rung_percent: Literal[25, 50, 100] = 100
    repetition: int = Field(default=0, ge=0)
    query_ids: list[NonEmptyText] = Field(default_factory=list)
    status: TrialStatus = "pending"
    hypothesis: str = ""
    metrics: ExperimentStrategyMetrics | None = None
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @field_validator("query_ids")
    @classmethod
    def unique_queries(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Trial query ids must be unique")
        return values


class QueryObservation(BaseModel):
    experiment_id: NonEmptyText
    trial_id: NonEmptyText
    candidate_id: NonEmptyText
    strategy_id: NonEmptyText
    query_id: NonEmptyText
    question_type: str = "unknown"
    repetition: int = Field(default=0, ge=0)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    recall_at_10: float | None = Field(default=None, ge=0, le=1)
    ndcg_at_10: float | None = Field(default=None, ge=0, le=1)
    correctness: float | None = Field(default=None, ge=0, le=1)
    completeness: float | None = Field(default=None, ge=0, le=1)
    judge_rationale: str | None = None
    latency_ms: float = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    remote_calls: int = Field(default=0, ge=0)
    external_context_chars: int = Field(default=0, ge=0)
    citations: list[Citation] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    answer: str = ""
    error: str | None = None

    @computed_field
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ExperimentTrialProgress(BaseModel):
    trial_id: NonEmptyText
    candidate_id: NonEmptyText
    phase: Literal["baseline", "retrieval", "exploration", "validation"]
    ordinal: int = Field(ge=1)
    status: TrialStatus
    completed_queries: int = Field(default=0, ge=0)
    total_queries: int = Field(default=0, ge=0)
    error: str | None = None


class ExperimentStrategyProgress(BaseModel):
    strategy_id: NonEmptyText
    status: TrialStatus = "pending"
    is_final: bool = False
    completed_trials: int = Field(default=0, ge=0)
    total_trials: int = Field(default=0, ge=0)
    completed_queries: int = Field(default=0, ge=0)
    total_queries: int = Field(default=0, ge=0)
    latest_trial: ExperimentTrialProgress | None = None


class ExperimentProgress(BaseModel):
    experiment_id: NonEmptyText
    status: ExperimentStatus
    phase: ExperimentPhase = "indices"
    completed_trials: int = Field(default=0, ge=0)
    total_trials: int = Field(default=0, ge=0)
    completed_queries: int = Field(default=0, ge=0)
    total_queries: int = Field(default=0, ge=0)
    active_strategy_id: str | None = None
    active_trial_id: str | None = None
    completed_query_evaluations: int = Field(default=0, ge=0)
    max_query_evaluations: int = Field(default=0, ge=0)
    strategy_progress: list[ExperimentStrategyProgress] = Field(default_factory=list)
    message: str = ""
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ExperimentReport(BaseModel):
    experiment_id: NonEmptyText
    status: Literal["completed", "incomplete", "failed"]
    executive_recommendation: str
    confidence: Literal["descriptive", "low", "medium", "high"] = "descriptive"
    recommended_candidate_id: str | None = None
    recommended_strategy_id: str | None = None
    alternative_candidate_id: str | None = None
    inconclusive: bool = False
    best_by_strategy: dict[str, str] = Field(default_factory=dict)
    best_configurations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    metrics_by_candidate: dict[str, ExperimentStrategyMetrics] = Field(default_factory=dict)
    scores_by_candidate: dict[str, float] = Field(default_factory=dict)
    pareto_front: list[str] = Field(default_factory=list)
    comparison: dict[str, Any] = Field(default_factory=dict)
    sensitivity: dict[str, Any] = Field(default_factory=dict)
    by_question_type: dict[str, Any] = Field(default_factory=dict)
    when_to_use: dict[str, list[str]] = Field(default_factory=dict)
    when_to_avoid: dict[str, list[str]] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    narrative: str = ""
    evidence_packet: dict[str, Any] = Field(default_factory=dict)
    use_case_context: UseCaseContext | None = None
    parameter_recommendations: list[ParameterRecommendation] = Field(default_factory=list)
    next_recommendation: ParameterRecommendation | None = None
    stop_reason: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ExperimentAdvisorResponse(BaseModel):
    experiment_id: NonEmptyText
    message: str
    referenced_trial_ids: list[str] = Field(default_factory=list)
    proposal: dict[str, Any] | None = None
    proposal_id: str | None = None
    requires_approval: bool = False
    fallback: bool = False
