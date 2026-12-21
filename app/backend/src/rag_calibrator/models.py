from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    computed_field,
    field_validator,
    model_validator,
)

COST_PROXY_TOKENS_PER_UNIT = 1_000.0

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000)]
StrategyId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100, pattern=r"^[a-z0-9_]+$"),
]
ConversationId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$",
    ),
]


class Project(BaseModel):
    id: str
    name: str
    corpus_path: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    index_revision: str | None = None
    schema_version: int = 1
    corpus_revision: str | None = None
    manifest_valid: bool = False
    manifest_counts: dict[str, int] | None = None
    manifest_hashes: dict[str, str] | None = None
    character_count: int = Field(default=0, ge=0)
    source_kind: Literal["parquet", "markdown"] = "parquet"
    benchmark_status: Literal["exploratory", "ready"] = "ready"


class StrategyProfile(BaseModel):
    id: str
    label: str
    description: str
    requires_dense: bool = False
    reranker: Literal["none", "bge", "cohere"] = "none"
    agentic: bool = False
    remote_context: bool = False
    available: bool = True
    unavailable_reason: str | None = None
    location: Literal["local", "remote", "mixed"] = "local"
    provider: str | None = None


class PipelineStage(BaseModel):
    id: str
    label: str
    type: str
    location: Literal["local", "remote", "mixed"] = "local"
    provider: str | None = None
    model_revision: str | None = None


class PipelineEdge(BaseModel):
    id: str
    source: str
    target: str
    label: str | None = None


class PipelineSnapshot(BaseModel):
    strategy_id: str
    corpus_revision: str | None = None
    stages: list[PipelineStage]
    edges: list[PipelineEdge]


class RunProgress(BaseModel):
    strategy_id: str | None = None
    stage_id: str | None = None
    completed_queries: int = Field(default=0, ge=0)
    total_queries: int = Field(default=0, ge=0)
    completed_steps: int = Field(default=0, ge=0)
    total_steps: int = Field(default=0, ge=0)


class SearchHit(BaseModel):
    doc_id: str
    title: str = ""
    text: str
    source_type: str = ""
    path: str = ""
    score: float


class Citation(BaseModel):
    doc_id: str
    title: str = ""
    path: str = ""
    source_type: str = ""
    quote: str = ""


class ChatRequest(BaseModel):
    question: Question
    strategy_id: StrategyId = "hybrid_rrf"
    conversation_id: ConversationId | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    allow_external_processing: bool = False


class ChatComparisonRequest(BaseModel):
    question: Question
    strategy_ids: list[StrategyId] = Field(min_length=1, max_length=9)
    conversation_id: ConversationId | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    allow_external_processing: bool = False

    @field_validator("strategy_ids")
    @classmethod
    def unique_strategies(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(values))


class RunMetrics(BaseModel):
    retrieval_ms: float = 0
    rerank_ms: float = 0
    generation_ms: float = 0
    total_ms: float = 0
    input_tokens: int = 0
    output_tokens: int = 0
    external_context_chars: int = 0


class ChatResponse(BaseModel):
    answer: str
    strategy_id: str
    conversation_id: str
    run_id: str
    citations: list[Citation] = Field(default_factory=list)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    trace: list[dict[str, Any]] = Field(default_factory=list)


class ChatComparisonResponse(BaseModel):
    conversation_id: str
    responses: list[ChatResponse]


class ConversationSummary(BaseModel):
    id: str
    project_id: str
    title: str
    turns: int = Field(default=0, ge=0)
    last_message_preview: str = ""
    created_at: datetime
    updated_at: datetime


class ConversationMessage(BaseModel):
    id: int
    role: str
    content: str
    strategy_id: str | None = None
    run_id: str | None = None
    created_at: datetime
    response: dict[str, Any] | None = None


class ConversationDetail(ConversationSummary):
    messages: list[ConversationMessage] = Field(default_factory=list)


class CalibrationWeights(BaseModel):
    quality: float = Field(default=0.50, ge=0, allow_inf_nan=False)
    latency: float = Field(default=0.20, ge=0, allow_inf_nan=False)
    cost: float = Field(default=0.15, ge=0, allow_inf_nan=False)
    privacy: float = Field(default=0.10, ge=0, allow_inf_nan=False)
    stability: float = Field(default=0.05, ge=0, allow_inf_nan=False)

    def normalized(self) -> CalibrationWeights:
        total = sum(self.model_dump().values())
        if total <= 0:
            raise ValueError("At least one calibration weight must be positive")
        return CalibrationWeights(
            **{key: value / total for key, value in self.model_dump().items()}
        )


class StrategyRunConfig(BaseModel):
    top_k: int = Field(default=10, ge=1, le=50)
    candidate_k: int = Field(default=50, ge=1, le=200)
    agentic_max_tool_calls: int | None = Field(default=None, ge=1, le=100)
    agentic_timeout_seconds: int | None = Field(default=None, ge=1, le=600)
    agentic_token_budget: int | None = Field(default=None, ge=1_000, le=1_000_000)

    @model_validator(mode="after")
    def candidate_pool_contains_top_k(self) -> StrategyRunConfig:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")
        return self


class CalibrationRequest(BaseModel):
    evaluation_file: str | None = None
    strategies: list[str] = Field(default_factory=list)
    strategy_configs: dict[StrategyId, StrategyRunConfig] = Field(default_factory=dict)
    sample_size: int = Field(default=500, ge=1, le=10_000)
    weights: CalibrationWeights = Field(default_factory=CalibrationWeights)
    max_p95_ms: float | None = Field(default=None, gt=0)
    allow_external_reranking: bool = False
    allow_agentic_processing: bool = False
    agentic_max_tool_calls: int = Field(default=20, ge=1, le=100)
    agentic_timeout_seconds: int = Field(default=60, ge=1, le=600)
    agentic_token_budget: int = Field(default=32_000, ge=1_000, le=1_000_000)

    @field_validator("strategies")
    @classmethod
    def unique_strategies(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))


class StrategyMetrics(BaseModel):
    strategy_id: str
    correctness: float | None = None
    completeness: float | None = None
    recall_at_10: float | None = None
    ndcg_at_10: float | None = None
    latency_p50_ms: float
    latency_p95_ms: float
    average_tokens: float = 0
    average_remote_calls: float = Field(default=0, ge=0)
    external_context_chars: float = 0
    failure_rate: float = 0
    stability: float = 1
    tools_used: list[str] = Field(default_factory=list)
    average_citations: float = Field(default=0, ge=0)

    @computed_field
    @property
    def cost_proxy(self) -> float:
        """Remote-work units: one call plus one unit per thousand model tokens."""
        return self.average_remote_calls + self.average_tokens / COST_PROXY_TOKENS_PER_UNIT


class AgenticQueryEvidence(BaseModel):
    strategy_id: str | None = None
    query_id: str
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    remote_calls: int = Field(default=0, ge=0)
    external_context_chars: int = Field(default=0, ge=0)
    evidence_doc_ids: list[str] = Field(default_factory=list)
    error: str | None = None

    @computed_field
    @property
    def cost_proxy(self) -> float:
        return self.remote_calls + (
            self.input_tokens + self.output_tokens
        ) / COST_PROXY_TOKENS_PER_UNIT


class Recommendation(BaseModel):
    recommended_strategy: str | None
    alternative_strategy: str | None = None
    pareto_front: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    excluded: dict[str, list[str]] = Field(default_factory=dict)
    rationale: str
