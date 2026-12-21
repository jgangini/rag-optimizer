export type Project = {
  id: string;
  name: string;
  corpus_path: string;
  created_at: string;
  index_revision: string | null;
  lexical_ready: boolean;
  dense_ready: boolean;
  openai_dense_ready?: boolean;
  schema_version?: number | string | null;
  corpus_revision?: string | null;
  manifest_valid?: boolean | null;
  manifest_counts?: Record<string, number | undefined> | null;
  manifest_hashes?: Record<string, string | undefined> | null;
  character_count?: number;
  source_kind?: 'parquet' | 'markdown';
  benchmark_status?: 'ready' | 'exploratory';
};

export type ParquetArtifact = 'queries' | 'qrels' | 'corpus';

export type ParquetArtifactPreview = {
  artifact: ParquetArtifact;
  columns: Array<{ name: string; type: string }>;
  rows: Array<Record<string, unknown>>;
  total_rows: number;
  query_ids: string[];
};

export type BenchmarkQuestion = {
  query_id: string;
  text: string;
};

export type StrategyProfile = {
  id: string;
  label: string;
  description: string;
  requires_dense: boolean;
  reranker: 'none' | 'bge' | 'cohere';
  agentic: boolean;
  remote_context: boolean;
  available?: boolean;
  unavailable_reason?: string | null;
  location?: 'local' | 'remote' | 'mixed' | 'external' | string;
  provider?: string | null;
};

export type ProviderCredentialStatus = {
  configured: boolean;
  masked_key: string | null;
};

export type ProviderSettings = {
  openai: ProviderCredentialStatus;
  cohere: ProviderCredentialStatus;
  calibration_advisor?: {
    model: string | null;
    available_models: string[];
    generation_model: string;
    evaluation_model: string;
    retry_limit?: number;
  };
};

export type ExperimentProfile = 'moderate' | 'balanced' | 'exhaustive';

export type UseCaseSuggestion = {
  suggestion_id: string;
  field: `weights.${keyof CalibrationWeights}` | 'max_p95_ms';
  current_value: number | null;
  proposed_value: number;
  rationale: string;
};

export type UseCaseContext = {
  original_description: string;
  normalized_summary: string;
  objectives: string[];
  priority_question_types: string[];
  suggestions: UseCaseSuggestion[];
  accepted_suggestion_ids: string[];
  origin: 'user' | 'inferred';
};

export type UseCaseAnalysis = {
  context: UseCaseContext;
  fallback?: boolean;
};

export type ContextAnalysisRequest = {
  calibration: CalibrationRequest;
  advisor_model: string;
  description: string;
};

export type ExperimentStatus =
  | 'pending'
  | 'planning'
  | 'awaiting_approval'
  | 'running'
  | 'pause_requested'
  | 'paused'
  | 'validating'
  | 'analyzing'
  | 'completed'
  | 'incomplete'
  | 'cancel_requested'
  | 'cancelled'
  | 'failed';

export type ExperimentBudget = {
  max_questions?: number;
  max_candidates_per_strategy?: number;
  max_tokens?: number;
  max_remote_calls?: number;
  estimated_duration_seconds?: number;
  holdout_fraction?: number;
  final_repetitions?: number;
};

export type ResolvedOptimizationPolicy = {
  mode: 'baseline' | 'exploratory' | 'statistical';
  rigor: 'descriptive' | 'exploratory' | 'statistical';
  question_count: number;
  max_candidates_per_strategy: number;
  holdout_fraction: number;
  final_repetitions: number;
  source: 'auto' | 'legacy_profile';
};

export type ExperimentPlan = {
  experiment_id?: string;
  project_id?: string;
  plan_hash?: string;
  profile?: ExperimentProfile;
  corpus_id?: string;
  corpus_name?: string;
  corpus_revision?: string | null;
  corpus_hash?: string | null;
  corpus_sha256?: string | null;
  question_ids?: string[];
  tuning_query_ids?: string[];
  holdout_query_ids?: string[];
  mode?: 'baseline' | 'exploratory' | 'statistical';
  optimization_policy?: ResolvedOptimizationPolicy;
  strategies?: string[];
  strategy_ids?: string[];
  strategy_configs?: Record<string, StrategyRunConfig>;
  weights?: CalibrationWeights;
  generation_model?: string | null;
  evaluation_model?: string | null;
  generator_model?: string | null;
  judge_model?: string | null;
  advisor_model?: string | null;
  rubric_version?: string | null;
  seed?: number;
  limits?: {
    max_candidates_per_strategy: number;
    holdout_fraction: number;
    final_repetitions: number;
  };
  constraints?: Record<string, unknown>;
  search_space?: Record<string, unknown>;
  search_spaces?: Record<string, Record<string, number[]>>;
  budget?: ExperimentBudget;
  estimates?: ExperimentBudget;
  [key: string]: unknown;
};

export type ExperimentTrialMetrics = Partial<StrategyMetrics> & {
  candidate_id?: string;
  quality?: number | null;
  score?: number | null;
  repeatability?: number | null;
  dispersion?: number | null;
};

export type ExperimentTrialPhase = 'baseline' | 'retrieval' | 'exploration' | 'validation';

export type ExperimentTrial = {
  id?: string;
  trial_id: string;
  candidate_id?: string;
  strategy_id: string;
  hypothesis?: string | null;
  phase?: ExperimentTrialPhase | null;
  rung_percent?: 25 | 50 | 100;
  repetition?: number;
  query_ids?: string[];
  status: string;
  parameters?: Record<string, unknown>;
  config?: Record<string, unknown>;
  metrics?: ExperimentTrialMetrics | null;
  pareto?: boolean;
  is_pareto?: boolean;
  error?: string | null;
};

export type QueryObservation = {
  trial_id: string;
  query_id: string;
  question_type?: string | null;
  retrieved_document_ids?: string[];
  retrieved_doc_ids?: string[];
  recall_at_10?: number | null;
  ndcg_at_10?: number | null;
  correctness?: number | null;
  completeness?: number | null;
  judge_rationale?: string | null;
  latency_ms?: number | null;
  input_tokens?: number;
  output_tokens?: number;
  remote_calls?: number;
  external_context_chars?: number;
  citations?: Citation[];
  answer?: string | null;
  error?: string | null;
};

export type ExperimentProgress = {
  status?: ExperimentStatus;
  stage?: string | null;
  phase?: string | null;
  message?: string | null;
  completed_trials?: number;
  total_trials?: number;
  completed_queries?: number;
  total_queries?: number;
  active_strategy_id?: string | null;
  active_trial_id?: string | null;
  completed_query_evaluations?: number;
  max_query_evaluations?: number;
  strategy_progress?: ExperimentStrategyProgress[];
  updated_at?: string;
};

export type ExperimentStrategyProgressStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled';

export type ExperimentStrategyProgress = {
  strategy_id: string;
  status: ExperimentStrategyProgressStatus;
  is_final: boolean;
  completed_trials: number;
  total_trials: number;
  completed_queries: number;
  total_queries: number;
  latest_trial?: {
    trial_id: string;
    candidate_id: string;
    phase: ExperimentTrialPhase;
    ordinal: number;
    status: string;
    completed_queries: number;
    total_queries: number;
    error?: string | null;
  } | null;
};

export type ExperimentReport = {
  executive_recommendation?: string | null;
  summary?: string | null;
  confidence?: string | number | null;
  confidence_level?: string | number | null;
  recommended_strategy?: string | null;
  recommended_strategy_id?: string | null;
  recommended_candidate_id?: string | null;
  alternative_strategy?: string | null;
  alternative_candidate_id?: string | null;
  best_by_strategy?: Record<string, string>;
  best_configurations?: Record<string, unknown>;
  metrics_by_candidate?: Record<string, ExperimentTrialMetrics>;
  scores_by_candidate?: Record<string, number>;
  comparison?: Record<string, unknown> | null;
  comparisons?: Record<string, unknown> | Array<Record<string, unknown>>;
  bootstrap?: Record<string, unknown> | null;
  delta?: number | Record<string, unknown> | null;
  ci95?: unknown;
  confidence_interval?: unknown;
  confidence_intervals?: Record<string, unknown>;
  pareto_front?: Array<string | Record<string, unknown>>;
  weight_sensitivity?: Record<string, unknown> | Array<Record<string, unknown>>;
  sensitivity?: Record<string, unknown> | Array<Record<string, unknown>>;
  when_to_use?: Record<string, unknown> | string[];
  when_to_avoid?: Record<string, unknown> | string[];
  by_question_type?: Record<string, ExperimentQuestionTypeSummary>;
  limitations?: string[];
  inconclusive?: boolean;
  narrative?: string | null;
  parameter_recommendations?: ParameterRecommendation[];
  next_recommendation?: ParameterRecommendation | null;
  stop_reason?: string | null;
  use_case_context?: UseCaseContext | null;
  evidence_packet?: Record<string, unknown>;
  provenance?: Record<string, unknown>;
  [key: string]: unknown;
};

export type ExperimentQuestionTypeSummary = {
  query_count?: number;
  observation_count?: number;
  successful_observation_count?: number;
  failure_count?: number;
  failure_rate?: number;
  evidence_level?: string;
  classification?: string;
  observed_candidate_id?: string | null;
  observed_strategy_ids?: string[];
  eligible_strategy_count?: number;
  recommended_candidate_id?: string | null;
  recommended_strategy_id?: string | null;
  alternative_candidate_id?: string | null;
  bootstrap?: Record<string, unknown> | null;
  [key: string]: unknown;
};

export type ParameterRecommendation = {
  recommendation_id: string;
  strategy_id: string;
  kind: 'tested_finalist' | 'next_experiment';
  current_parameters: Record<string, number>;
  proposed_parameters: Record<string, number>;
  parameter_ranges?: Record<string, unknown>;
  hypothesis?: string | null;
  reason?: string | null;
  reason_source?: 'user_context' | 'measured_evidence' | 'inferred_example';
  expected_delta?: Record<string, number>;
  ci95?: Record<string, number> | null;
  confidence?: 'descriptive' | 'low' | 'medium' | 'high';
  evidence_trial_ids?: string[];
  status?: 'pending' | 'applied' | 'rejected';
};

export type ApplyRecommendationsResponse = {
  experiment_id: string;
  calibration: CalibrationRequest;
  applied_recommendation_ids: string[];
};

export type ExperimentAdvisorResponse = {
  event_id?: string;
  role?: 'user' | 'assistant';
  created_at?: string;
  experiment_id?: string;
  message?: string;
  answer?: string;
  narrative?: string;
  referenced_trial_ids?: string[];
  proposal?: Record<string, unknown> | null;
  proposal_id?: string | null;
  requires_approval?: boolean;
  fallback?: boolean;
};

export type ExperimentAdvisorRequest =
  | { message: string; report_ids?: string[]; proposal_id?: never; decision?: never }
  | { proposal_id: string; decision: 'approve' | 'reject'; message?: never; report_ids?: never };

export type CalibrationExperiment = {
  id: string;
  experiment_id?: string;
  project_id: string;
  corpus_name?: string;
  kind?: 'calibration_experiment';
  status: ExperimentStatus;
  profile?: ExperimentProfile;
  advisor_model?: string | null;
  plan?: ExperimentPlan | null;
  config?: Record<string, unknown>;
  trials?: ExperimentTrial[];
  progress?: ExperimentProgress | null;
  report?: ExperimentReport | null;
  result?: {
    report_label?: string;
    question_details?: Record<string, {
      strategies: string[];
      score: number | null;
      failures: { strategy: string; count: number; reason: string }[];
    }>;
    trials?: ExperimentTrial[];
    report?: ExperimentReport | null;
    [key: string]: unknown;
  } | null;
  advisor_messages?: ExperimentAdvisorResponse[];
  archived?: boolean;
  archived_at?: string | null;
  error?: string | null;
  created_at?: string;
  updated_at?: string;
};

export type ExperimentRequest = {
  calibration: CalibrationRequest;
  profile?: ExperimentProfile;
  advisor_model: string;
  optimization_mode?: 'auto';
  use_case_context?: UseCaseContext | null;
  seed?: number;
};

export type Citation = {
  doc_id: string;
  title: string;
  path: string;
  source_type: string;
  quote: string;
};

export type RunMetrics = {
  retrieval_ms: number;
  rerank_ms: number;
  generation_ms: number;
  total_ms: number;
  input_tokens: number;
  output_tokens: number;
  external_context_chars: number;
};

export type ChatRequest = {
  question: string;
  strategy_id: string;
  allow_external_processing: boolean;
  conversation_id?: string;
  top_k?: number;
};

export type ChatComparisonRequest = {
  question: string;
  strategy_ids: string[];
  allow_external_processing: boolean;
  conversation_id?: string;
  top_k?: number;
};

export type ChatResponse = {
  answer: string;
  strategy_id: string;
  conversation_id: string;
  run_id: string;
  citations: Citation[];
  metrics: RunMetrics;
  trace: Array<Record<string, unknown>>;
};

export type ChatComparisonResponse = {
  conversation_id: string;
  responses: ChatResponse[];
};

export type ChatComparisonEvent = {
  type: 'started' | 'strategy_started' | 'strategy_completed' | 'strategy_failed' | 'completed';
  conversation_id: string;
  strategy_ids?: string[];
  strategy_id?: string;
  strategy_index?: number;
  total_strategies: number;
  response?: ChatResponse;
  error?: string;
  success?: boolean;
};

export type CalibrationWeights = {
  quality: number;
  latency: number;
  cost: number;
  privacy: number;
  stability: number;
};

export type CalibrationRequest = {
  evaluation_file?: string | null;
  strategies: string[];
  sample_size: number;
  weights: CalibrationWeights;
  max_p95_ms?: number | null;
  allow_external_reranking: boolean;
  allow_agentic_processing: boolean;
  agentic_max_tool_calls?: number;
  agentic_timeout_seconds?: number;
  agentic_token_budget?: number;
  strategy_configs?: Record<string, StrategyRunConfig>;
};

export type StrategyRunConfig = {
  top_k: number;
  candidate_k: number;
  agentic_max_tool_calls?: number;
  agentic_timeout_seconds?: number;
  agentic_token_budget?: number;
};

export type ConversationSummary = {
  id: string;
  project_id: string;
  title: string;
  turns: number;
  last_message_preview: string;
  created_at: string;
  updated_at: string;
};

export type ConversationMessage = {
  id: number;
  role: 'user' | 'assistant';
  content: string;
  strategy_id: string | null;
  run_id: string | null;
  created_at: string;
  response?: ChatResponse | null;
};

export type ConversationDetail = {
  id: string;
  project_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: ConversationMessage[];
};

export type StrategyMetrics = {
  strategy_id: string;
  correctness: number | null;
  completeness: number | null;
  recall_at_10: number | null;
  ndcg_at_10: number | null;
  latency_p50_ms: number;
  latency_p95_ms: number;
  average_tokens: number;
  average_remote_calls?: number;
  external_context_chars: number;
  failure_rate: number;
  stability: number;
  tools_used?: string[];
  average_citations?: number;
  cost_proxy?: number;
};

export type Recommendation = {
  recommended_strategy: string | null;
  alternative_strategy: string | null;
  pareto_front: string[];
  scores: Record<string, number>;
  excluded: Record<string, string[]>;
  rationale: string;
};

export type CalibrationResult = {
  project_id: string;
  sample_size: number;
  cancelled?: boolean;
  incomplete?: boolean;
  metrics: StrategyMetrics[];
  corpus_revision?: string | null;
  agentic_sample_size?: number;
  agentic_metrics?: StrategyMetrics[];
  agentic_evidence?: Array<{
    strategy_id?: string | null;
    query_id: string;
    answer: string;
    evidence_doc_ids: string[];
    citations: Citation[];
    trace: Array<Record<string, unknown>>;
    latency_ms: number;
    input_tokens: number;
    output_tokens: number;
    remote_calls: number;
    external_context_chars: number;
    cost_proxy: number;
    error?: string | null;
  }>;
  recommendation?: Recommendation;
  evaluation_errors?: Array<{
    strategy_id: string;
    query_id: string;
    error: string;
  }>;
  benchmark?: {
    corpus_revision?: string | null;
    query_ids_hash?: string | null;
    generation_model?: string | null;
    evaluation_model?: string | null;
    rubric_version?: string | null;
  } | null;
};

export type CalibrationRun = JobRun<CalibrationResult>;

export type RunStatus =
  | 'pending'
  | 'running'
  | 'cancel_requested'
  | 'cancelled'
  | 'incomplete'
  | 'completed'
  | 'failed';

export type PipelineStageStatus = 'pending' | 'active' | 'completed' | 'failed';

export type PipelineStage = {
  id: string;
  label: string;
  type: string;
  kind?: string;
  location: 'local' | 'remote' | 'mixed' | 'external' | string;
  provider?: string | null;
  model_revision?: string | null;
  status?: PipelineStageStatus;
};

export type PipelineSnapshot = {
  strategy_id: string;
  corpus_revision?: string | null;
  stages: PipelineStage[];
  edges: Array<{ id?: string; source: string; target: string; label?: string | null }>;
};

export type JobProgress = {
  strategy_id?: string | null;
  stage_id?: string | null;
  completed_queries?: number;
  total_queries?: number;
  completed_strategies?: number;
  total_strategies?: number;
  completed_steps?: number;
  total_steps?: number;
};

export type JobRun<TResult = Record<string, unknown>> = {
  id: string;
  project_id: string;
  corpus_name?: string;
  archived?: boolean;
  kind: 'index' | 'calibration';
  status: RunStatus;
  config: Record<string, unknown>;
  result: TResult | null;
  error: string | null;
  progress?: JobProgress | null;
  pipeline_snapshot?: PipelineSnapshot | null;
  created_at: string;
  updated_at: string;
};
