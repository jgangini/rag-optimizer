# Strategies and calibration

## Strategy catalog

Strategy definitions live in `/app/backend/src/rag_calibrator/strategies.py` and are surfaced in both the CLI and the API.

The registry includes the following strategy IDs:

- `lexical_bm25`
- `dense_local`
- `dense_openai`
- `hybrid_rrf`
- `hybrid_rrf_openai`
- `hybrid_rrf_bge`
- `hybrid_rrf_cohere`
- `agentic_search`
- `agentic_dense`

The frontend home page uses these strategy labels and descriptions to explain the pipelines to users.

## Availability rules

Strategy availability is not purely static. The backend marks a strategy unavailable when required credentials or permission flags are missing.

Based on `/app/backend/src/rag_calibrator/strategies.py` and tests in `/app/backend/tests/test_strategies.py`:

- local strategies are available without API keys
- Cohere-backed strategies require `COHERE_API_KEY`
- OpenAI-backed dense and agentic strategies require `OPENAI_API_KEY`
- remote-context strategies can also be disabled by the request-level `allow_remote_context` guard

These checks are intentionally exposed without leaking secrets.

Both agentic strategies share the same per-question token budget in chat and calibration.
Before each generation the Responses input token counter measures the full replay,
including prior tool results. Cached inputs count towards the limit. The agent reserves
space for a final response, bounds oversized tool results as JSON, and disables tools on
the last round. If the request cannot fit, generation stops with a budget error.
Remote call counts include token-count requests. Token totals use actual generation
usage, including reasoning. A client without Responses input counting fails before
generation. The counter receives the same context as the intended generation.

## Calibration logic

The calibration service in `/app/backend/src/rag_calibrator/calibration.py` compares strategies using a weighted score over several metrics:

- quality
- latency
- cost
- privacy
- stability

The default weights are in `CalibrationWeights` (`/app/backend/src/rag_calibrator/models.py`). The score is normalized before comparison, and the recommendation flow returns:

- recommended strategy
- alternative strategy
- Pareto front
- per-strategy scores
- explicit exclusions with reasons

The intended experimental sequence is: freeze inputs, run all strategies on a common sample, filter by hard constraints, build a Pareto front, then apply project weights.

## Metric notes

Important metric behavior documented in code and tests:

- Recall@10 and NDCG@10 use relevance judgments from qrels.
- Cost is a reproducible proxy, not a billing estimate.
- Remote calls and token counts are tracked separately from quality scores.
- Agentic strategies can be measured only when explicitly requested and are subject to tool-call, timeout, and token budgets.
- Agentic answers return structured citation IDs which are intersected with successful `read_document` calls; only server-verified document excerpts are persisted as citations.
- A failed evaluable query contributes zero correctness and completeness, while any partial agent token, call, context, and trace usage remains part of the reported cost and evidence.
- If generation succeeds but the judge fails, the observation retains its answer and retrieval scores. Its judge scores stay null and it counts as a failure in the report.

## What to watch when changing calibration behavior

- Keep strategy IDs stable; the code and tests assume historical compatibility.
- If you add or remove a strategy, update the registry, the pipeline snapshot, the frontend labels, and the tests together.
- Be careful with the difference between request-level consent and environment-driven availability.
- If you change scoring weights or metric definitions, update the experimental docs as well as calibration tests.
- Calibration JSONL samples are uploaded to a project-local reference; client paths are never accepted by the backend.
- Missing indexes are preparation work, not a calibration blocker: `RUN` starts one shared index job for the selected corpus, creating the lexical index and, only when selected strategies need them, the local Dense and/or OpenAI Dense indexes. The job reports its active index and a coarse index-preparation percentage; once it completes, the same uninterrupted workflow starts the selected strategies on the common sample. The experiment progress projection is ordered by the frozen plan, identifies the active strategy and trial, and refreshes its processed-question count after every persisted observation.

## Analytics reporting

Analytics renders persisted aggregate metrics only. Its principal retrieval signals are `NDCG@10` and `Recall@10` over a common question sample; p95 latency, cost proxy, remote calls, external context, failure rate, and stability make the trade-off explicit. Query observations are persisted as resumable campaign checkpoints and progress counts, but the report visualizations consume only the aggregated best-candidate metrics and backend-computed scores.

`by_question_type` keeps the compact outcome summary used by both Analytics and the JSON export: unique questions, total and successful observations, failure count and rate, evidence level, classification, and any supported recommendation. Live legacy reports are deterministically enriched from their persisted observations; archived legacy reports retain the fields available when they were sealed.

Completed and incomplete calibrations remain available in the global history even after their corpus is deleted; the archive stores the original corpus name plus the run's reproducible snapshot. Comparisons should still be made within the same corpus. A changed corpus revision, question hash, evaluator model, rubric, or sample size makes the comparison directional rather than strictly equivalent.

The Analytics advisor keeps a bounded server-side conversation memory for follow-up questions: the most recent 12 user/assistant messages, capped at 24,000 characters. Each request can name one to three terminal reports, including the primary report first; omitted IDs retain the legacy single-report behavior. The backend reads only that explicit JSON report set and requires every comparison report to belong to the same project and corpus. Matching sample, models, rubric, weights, constraints, and corpus identity is reported as a strict comparison; differences are surfaced as explicit directional limitations. A single-report answer does not add a redundant report-used preamble or complain that no comparison was supplied. Documents and per-question observations are not copied into this comparative context, and any proposed parameters remain restricted to the primary report's frozen plan.

## Agentic calibration laboratory

`RUN` opens one in-place confirmation before freezing the campaign. Its first phase accepts
an optional use-case description; its second phase applies the selected context suggestions
and starts the campaign. Context can suggest weights or a p95 limit, but suggestions are
opt-in and can never change the sample, strategies, starting parameters, consent, metrics,
or success definition. An empty context causes no extra advisor call and the final report
labels any derived scenario as an inferred example.

The backend resolves the experiment policy from the exact user-selected sample: fewer than
15 questions run one descriptive baseline; 15–29 allow at most two exploratory
configurations; 30–99 allow four configurations with a 25% hidden holdout and two finalist
validations; 100 or more allow eight configurations, a 30% holdout, and three validations.
The policy never truncates the requested sample. Classical candidates vary `top_k`; hybrid
candidates also vary `candidate_k`; agentic candidates vary tool-call and token budgets
while timeout remains fixed. Candidate values start from the baseline and bounded neighbours,
then pass through persisted 25%/50%/100% successive-halving rungs.

The backend, never the advisor, enforces consent, resource budgets, hard p95 constraints,
Pareto selection, paired bootstrap (1,000 samples), final repeatability, and weight
sensitivity over the 0.1 simplex. If the paired IC95% includes zero, the report is explicitly
inconclusive. The executive summary shows the numeric 95% confidence interval, the
mean paired quality difference (first finalist minus second), and the number of paired
holdout questions. This difference is distinct from the weighted tuning score gap.
Reports without a calculated interval identify that limitation explicitly in
Analytics and show the observed metrics for each strategy. Results by question type show the
highest scores or ties even for small samples, retaining the evidence threshold for statistical
recommendations. Live older reports can derive these results from their stored observations.
Nomic retries model initialization
once if the Hugging Face HTTP session was closed during connection recovery. This applies to
Dense local and the Nomic leg of local RRF. When the pinned model assets are already cached
and Hub requests are unavailable, start the backend with `HF_HUB_OFFLINE=1` to load them
without contacting Hugging Face. The advisor, answer generation, and judging retain their
configured OpenAI connection. On Windows, the OpenAI clients also load trusted system
certificates to support HTTPS inspection while verifying the certificate chain and host.
An explicit `SSL_CERT_FILE` or `SSL_CERT_DIR` keeps HTTPX's configured trust store instead.
Advisor output uses Structured Outputs with
`store=False`; it can read only the
frozen experiment evidence, propose one bounded refinement, and narrate calculated facts.
Use-case analysis retries only malformed, incomplete, or policy-invalid advisor responses,
with a persisted cap of zero to three additional attempts; it then returns a deterministic
fallback without rerunning the calibration. Post-run recommendations are immutable report
evidence. Accepting one updates only the project's saved starting parameters; it never
appends trials to the sealed report or starts another `RUN`.

## Key references

- `/app/backend/src/rag_calibrator/strategies.py`
- `/app/backend/src/rag_calibrator/calibration.py`
- `/app/backend/src/rag_calibrator/models.py`
- `/app/backend/tests/test_strategies.py`
- `/app/backend/tests/test_calibration.py`
