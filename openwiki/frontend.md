# Frontend workflows

## App structure

The frontend is a Vite + React + TypeScript app in `/app/frontend/`. It uses React Query for async state, React Router for navigation, and a component shell around the main pages.

The main route map is defined in `/app/frontend/src/App.tsx`:

- `/home` — landing page with corpus import, strategy explanation, and calibration workbench
- `/corpus` — compatibility redirect to `/home#corpus-import`
- `/chat` — chat and question exploration
- `/calibration` — calibration workspace
- `/projects` — compatibility redirect to `/home#corpus-import`

- `/settings` — secure OpenAI and Cohere API configuration status

## Agentic calibration flow in Home

`RUN` is the only calibration start action. It opens one two-phase modal before work begins.
The first phase captures an optional use case and presents any advisor-proposed weight or p95
changes as unchecked choices. The second lets the user apply the selected recommendations and
start the optimization; it does not add a third budget-review screen. Starting creates and
approves the frozen plan, then reuses the normal index-preparation and processing overlay
without navigating away from Home. There is no agent-mode selector in the main form: strategy
cards contain starting parameters and the backend owns experimental depth.

The campaign engine renders the immutable snapshot and upper budget, accessible six-step
progress, strategy × trial matrix, Pareto and best configurations, report-anchored
advisor chat with persisted follow-up memory, report, and JSON/Markdown export. Its clear-records action requires confirmation and deletes only the persisted conversation, never the report, trials, metrics, or already-applied decisions. Plan approval sends the displayed
`plan_hash`. A useful parameter recommendation appears as a structured, selectable card;
acceptance updates the saved calibration form but does not start a new campaign.

Settings separates OpenAI, Cohere, and `Agent` into adjacent tabs. The Agent tab selects the
calibration advisor plus the benchmark generator and judge from the OpenAI model catalog, and
persists an analysis retry limit from zero to three additional attempts (one by default). A
retry applies only when the use-case analysis response is unavailable or cannot be verified;
the deterministic fallback remains available and the benchmark campaign is never re-run.
The Agent tab can force an OpenAI catalog refresh without saving. Settings and calibration
share successful catalog reads for up to 60 seconds for the active credential. If a fresh
catalog request fails during planning or context analysis, the API reports a temporary catalog
error. A successful catalog that excludes the selected model still blocks the calibration.
If the catalog returns no models,
the model selectors stay disabled and Settings explains how to retry without marking the saved
models as unavailable. A stored credential alone does not establish that OpenAI is reachable.

### Reference reports for the defense

Home opens **Evaluación ampliada · 500 preguntas** by default. The **Informe de
referencia** combobox offers that evaluation and **TFE original · 30 preguntas**.
The extension's `provenance.source_experiment` identifies the original within
the same project, even when another trial also used 30 questions. Both reports
are read-only and support JSON and Markdown exports. Earlier trials remain
stored locally, outside this view. A new calibration opens its own result on
completion, with a control to return to the references. Installations without
reference reports retain the ordinary campaign comparison and history controls.

From the repository root run `app\backend\.venv\Scripts\python.exe scripts\import_defense_reports.py`
to validate the evidence, then append `--publish` to insert both reports into
the existing `data/calibrator.sqlite` archive in one transaction. Identical
imports are skipped and conflicting IDs abort the transaction. This offline
operation requires the original files under `.tfe/evidence/experiments/final`
and the manifest and Luna extension in `artifacts/validacion-complementaria-defensa/500x9`.
The original JSON stays intact, including its statistical qualification.
The extension excludes the ten pilot questions and checks all 490 × 9 unique
observations before scoring them with the original weights.

The headline reports the top observed weighted score, including ties. The
interval compares paired quality separately. The chart shows both global score
and quality on a 100-point scale. The extension supplies mean per-question
quality. Other reports use weighted component means (40% correctness, 30%
completeness, 20% Recall@10 and 10% nDCG@10, renormalized when missing).
The detailed table keeps the original 0–1 score and separate retrieval metrics.

## Home page as the main entry

`/app/frontend/src/pages/HomePage.tsx` is the main entry point. It keeps one selected corpus as the shared source of truth for import, corpus browsing, strategy visualization, and inline calibration.

The corpus browser explains the Parquet contract where `queries.parquet` holds the questions, `qrels.parquet` holds relevance judgments that join questions to documents, and `corpus.parquet` holds the retrievable evidence. Its directed lineage explicitly connects `queries → qrels → corpus`, making the join path clear for filter debugging and reproducible strategy comparisons. Deleting the selected corpus is available beside its selector, but always requires an explicit confirmation because it also removes local indexes, calibrations, and chat history. Compact tags immediately below the selector summarize corpus count, documents, and characters; there is no separate corpus-management page.

Corpus import uses the same compact selection-card pattern as the optional JSONL calibration sample: describe the expected ZIP on the left and expose one explicit ZIP selector on the right. The required contract stays inside that card, immediately below the selector row, so the help is visually and semantically attached to its file control. After `RUN`, an accessible full-page overlay blocks the application until the background index job completes or fails; this prevents duplicate submissions and makes the asynchronous index phase visible. A shared page toast reports the terminal result as completed, failed, or cancelled without duplicating notifications during polling. On successful completion the page scrolls to the corpus browser, using reduced motion when requested. ZIP validation and the derived corpus name remain unchanged.

When deleting a corpus, the confirmation explains that active index or calibration jobs are cancelled first. The browser waits for the job to become terminal before it removes corpus data, indexes, calibrations, and chats; this prevents a worker from writing into files being removed.

## UI and backend alignment

The current canonical Home flow is import corpus, browse corpus, choose a strategy, and configure calibration inline. The selected corpus is shared by the browser, strategy visualization, and calibration. Section links scroll once on navigation, even when calibration or reports load asynchronously. Switching strategy tabs updates the diagram in place and keeps the reader in the comparison. Content and query-id filters debounce, and execution stays blocked until backend-reported requirements are satisfied.

The frontend is not a separate source of truth. It reflects backend concepts:

- projects and corpus records come from the backend API
- strategies are listed from backend strategy metadata
- calibration uses the same weighted metrics and execution rules as the backend service
- chat and calibration views share the same model vocabulary: strategies, projects, runs, and citations

The chat header is shown only when at least one corpus project exists. It selects one project and exposes compatible strategies in a compact dropdown with checkboxes, preserving multi-selection without expanding the header. A one-strategy question uses the regular chat operation; a multi-strategy question creates one conversation turn and persists one response per selected strategy, so the answers can be compared without duplicating the question. Multi-strategy requests use an NDJSON progress stream: the UI leaves the new-chat surface as soon as the backend creates the conversation, identifies the active strategy, and adds each answer as it completes. Pending, failed, and skipped strategies remain explicit, and optimistic answers stay visible while React Query reconciles the persisted conversation. The new-chat surface shows corpus questions directly beneath `RAG Optimizer`, without an extra heading.

The strategy detail explains the retrieval path, provider boundary, prerequisite index, and expected trade-off for each strategy. Calibration is a separate section immediately after the strategy comparison. Its corpus combobox stays synchronized with the selected Home corpus, while provider, `top-k`, and candidate settings remain in the corresponding strategy cards instead of being repeated in the calibration context.

The calibration sections explain their own operating constraints: corpus/sample fixes the common evidence, question count selects a stratified sample, p95 can exclude slow strategies from the recommendation, and JSONL provides a validated repeatable sample. Decision weights are normalized relative priorities for the final ranking, not changes to measured metrics. Strategy cards share the detailed strategy explanation from the comparison view, keep their relevant controls visible before selection, and place a CPU/API tag in the upper-right corner. They expose only starting parameters; the resolved automatic policy and final campaign budget are confirmed in the modal. Starting a pending plan closes that review modal before the non-dismissible processing modal is presented, so the two never overlap; a failed start reopens the review only for an explicit retry. If an index is missing, confirmation starts one preparation job that builds the lexical index and, only when selected strategies require them, local Dense and/or OpenAI Dense indexes. The processing modal lists every strategy in the frozen plan and reports its state; the running row includes the persisted question count, without a duplicate trial subtitle. Older campaigns without that projection fall back to an unattributed campaign summary. Its JSONL help stays inside the selector card below the file row and links to `/rag-calibration-sample.jsonl`; every non-empty line needs `query_id` and `text`, with a unique ID that exists in both qrels and gold for the selected corpus.

This alignment matters for future work: if backend strategy IDs or bundle semantics change, the UI must be updated in lockstep.

## Key components and pages

Useful source files:

- `/app/frontend/src/components/AppShell.tsx` — shared shell and navigation
- `/app/frontend/src/components/CorpusImportForm.tsx` — corpus import flow
- `/app/frontend/src/components/RagArchitectureFlow.tsx` — architecture diagrams for strategies
- `/app/frontend/src/components/SearchChatsModal.tsx` — chat search UI
- `/app/frontend/src/pages/CalibrationPage.tsx` — calibration workflow
- `/app/frontend/src/pages/ChatPage.tsx` — chat conversation workflow

Tests exist beside most of these components and pages, which makes the frontend a good place to check behavior changes.

The desktop sidebar is 228 px wide when expanded and 64 px when collapsed. Its compact toggle sits beside `RAG Optimizer`, uses direction-specific sidebar icons, and the decorative brand mark is intentionally omitted.

All application modals use the shared `Modal` component. Their outer surface is intentionally borderless; only internal header and footer dividers may remain to preserve the content hierarchy.

Chat search uses a short fade and scale on open and close, with reduced motion respected. Deleting a conversation switches the same dialog to a confirmation view. Cancel returns to the search with its filter intact. A failed deletion can be retried in the same view. The strategy selector closes with Escape or an outside click, and a missing index is explained in the chat header with a link to calibration.

The footer of the desktop sidebar contains `Settings`, not provider indicators. `/settings` follows the settings-page pattern used by the reference app: OpenAI, Cohere, and Agent tabs with a single `Save` action. A configured key is shown only as a masked input placeholder; the API never returns raw values. The OpenAI and Cohere fields link to their official API keys pages in a new tab.

Analytics appears immediately after calibration only when at least one automatic terminal report exists. Agentic terminal campaigns load their report, exports, Pareto/sensitivity evidence, best-candidate metric table, and quality-by-strategy-and-execution bars through `GET /api/calibration-experiments`. The best-candidate table keeps the frozen strategy order until the user selects a sortable header; every sortable column exposes its direction to assistive technology and the first column numbers the visible rows. The candidate matrix keeps strategy, ID, score and copy controls in place while users switch between Calidad, Latencia, Coste, Privacidad and Estabilidad. Each category shows the relative weight saved in the experiment plan, falling back to the report provenance. Reports without a valid weight set show only the category names. Selecting a category changes visible metrics without recalculating scores or using the current form. Narrow reports wrap metrics into labeled rows without horizontal scrolling. Copying a configuration gives feedback in the same row and allows retry on failure. The optional sensitivity section starts collapsed and shows how often each configuration ranks first across weight combinations. Its Pareto summary replaces repeated candidate cards. JSON exports retain the Pareto IDs and limitations. The report still shows failures, sample sizes and confidence intervals where available. Its report picker accepts one to three terminal reports from the same corpus. One selected report remains the explicit primary report that controls the visible Analytics, JSON/Markdown export, and confirmed deletion; the additional selections only define the advisor's comparison scope. Each picker row exposes status, sample size, strategy count, and profile so the user can choose comparable evidence without opening every report. The executive recommendation includes readable when-to-use and when-to-avoid criteria for the recommended or reference alternative instead of exposing the raw per-strategy JSON; detailed evidence remains collapsed until requested. A desktop chat launcher bounces discreetly whenever any part of that primary Analytics section intersects the viewport; selecting it opens the report-anchored floating chat, and its minimise control returns it to the launcher. The report tables adapt to their container width. The copy status is positioned relative to its cell so the accessibility announcement cannot expand the page. Every advisor request sends the currently selected report IDs, with the primary first. The backend reuses recent persisted turns for follow-up questions, reads only those selected JSON reports, and labels non-equivalent comparisons as directional. With one report it answers directly without explaining the obvious absence of comparison inputs; with several it compares them only when the question calls for a comparison. It is never general chat, another corpus, or web research. The existing manual-history comparison remains available as a subordinate section for archived legacy calibrations.

The per-question-type breakdown uses the same visible panel header and descriptive hierarchy as the best-candidate matrix, with a compact accessible table rather than a collapsed disclosure or raw JSON. It reports questions, evaluations with and without failure, evidence level, classification, and the recommended or best-observed strategy; the same structured summary remains in the JSON export for reproducibility.

## What to watch when changing frontend behavior

- Preserve route redirects and page names unless the product map changes deliberately.
- Keep the strategy labels and descriptions synchronized with backend metadata.
- If you change the corpus contract or strategy availability rules, update the explanatory copy in the home page.
- Prefer using the backend as the source of truth instead of hardcoding status in the UI.

## Key references

- `/app/frontend/src/App.tsx`
- `/app/frontend/src/pages/HomePage.tsx`
- `/app/frontend/src/pages/CalibrationPage.tsx`
- `/app/frontend/src/pages/ChatPage.tsx`
- `/app/frontend/src/components/AppShell.tsx`
- `/app/frontend/src/components/RagArchitectureFlow.tsx`
