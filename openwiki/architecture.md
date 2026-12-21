# Architecture

## Repository shape

The product is split into three main execution surfaces:

- `app/backend/` — Python package `rag_calibrator`, plus backend tests.
- `app/frontend/` — Vite/React TypeScript app.
- `docker/` — Compose and container images for the local deployment.

The backend package is published from `app/backend/pyproject.toml` and installs the CLI entrypoint `rag-calibrator`. The frontend package is a standalone app with its own `package.json` and build/test scripts.

## Runtime entrypoints

### Backend

The Python CLI in `/app/backend/src/rag_calibrator/cli.py` is the main operator surface. It exposes subcommands for:

- `corpus build-enterprise`
- `corpus sample`
- `corpus migrate`
- `strategy list`
- `project create` / `project list`
- `index build`
- `chat`
- `calibrate run` / `status` / `cancel` / `export`
- `experiment plan` / `approve` / `run` / `list` / `status` / `pause` /
  `resume` / `cancel` / `export`
- `serve`

The FastAPI app in `/app/backend/src/rag_calibrator/api.py` exposes the same domain through HTTP endpoints. Multi-strategy chat keeps the synchronous comparison endpoint for compatibility and also exposes an NDJSON stream that emits conversation, strategy-start, strategy-result, failure, and completion events. The conversation and user message are persisted before the first strategy runs; strategy execution remains serial to preserve ordered history and avoid local model/GPU contention. The API uses a single worker executor for jobs, which is deliberate: the codebase treats the product as a local single-user MVP and serializes model/GPU work instead of introducing a distributed queue.

### Frontend

The React app in `/app/frontend/src/App.tsx` routes to four main pages:

- `/home`
- `/corpus`
- `/chat`
- `/calibration`

`/projects` redirects to `/corpus`. The home page combines corpus import, strategy explanation, and calibration workbench elements into a single starting surface.

### Deployment

`/docker/compose.yaml` runs:

- `backend` on port `8000` inside the container
- `frontend` on a host port defaulting to `8080`

The backend container mounts:

- `../data/corpora` read-only for imports
- `../data/corpus` read-only for Browser fixtures
- `../data/models` for local model caches
- a named volume for persistent application state

The frontend depends on the backend health check and serves the built UI through nginx. The `/api/` proxy disables response buffering and allows a five-minute read interval so incremental chat events reach the browser while a slow agentic strategy is running.

## State and storage

The application keeps persistent state under the repository-managed `data/` tree and runtime state in a project home directory controlled by `RAG_CALIBRATOR_HOME` in Compose.

Important storage concepts visible in source:

- project metadata and run records live in `ProjectStore` (`/app/backend/src/rag_calibrator/storage.py`)
- corpora are validated through `corpus_io`
- lexical and dense indexes are derived artifacts under each project directory
- conversations and calibration results are managed by backend services, not by the frontend

Agentic calibration campaigns keep the existing `runs` row as their parent
(`kind="calibration_experiment"`) and persist resumable detail in exactly three focused
tables: `campaign_trials`, `campaign_observations`, and `campaign_events`. The campaign
worker executes trials directly instead of submitting child jobs to the same single-thread
executor. Active campaigns become `paused` after process recovery; their deterministic
trial/query identifiers make `resume` idempotent. Completed reports seal a compact evidence
packet into the parent result so archived recommendations survive corpus deletion.

Campaign responsibilities are split across `experiment_models.py` (contracts),
`experiment_math.py` (deterministic statistics), `experiment_store.py` (focused
persistence), `experiment_advisor.py` (bounded OpenAI Responses client),
`experiment_service.py` (orchestration), and `experiment_api.py` (HTTP router). This keeps
the Graphify bridge nodes `ProjectStore`, `CalibrationService`, and `create_app()` from
absorbing the experimental implementation.

## Design constraints

The codebase is intentionally optimized for repeatable local experiments:

- local lexical search uses SQLite FTS5 rather than a separate search service
- dense search uses local Nomic embeddings by default
- OpenAI and Cohere are optional and only enabled when their environment variables are present
- the same shared services back both CLI and HTTP paths, so behavior should stay aligned across interfaces

## What to watch when changing architecture

- Keep CLI and API behavior consistent; tests rely on shared service logic.
- Avoid introducing a second pipeline implementation in the frontend.
- Be cautious with the single-worker job model; it is a documented simplification, not an accidental omission.
- If storage semantics change, update both the backend service layer and the documentation around corpus/revision handling.

## Key references

- `/app/backend/src/rag_calibrator/cli.py`
- `/app/backend/src/rag_calibrator/api.py`
- `/app/backend/src/rag_calibrator/services.py`
- `/app/backend/src/rag_calibrator/storage.py`
- `/app/backend/src/rag_calibrator/strategies.py`
- `/app/frontend/src/App.tsx`
- `/docker/compose.yaml`
- `/README.md`
