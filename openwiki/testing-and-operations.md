# Testing and operations

## Test surfaces

The repository has separate Python and frontend test suites.

### Backend

The backend uses `pytest` from `app/backend/pyproject.toml`. The tests in `/app/backend/tests/` cover:

- corpus behavior
- API endpoints
- CLI commands
- calibration math and recommendation logic
- provider availability and strategy snapshots
- retrieval and storage behavior
- markdown ingestion
- experiment split/canonicalization, Pareto/bootstrap/sensitivity, persistence, advisor
  scope, pause/resume, budgets, reports, API, and CLI parity

Pytest assigns a temporary `RAG_CALIBRATOR_HOME` before collecting API tests. Importing
the API initializes recovery, which would otherwise pause live local experiments.

### Frontend

The frontend uses Vitest from `app/frontend/package.json`. Tests are colocated with components and pages and cover shell/layout, modal behavior, page workflows, and API helpers.

## Useful commands

From `/README.md` and the package metadata:

### Backend

```powershell
cd app/backend
uv venv
uv pip install -e ".[dev]"
pytest
rag-calibrator serve
```

### Frontend

```powershell
cd app/frontend
npm ci
npm run dev
npm test
npm run build
```

The frontend suite also covers the optional use-case phase, opt-in context suggestions,
automatic policy budget confirmation, index-to-campaign sequencing, frozen plan approval,
report recommendations, parameter adoption without an automatic run, and DOM accessibility.
Visual acceptance must use DOM/accessibility state; screenshots are not verification evidence.

### Docker Compose

```powershell
docker compose -f docker/compose.yaml up --build
```

The Compose file starts the backend and frontend together and is the easiest way to run the full application stack locally.

## Real Browser acceptance

Run scripts/build_sample_zip.py followed by scripts/bootstrap-browser-fixture.ps1 -Fixture 5x50.

The bootstrap imports the ZIP through the production API, waits for the real OpenAI dense index, and fails when OPENAI_API_KEY is absent. Browser verification uses DOM/accessibility state only; screenshots are not evidence.

## Environment and configuration

The repository keeps live secrets out of version control.

Important setup facts visible in source and README:

- backend credentials can bootstrap from `OPENAI_API_KEY` and `COHERE_API_KEY`; `/settings` can persist local Docker credentials in `calibrator-state` and returns only masked values
- `.env.example` contains placeholder configuration values and revision pins for reproducibility
- the backend CLI loads a local `.env` file without overriding already-set environment variables
- `RAG_CALIBRATOR_WEB_PORT` controls the frontend port bound to `127.0.0.1` in Compose
- `RAG_CALIBRATOR_HOME` and `RAG_CALIBRATOR_MODEL_CACHE` are used in Compose to isolate runtime state

## Operational guardrails

- Keep secrets out of docs, screenshots, and logs.
- The backend is intentionally tolerant of missing provider credentials at startup; availability is checked at strategy-selection time.
- The single-worker job model is a conscious simplification for a local MVP.
- Multi-strategy chat progress is connection-bound NDJSON; nginx buffering must remain disabled for `/api/`, and disconnecting the browser can stop the remaining comparison work.
- Corpus and model artifacts are stored locally, so changing revisions or model windows usually requires rebuilding indexes.

## Source references

- `/README.md`
- `/app/backend/pyproject.toml`
- `/app/frontend/package.json`
- `/docker/compose.yaml`
- `/app/backend/src/rag_calibrator/cli.py`
- `/app/backend/src/rag_calibrator/strategies.py`
- `/app/backend/tests/`
- `/app/frontend/src/`
