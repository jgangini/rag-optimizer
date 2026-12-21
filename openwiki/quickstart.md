# OpenWiki quickstart

`RAG Calibrator` is a local experimental workbench for comparing RAG strategies on the same corpus, the same questions, and the same evaluation rules. It ships a Python backend, a React frontend, CLI commands for corpus/project/index/calibration workflows, and Docker Compose for running the full app stack.

Start here if you need a map of the repository.

## What this repository does

- Builds and migrates corpus bundles for RAG evaluation.
- Creates local projects from a corpus, builds lexical and dense indexes, and runs chat or calibration jobs.
- Compares retrieval strategies such as BM25, dense search, hybrid RRF, reranking, and agentic search under a shared evaluation protocol.
- Exposes the same core workflows through the CLI, FastAPI, and the web UI.

The top-level README describes the product in Spanish and gives the canonical quickstart commands; OpenWiki turns that into a navigable source map.

## Main domains

- [Architecture](architecture.md) — repository structure, runtime entrypoints, and deployment shape.
- [Corpus and data contract](corpus.md) — Parquet v2 bundle format, JSONL migration, Markdown import, and sample corpus generation.
- [Strategies and calibration](strategies-and-calibration.md) — strategy registry, availability rules, metrics, recommendation scoring, and calibration flow.
- [Frontend workflows](frontend.md) — routes, pages, and UI behavior.
- [Testing and operations](testing-and-operations.md) — important test commands, environment variables, and docker usage.

## Source map

Useful source files to read next:

- `/README.md`
- `/app/backend/pyproject.toml`
- `/app/backend/src/rag_calibrator/cli.py`
- `/app/backend/src/rag_calibrator/api.py`
- `/app/backend/src/rag_calibrator/corpus.py`
- `/app/backend/src/rag_calibrator/calibration.py`
- `/app/backend/src/rag_calibrator/strategies.py`
- `/app/backend/src/rag_calibrator/models.py`
- `/app/frontend/src/App.tsx`
- `/app/frontend/src/pages/HomePage.tsx`
- `/docker/compose.yaml`
- `/scripts/build_sample_zip.py`
- `/scripts/bootstrap-browser-fixture.ps1`

## Working assumptions for future changes

- The backend is authoritative for corpus/index/calibration logic.
- The frontend is a thin workflow layer over backend APIs and shared strategy metadata.
- `openwiki/` should stay concise and opinionated: one canonical page per major domain, with source links inline rather than exhaustive file lists.
- The low-cost Browser acceptance flow uses the real OpenAI dense index on the 5x50 fixture; a missing OPENAI_API_KEY is a blocking configuration error for that flow.

If you are changing behavior, read the relevant domain page first, then the referenced source files and tests.
