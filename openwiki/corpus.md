# Corpus and data contract

## Canonical bundle

The repository treats the corpus as a versioned evaluation bundle. The canonical contract is documented in `/README.md` and implemented in `/app/backend/src/rag_calibrator/corpus_io.py` and `/app/backend/src/rag_calibrator/corpus.py`.

The current canonical v2 bundle contains:

- `corpus.parquet`
- `queries.parquet`
- `qrels.parquet`
- `gold.parquet`
- `manifest.json`

The README still notes that JSONL is supported for migrating older bundles or exporting audit evidence; this page defines Parquet as the preferred current format.

## Why the contract exists

The bundle keeps all strategies on the same evidence so the project can compare retrieval quality, latency, and cost fairly. IDs are the important join keys:

- `query_id` links `queries`, `qrels`, and `gold`
- `doc_id` links `qrels` to `corpus`

The project avoids leaking `gold` or `qrels` into retrieval-time code.

## Markdown import path

The product also supports a ZIP of Markdown notes as an exploratory corpus. This is not the same as the Parquet benchmark bundle.

From `/README.md` and `/app/backend/src/rag_calibrator/corpus.py`:

- original Markdown files are preserved under `notes/`
- the runtime generates canonical rows for indexing and chat use
- `documents.sqlite` is the query surface for Agentic RAG
- chat is allowed in exploratory mode, but benchmark calibration is only enabled once `queries.parquet`, `qrels.parquet`, and `gold.parquet` are present

This distinction is important for future agents: Markdown import is for exploration, while Parquet is for benchmark-grade evaluation.

## Corpus tooling

The backend CLI includes:

- `rag-calibrator corpus build-enterprise`
- `rag-calibrator corpus sample`
- `rag-calibrator corpus migrate`

`/scripts/build_enterprise_corpus.py` and `/scripts/build_sample_zip.py` are helper scripts used to produce canonical corpus artifacts and the sample ZIP.

## Browser fixtures

data/corpus is an ignored local fixture directory. scripts/build_sample_zip.py validates the 500x5000 bundle, creates a deterministic 5x50 derivative, and writes both importable ZIP files. The 5x50 file is the low-cost real OpenAI acceptance fixture; 500x5000 is only for an explicit full regression.

## What to watch when changing corpus behavior

- Preserve stable IDs and manifest revision behavior.
- Keep import and validation logic in sync with the corpus contract.
- Do not document or rely on secret-bearing `.env` values; only the placeholder examples in `.env.example` are safe to reference.
- If you change the bundle shape, update the CLI, the docs, the sample corpus generator, and the tests together.

## Key references

- `/app/backend/src/rag_calibrator/corpus.py`
- `/app/backend/src/rag_calibrator/corpus_io.py`
- `/app/backend/src/rag_calibrator/cli.py`
- `/scripts/build_enterprise_corpus.py`
- `/scripts/build_sample_zip.py`
- `/app/frontend/src/pages/HomePage.tsx`
