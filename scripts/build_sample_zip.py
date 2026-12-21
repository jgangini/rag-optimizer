from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

from rag_calibrator.corpus import sample_corpus
from rag_calibrator.corpus_io import validate_bundle


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "corpora" / "enterprise-rag-bench-slice-500x5000"
DEFAULT_OUTPUT = ROOT / "data" / "corpus"
ARTIFACT_FILES = (
    "corpus.parquet",
    "queries.parquet",
    "qrels.parquet",
    "gold.parquet",
    "manifest.json",
)


def _counts(path: Path) -> tuple[int, int]:
    info = validate_bundle(path)
    counts = info.manifest.get("counts", {})
    return int(counts["queries"]), int(counts["documents"])


def _assert_counts(path: Path, *, queries: int, documents: int) -> None:
    actual_queries, actual_documents = _counts(path)
    if (actual_queries, actual_documents) != (queries, documents):
        raise ValueError(
            f"Unexpected bundle size for {path}: "
            f"{actual_queries} queries and {actual_documents} documents"
        )


def _write_zip(bundle: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ARTIFACT_FILES:
            archive.write(bundle / name, name)
    temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build validated Browser benchmark ZIP fixtures.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    _assert_counts(source, queries=500, documents=5000)

    with tempfile.TemporaryDirectory(prefix="rag-calibrator-5x50-") as temporary:
        small_bundle = Path(temporary) / "enterprise-rag-bench-5x50"
        sample_corpus(
            source,
            small_bundle,
            questions=5,
            documents=50,
            seed=args.seed,
            force=True,
        )
        _assert_counts(small_bundle, queries=5, documents=50)
        _write_zip(small_bundle, output_dir / "enterprise-rag-bench-5x50.zip")

    _write_zip(source, output_dir / "enterprise-rag-bench-500x5000.zip")
    print(
        json.dumps(
            {
                "small": str(output_dir / "enterprise-rag-bench-5x50.zip"),
                "full": str(output_dir / "enterprise-rag-bench-500x5000.zip"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
