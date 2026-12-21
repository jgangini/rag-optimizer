from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rag_calibrator.corpus_io import write_rows
from rag_calibrator.retrieval import (
    MAX_TOOL_OUTPUT_BYTES,
    _bounded_tool_json,
    build_dense_index,
    build_lexical_index,
    reciprocal_rank_fusion,
    search_dense,
    search_lexical,
)


def _corpus(tmp_path: Path, format: str = "jsonl") -> Path:
    corpus = tmp_path / f"corpus-{format}"
    corpus.mkdir()
    rows = [
        {
            "doc_id": "alpha",
            "title": "Límite por archivo",
            "text": "El límite de archivo es diez MiB.",
            "source_type": "github",
            "path": "github/alpha.json",
            "content_hash": "a",
        },
        {
            "doc_id": "beta",
            "title": "Tamaño total",
            "text": "El tamaño total de la solicitud es cincuenta MiB.",
            "source_type": "slack",
            "path": "slack/beta.json",
            "content_hash": "b",
        },
        {
            "doc_id": "gamma",
            "title": "Carga multipart",
            "text": "La carga combina límites de archivo y solicitud.",
            "source_type": "confluence",
            "path": "confluence/gamma.json",
            "content_hash": "c",
        },
    ]
    if format == "jsonl":
        (corpus / "corpus.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        manifest = {"revision": "fixture-revision"}
    else:
        stats = write_rows(corpus / "corpus.parquet", "corpus", rows, format="parquet")
        manifest = {
            "schema_version": 2,
            "format": "parquet",
            "artifacts": {"corpus": "corpus.parquet"},
            "sha256": {"corpus.parquet": stats.sha256},
            "revision": "fixture-revision",
        }
    (corpus / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return corpus


def test_lexical_index_is_idempotent_and_unicode_aware(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    index = tmp_path / "index"

    first = build_lexical_index(corpus, index)
    second = build_lexical_index(corpus, index)
    hits = search_lexical(index / "documents.sqlite", "limite archivo", top_k=2)

    assert first == second
    assert first["documents"] == 3
    assert hits[0].doc_id == "alpha"


def test_jsonl_and_parquet_produce_the_same_lexical_ranking(tmp_path: Path) -> None:
    jsonl = _corpus(tmp_path, "jsonl")
    parquet = _corpus(tmp_path, "parquet")
    jsonl_index = tmp_path / "index-jsonl"
    parquet_index = tmp_path / "index-parquet"

    build_lexical_index(jsonl, jsonl_index)
    build_lexical_index(parquet, parquet_index)

    jsonl_hits = search_lexical(jsonl_index / "documents.sqlite", "limite archivo", top_k=3)
    parquet_hits = search_lexical(
        parquet_index / "documents.sqlite", "limite archivo", top_k=3
    )
    assert [(hit.doc_id, hit.score) for hit in jsonl_hits] == [
        (hit.doc_id, hit.score) for hit in parquet_hits
    ]


def test_reciprocal_rank_fusion_ignores_duplicates_and_breaks_ties_stably() -> None:
    ranking = reciprocal_rank_fusion([["b", "a", "a"], ["a", "b"]], k=60)

    assert [doc_id for doc_id, _ in ranking] == ["a", "b"]
    assert ranking[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert ranking[1][1] == pytest.approx(1 / 61 + 1 / 62)


def test_bounded_tool_output_remains_valid_json() -> None:
    output = _bounded_tool_json(
        {"doc_id": "a", "quote": "á" * MAX_TOOL_OUTPUT_BYTES, "path": "a.json"}
    )

    parsed = json.loads(output)
    assert len(output.encode("utf-8")) <= MAX_TOOL_OUTPUT_BYTES
    assert parsed["truncated"] is True
    assert parsed["quote"]


def test_dense_index_returns_known_neighbour(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    index = tmp_path / "index"
    build_lexical_index(corpus, index)
    vectors = {
        "Límite": [1.0, 0.0],
        "Tamaño": [0.0, 1.0],
        "Carga": [0.7, 0.7],
    }

    def embed(texts: list[str], input_type: str) -> np.ndarray:
        if input_type == "search_query":
            return np.asarray([[1.0, 0.0]], dtype=np.float32)
        return np.asarray(
            [
                next(value for prefix, value in vectors.items() if text.startswith(prefix))
                for text in texts
            ],
            dtype=np.float32,
        )

    build_dense_index(corpus, index, embed, batch_size=2)
    hits = search_dense(index, index / "documents.sqlite", "archivo", embed, top_k=2)

    assert hits[0].doc_id == "alpha"
    assert {hit.doc_id for hit in hits} == {"alpha", "gamma"}


def test_dense_manifest_rejects_a_different_embedding_model(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    index = tmp_path / "index"

    class Embedder:
        revision = "test-revision"
        max_seq_length = 512

        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def embed(self, texts: list[str], input_type: str) -> np.ndarray:
            del input_type
            return np.asarray([[len(text), 1.0] for text in texts], dtype=np.float32)

    manifest = build_dense_index(corpus, index, Embedder("model-a").embed, batch_size=2)

    assert manifest["embedding_model"] == "model-a"
    assert manifest["embedding_revision"] == "test-revision"
    assert manifest["embedding_max_seq_length"] == 512
    with pytest.raises(FileExistsError, match="embedding model mismatch"):
        build_dense_index(corpus, index, Embedder("model-b").embed, batch_size=2)

    with pytest.raises(FileExistsError, match="token window mismatch"):
        different_window = Embedder("model-a")
        different_window.max_seq_length = 256
        build_dense_index(corpus, index, different_window.embed, batch_size=2)


def test_dense_search_rejects_misaligned_id_manifest(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    index = tmp_path / "index"

    def embed(texts: list[str], input_type: str) -> np.ndarray:
        del input_type
        return np.asarray([[1.0, float(index)] for index, _text in enumerate(texts)])

    build_lexical_index(corpus, index)
    build_dense_index(corpus, index, embed, batch_size=2)
    with (index / "dense.ids.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"doc_id": "extra"}) + "\n")

    with pytest.raises(ValueError, match="id mismatch"):
        search_dense(index, index / "documents.sqlite", "archivo", embed)
