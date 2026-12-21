from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from rag_calibrator.corpus_io import bundle_revision, iter_rows
from rag_calibrator.models import SearchHit

MAX_TOOL_OUTPUT_BYTES = 50 * 1024
MAX_TOOL_RESULTS = 30
MAX_READ_LINES = 200


def _corpus_revision(corpus_dir: Path) -> str:
    return bundle_revision(corpus_dir)


def build_lexical_index(corpus_dir: Path, index_dir: Path, force: bool = False) -> dict[str, Any]:
    corpus = corpus_dir.expanduser().resolve()
    target = index_dir.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    revision = _corpus_revision(corpus)
    database = target / "documents.sqlite"
    manifest_path = target / "lexical.manifest.json"
    if database.is_file() and manifest_path.is_file() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("revision") == revision:
            return manifest
        raise FileExistsError(f"Lexical index belongs to a different corpus revision: {target}")

    temporary = target / f".documents.sqlite.tmp-{os.getpid()}"
    temporary.unlink(missing_ok=True)
    started = perf_counter()
    connection = sqlite3.connect(temporary)
    count = 0
    try:
        connection.executescript(
            """
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            CREATE TABLE documents (
                rowid INTEGER PRIMARY KEY,
                doc_id TEXT NOT NULL UNIQUE,
                source_type TEXT NOT NULL,
                path TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                content_hash TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE documents_fts USING fts5(
                title,
                text,
                content='documents',
                content_rowid='rowid',
                tokenize='unicode61 remove_diacritics 2'
            );
            """
        )
        batch: list[tuple[str, str, str, str, str, str]] = []
        for document in iter_rows(corpus, "corpus"):
            batch.append(
                (
                    document["doc_id"],
                    document.get("source_type", ""),
                    document.get("path", ""),
                    document.get("title", ""),
                    document.get("text", ""),
                    document.get("content_hash", ""),
                )
            )
            if len(batch) >= 1_000:
                connection.executemany(
                    "INSERT INTO documents"
                    "(doc_id,source_type,path,title,text,content_hash) "
                    "VALUES(?,?,?,?,?,?)",
                    batch,
                )
                count += len(batch)
                batch.clear()
        if batch:
            connection.executemany(
                "INSERT INTO documents"
                "(doc_id,source_type,path,title,text,content_hash) "
                "VALUES(?,?,?,?,?,?)",
                batch,
            )
            count += len(batch)
        connection.execute("INSERT INTO documents_fts(documents_fts) VALUES('rebuild')")
        connection.execute("CREATE INDEX documents_doc_id ON documents(doc_id)")
        connection.commit()
    finally:
        connection.close()

    os.replace(temporary, database)
    manifest = {
        "revision": revision,
        "documents": count,
        "build_seconds": round(perf_counter() - started, 3),
        "database": database.name,
    }
    temp_manifest = target / f".lexical.manifest.json.tmp-{os.getpid()}"
    temp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_manifest, manifest_path)
    return manifest


def _fts_query(query: str) -> str:
    terms = re.findall(r"[\w-]+", query.casefold(), flags=re.UNICODE)
    unique = list(dict.fromkeys(term for term in terms if len(term) > 1))[:32]
    if not unique:
        raise ValueError("Question does not contain searchable terms")
    return " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in unique)


def search_lexical(
    database: Path,
    query: str,
    top_k: int = 10,
    source_type: str | None = None,
) -> list[SearchHit]:
    if top_k < 1:
        return []
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    try:
        source_clause = " AND d.source_type = ?" if source_type else ""
        parameters: tuple[Any, ...] = (
            (_fts_query(query), source_type, top_k) if source_type else (_fts_query(query), top_k)
        )
        rows = connection.execute(
            f"""
            SELECT d.doc_id, d.title, d.text, d.source_type, d.path,
                   -bm25(documents_fts, 3.0, 1.0) AS score
            FROM documents_fts
            JOIN documents d ON d.rowid = documents_fts.rowid
            WHERE documents_fts MATCH ?
            {source_clause}
            ORDER BY bm25(documents_fts, 3.0, 1.0)
            LIMIT ?
            """,
            parameters,
        ).fetchall()
    finally:
        connection.close()
    return [SearchHit(**dict(row)) for row in rows]


def documents_by_id(database: Path, doc_ids: Sequence[str]) -> dict[str, SearchHit]:
    if not doc_ids:
        return {}
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    placeholders = ",".join("?" for _ in doc_ids)
    try:
        rows = connection.execute(
            "SELECT doc_id,title,text,source_type,path,0.0 AS score "
            f"FROM documents WHERE doc_id IN ({placeholders})",
            tuple(doc_ids),
        ).fetchall()
    finally:
        connection.close()
    return {row["doc_id"]: SearchHit(**dict(row)) for row in rows}


def _version_context(hit: SearchHit) -> list[str]:
    """Expose dated revision clues, not a document timestamp inferred from arbitrary dates."""
    lines = hit.text[:2_000].replace("\\n", "\n").splitlines()
    clues = []
    for line in lines:
        if re.search(r"\b(?:20\d\d-\d\d-\d\d)\b", line) and re.search(
            r"updat|revis|supersed|effective|replac|actualiza|sustitu|vigenc|modific",
            line, re.IGNORECASE,
        ):
            clues.append(line.strip()[:220])
            if len(clues) == 2:
                break
    return clues


class CorpusTools:
    def __init__(
        self,
        database: Path,
        *,
        dense_index_dir: Path | None = None,
        dense_embed: Callable[[Sequence[str], str], np.ndarray] | None = None,
    ) -> None:
        self.database = database.resolve()
        if not self.database.is_file():
            raise FileNotFoundError(f"Index not found: {self.database}")
        if (dense_index_dir is None) != (dense_embed is None):
            raise ValueError("Dense document search requires both an index and an embedder")
        self.dense_index_dir = dense_index_dir.resolve() if dense_index_dir else None
        self.dense_embed = dense_embed

    def list_documents(
        self,
        source_type: str | None = None,
        path_prefix: str | None = None,
        limit: int = 30,
    ) -> str:
        limit = min(max(1, limit), 100)
        clauses = []
        values: list[Any] = []
        if source_type:
            clauses.append("source_type = ?")
            values.append(source_type)
        if path_prefix:
            clauses.append("path LIKE ? ESCAPE '\\'")
            escaped = path_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            values.append(f"{escaped}%")
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with sqlite3.connect(self.database) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT doc_id,title,source_type,path "
                f"FROM documents{where} ORDER BY path,doc_id LIMIT ?",
                (*values, limit),
            ).fetchall()
        return _bounded_tool_json([dict(row) for row in rows])

    def search_documents(self, query: str, source_type: str | None = None, limit: int = 10) -> str:
        limit = min(max(1, limit), MAX_TOOL_RESULTS)
        if len(query) > 2_000:
            return _bounded_tool_json({"error": "query must be 2000 characters or fewer"})
        try:
            if self.dense_index_dir and self.dense_embed:
                hits = search_dense(
                    self.dense_index_dir,
                    self.database,
                    query,
                    self.dense_embed,
                    limit,
                )
                if source_type:
                    hits = [hit for hit in hits if hit.source_type == source_type]
            else:
                hits = search_lexical(self.database, query, limit, source_type=source_type)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            return _bounded_tool_json({"error": str(exc)})
        payload = [
            {
                "doc_id": hit.doc_id,
                "title": hit.title,
                "source_type": hit.source_type,
                "path": hit.path,
                "snippet": hit.text[:min(600, 3000 // limit)],
                "revision_clues": _version_context(hit),
                "score": hit.score,
            }
            for hit in hits[:limit]
        ]
        return _bounded_tool_json(payload)

    def read_document(self, document_id: str, offset: int = 1, limit: int = 200) -> str:
        if len(document_id) > 256:
            return _bounded_tool_json({"error": "document_id must be 256 characters or fewer"})
        if offset < 1:
            return _bounded_tool_json({"error": "offset must be at least 1"})
        if limit < 1 or limit > MAX_READ_LINES:
            return _bounded_tool_json({"error": f"limit must be between 1 and {MAX_READ_LINES}"})
        with sqlite3.connect(self.database) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT doc_id,title,source_type,path,text FROM documents WHERE doc_id = ?",
                (document_id,),
            ).fetchone()
        if row is None:
            return _bounded_tool_json({"error": f"document not found: {document_id}"})
        lines = str(row["text"]).splitlines()
        excerpt = lines[offset - 1 : offset - 1 + limit]
        return _bounded_tool_json(
            {
                "doc_id": row["doc_id"],
                "title": row["title"],
                "source_type": row["source_type"],
                "path": row["path"],
                "start_line": offset,
                "end_line": offset + len(excerpt) - 1,
                "quote": "\n".join(excerpt),
                "total_lines": len(lines),
            }
        )


def _bounded_tool_json(value: Any, max_bytes: int = MAX_TOOL_OUTPUT_BYTES) -> str:
    def encode(item: Any) -> str:
        return json.dumps(item, ensure_ascii=False, separators=(",", ":"))

    output = encode(value)
    if len(output.encode("utf-8")) <= max_bytes:
        return output
    if isinstance(value, list):
        low, high = 0, len(value)
        while low < high:
            middle = (low + high + 1) // 2
            candidate = encode({"items": value[:middle], "truncated": True})
            if len(candidate.encode("utf-8")) <= max_bytes:
                low = middle
            else:
                high = middle - 1
        return encode({"items": value[:low], "truncated": True})
    if isinstance(value, dict) and isinstance(value.get("quote"), str):
        original = str(value["quote"])
        low, high = 0, len(original)
        while low < high:
            middle = (low + high + 1) // 2
            candidate_value = {**value, "quote": original[:middle], "truncated": True}
            if len(encode(candidate_value).encode("utf-8")) <= max_bytes:
                low = middle
            else:
                high = middle - 1
        if low:
            return encode({**value, "quote": original[:low], "truncated": True})
    return encode({"error": "tool output exceeded the byte limit", "truncated": True})


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    if k < 0:
        raise ValueError("RRF k must be non-negative")
    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] += 1.0 / (k + rank)
            best_rank[doc_id] = min(best_rank.get(doc_id, rank), rank)
    return sorted(scores.items(), key=lambda item: (-item[1], best_rank[item[0]], item[0]))


def _embedding_identity(
    embed: Callable[[Sequence[str], str], np.ndarray],
) -> tuple[str, str | None, int | None]:
    owner = getattr(embed, "__self__", None)
    model = getattr(owner, "model_name", None) or getattr(embed, "model_name", None)
    revision = getattr(owner, "revision", None) or getattr(embed, "revision", None)
    max_seq_length = getattr(owner, "max_seq_length", None) or getattr(
        embed, "max_seq_length", None
    )
    if not model:
        module = getattr(embed, "__module__", "unknown")
        name = getattr(embed, "__qualname__", type(embed).__qualname__)
        model = f"{module}.{name}"
    return (
        str(model),
        str(revision) if revision else None,
        int(max_seq_length) if max_seq_length is not None else None,
    )


def _normalized_vectors(values: Any, expected_dimension: int | None = None) -> np.ndarray:
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError("Embedding provider must return a two-dimensional matrix")
    if expected_dimension is not None and vectors.shape[1] != expected_dimension:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dimension}, got {vectors.shape[1]}"
        )
    if not np.all(np.isfinite(vectors)):
        raise ValueError("Embedding provider returned a non-finite value")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embedding provider returned a zero vector")
    return vectors / norms


def _validate_dense_index(
    index_dir: Path,
    manifest: dict[str, Any],
    *,
    expected_model: str | None = None,
    expected_revision: str | None = None,
    expected_max_seq_length: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    if expected_model is not None and manifest.get("embedding_model") != expected_model:
        raise ValueError(
            "Dense index embedding model mismatch: "
            f"expected {expected_model}, found {manifest.get('embedding_model')!r}"
        )
    if expected_revision is not None and manifest.get("embedding_revision") != expected_revision:
        raise ValueError(
            "Dense index embedding revision mismatch: "
            f"expected {expected_revision}, found {manifest.get('embedding_revision')!r}"
        )
    if (
        expected_max_seq_length is not None
        and manifest.get("embedding_max_seq_length") != expected_max_seq_length
    ):
        raise ValueError(
            "Dense index embedding token window mismatch: "
            f"expected {expected_max_seq_length}, "
            f"found {manifest.get('embedding_max_seq_length')!r}"
        )
    matrix = np.load(index_dir / "embeddings.f16.npy", mmap_mode="r")
    documents = int(manifest.get("documents", -1))
    dimension = int(manifest.get("dimension", -1))
    if matrix.ndim != 2 or matrix.shape != (documents, dimension):
        raise ValueError(
            "Dense index matrix does not match its manifest: "
            f"matrix={matrix.shape}, manifest={(documents, dimension)}"
        )
    if matrix.dtype != np.float16 or manifest.get("dtype") != "float16":
        raise ValueError("Dense index must use float16 embeddings")
    with (index_dir / "dense.ids.jsonl").open("r", encoding="utf-8") as handle:
        ids = [str(json.loads(line)["doc_id"]) for line in handle if line.strip()]
    if len(ids) != documents:
        raise ValueError(f"Dense index id mismatch: expected {documents}, found {len(ids)}")
    return matrix, ids


def build_dense_index(
    corpus_dir: Path,
    index_dir: Path,
    embed: Callable[[Sequence[str], str], np.ndarray],
    *,
    batch_size: int = 32,
    force: bool = False,
) -> dict[str, Any]:
    corpus = corpus_dir.expanduser().resolve()
    target = index_dir.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    revision = _corpus_revision(corpus)
    embedding_model, embedding_revision, embedding_max_seq_length = _embedding_identity(embed)
    manifest_path = target / "dense.manifest.json"
    embeddings_path = target / "embeddings.f16.npy"
    ids_path = target / "dense.ids.jsonl"
    if manifest_path.is_file() and embeddings_path.is_file() and ids_path.is_file() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("revision") == revision:
            try:
                _validate_dense_index(
                    target,
                    manifest,
                    expected_model=embedding_model,
                    expected_revision=embedding_revision,
                    expected_max_seq_length=embedding_max_seq_length,
                )
            except ValueError as exc:
                raise FileExistsError(
                    f"Dense index is incompatible; rebuild with force: {exc}"
                ) from exc
            return manifest
        raise FileExistsError(f"Dense index belongs to a different corpus revision: {target}")

    count = sum(1 for _ in iter_rows(corpus, "corpus"))
    documents = iter(iter_rows(corpus, "corpus"))
    first_batch = [item for _, item in zip(range(batch_size), documents, strict=False)]
    if not first_batch:
        raise ValueError("Cannot build a dense index from an empty corpus")
    first_vectors = _normalized_vectors(
        embed([_embedding_text(item) for item in first_batch], "search_document")
    )
    dimension = int(first_vectors.shape[1])
    temp_embeddings = target / f".embeddings.f16.npy.tmp-{os.getpid()}"
    temp_ids = target / f".dense.ids.jsonl.tmp-{os.getpid()}"
    matrix = np.lib.format.open_memmap(
        temp_embeddings, mode="w+", dtype=np.float16, shape=(count, dimension)
    )
    started = perf_counter()
    written = 0
    completed = False
    try:
        with temp_ids.open("w", encoding="utf-8", newline="\n") as ids_handle:
            written = _write_dense_batch(matrix, ids_handle, written, first_batch, first_vectors)
            batch: list[dict[str, Any]] = []
            for document in documents:
                batch.append(document)
                if len(batch) >= batch_size:
                    vectors = embed([_embedding_text(item) for item in batch], "search_document")
                    written = _write_dense_batch(matrix, ids_handle, written, batch, vectors)
                    batch.clear()
            if batch:
                vectors = embed([_embedding_text(item) for item in batch], "search_document")
                written = _write_dense_batch(matrix, ids_handle, written, batch, vectors)
        matrix.flush()
        if written != count:
            raise ValueError(f"Dense index row mismatch: expected {count}, wrote {written}")
        completed = True
    finally:
        del matrix
        if not completed:
            temp_embeddings.unlink(missing_ok=True)
            temp_ids.unlink(missing_ok=True)
    os.replace(temp_embeddings, embeddings_path)
    os.replace(temp_ids, ids_path)
    manifest = {
        "revision": revision,
        "documents": count,
        "dimension": dimension,
        "dtype": "float16",
        "embedding_model": embedding_model,
        "embedding_revision": embedding_revision,
        "embedding_max_seq_length": embedding_max_seq_length,
        "build_seconds": round(perf_counter() - started, 3),
    }
    temporary = target / f".dense.manifest.json.tmp-{os.getpid()}"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_path)
    return manifest


def _embedding_text(document: dict[str, Any]) -> str:
    return f"{document.get('title', '')}\n{document.get('text', '')}"[:32_000]


def _write_dense_batch(
    matrix: np.ndarray,
    ids_handle: Any,
    start: int,
    documents: Sequence[dict[str, Any]],
    vectors: np.ndarray,
) -> int:
    normalized = _normalized_vectors(vectors, expected_dimension=matrix.shape[1])
    if len(documents) != len(normalized):
        raise ValueError("Embedding provider returned the wrong number of vectors")
    matrix[start : start + len(documents)] = normalized.astype(np.float16)
    for document in documents:
        ids_handle.write(json.dumps({"doc_id": document["doc_id"]}) + "\n")
    return start + len(documents)


def search_dense(
    index_dir: Path,
    database: Path,
    query: str,
    embed: Callable[[Sequence[str], str], np.ndarray],
    top_k: int = 10,
    block_size: int = 16_384,
) -> list[SearchHit]:
    if top_k < 1:
        return []
    if block_size < 1:
        raise ValueError("block_size must be positive")
    manifest = json.loads((index_dir / "dense.manifest.json").read_text(encoding="utf-8"))
    embedding_model, embedding_revision, embedding_max_seq_length = _embedding_identity(embed)
    matrix, ids = _validate_dense_index(
        index_dir,
        manifest,
        expected_model=embedding_model,
        expected_revision=embedding_revision,
        expected_max_seq_length=embedding_max_seq_length,
    )
    query_vectors = _normalized_vectors(
        embed([query], "search_query"), expected_dimension=matrix.shape[1]
    )
    if len(query_vectors) != 1:
        raise ValueError("Embedding provider must return exactly one query vector")
    vector = query_vectors[0]
    best_indices = np.empty(0, dtype=np.int64)
    best_scores = np.empty(0, dtype=np.float32)
    for start in range(0, matrix.shape[0], block_size):
        block = np.asarray(matrix[start : start + block_size], dtype=np.float32)
        scores = block @ vector
        indices = np.arange(start, start + len(block), dtype=np.int64)
        combined_scores = np.concatenate((best_scores, scores))
        combined_indices = np.concatenate((best_indices, indices))
        keep = min(top_k, len(combined_scores))
        selected = np.lexsort((combined_indices, -combined_scores))[:keep]
        best_scores = combined_scores[selected]
        best_indices = combined_indices[selected]
    order = np.lexsort((best_indices, -best_scores))
    ranked = [(ids[int(best_indices[index])], float(best_scores[index])) for index in order]
    documents = documents_by_id(database, [doc_id for doc_id, _ in ranked])
    missing = [doc_id for doc_id, _score in ranked if doc_id not in documents]
    if missing:
        raise ValueError(f"Dense index references documents missing from SQLite: {missing[:3]}")
    return [documents[doc_id].model_copy(update={"score": score}) for doc_id, score in ranked]
