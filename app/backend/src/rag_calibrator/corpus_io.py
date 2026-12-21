from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias, cast

import pyarrow as pa
import pyarrow.parquet as pq

ArtifactName: TypeAlias = Literal["corpus", "queries", "qrels", "gold"]
BundleFormat: TypeAlias = Literal["parquet", "jsonl"]

ARTIFACTS: tuple[ArtifactName, ...] = ("corpus", "queries", "qrels", "gold")
SCHEMA_VERSION = 2
_COUNT_KEYS: dict[ArtifactName, str] = {
    "corpus": "documents",
    "queries": "queries",
    "qrels": "qrels",
    "gold": "gold",
}


@dataclass(frozen=True)
class BundleInfo:
    """Detected corpus bundle metadata and resolved artifact paths."""

    root: Path
    format: BundleFormat
    schema_version: int
    artifacts: Mapping[ArtifactName, Path]
    manifest: Mapping[str, Any]


@dataclass(frozen=True)
class ArtifactStats:
    count: int
    sha256: str
    logical_sha256: str


_SCHEMAS: dict[ArtifactName, pa.Schema] = {
    "corpus": pa.schema(
        [
            ("doc_id", pa.string()),
            ("title", pa.string()),
            ("text", pa.string()),
            ("source_type", pa.string()),
            ("path", pa.string()),
            ("content_hash", pa.string()),
        ]
    ),
    "queries": pa.schema(
        [
            ("query_id", pa.string()),
            ("text", pa.string()),
            ("question_type", pa.string()),
            ("source_types", pa.list_(pa.string())),
        ]
    ),
    "qrels": pa.schema(
        [
            ("query_id", pa.string()),
            ("doc_id", pa.string()),
            ("relevance", pa.int64()),
        ]
    ),
    "gold": pa.schema(
        [
            ("query_id", pa.string()),
            ("gold_answer", pa.string()),
            ("answer_facts", pa.list_(pa.string())),
        ]
    ),
}


def schema_descriptor() -> dict[str, dict[str, str]]:
    """Return the portable field/type contract recorded in v2 manifests."""

    return {
        artifact: {field.name: str(field.type) for field in schema}
        for artifact, schema in _SCHEMAS.items()
    }


def _read_manifest(root: Path) -> dict[str, Any]:
    path = root / "manifest.json"
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _safe_artifact_path(root: Path, name: str) -> Path:
    candidate = (root / name).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(f"Corpus artifact escaped bundle directory: {name}") from error
    return candidate


def detect_bundle(path: Path) -> BundleInfo:
    """Detect a v2 Parquet/JSONL bundle or a compatible legacy JSONL directory."""

    root = path.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Corpus bundle directory not found: {root}")
    manifest = _read_manifest(root)
    declared_format = manifest.get("format")
    if declared_format is not None and declared_format not in {"parquet", "jsonl"}:
        raise ValueError(f"Unsupported corpus format: {declared_format!r}")
    if declared_format is None:
        has_parquet = (root / "corpus.parquet").is_file()
        has_jsonl = (root / "corpus.jsonl").is_file()
        if has_parquet == has_jsonl:
            detail = "both formats exist" if has_parquet else "corpus artifact is missing"
            raise ValueError(f"Cannot detect corpus bundle format ({detail}): {root}")
        bundle_format: BundleFormat = "parquet" if has_parquet else "jsonl"
    else:
        bundle_format = cast(BundleFormat, declared_format)

    declared_artifacts = manifest.get("artifacts", {})
    if declared_artifacts and not isinstance(declared_artifacts, dict):
        raise ValueError("manifest.artifacts must be an object")
    artifacts: dict[ArtifactName, Path] = {}
    for artifact in ARTIFACTS:
        filename = declared_artifacts.get(artifact, f"{artifact}.{bundle_format}")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"Invalid artifact filename for {artifact}")
        resolved = _safe_artifact_path(root, filename)
        if resolved.is_file():
            artifacts[artifact] = resolved
    if "corpus" not in artifacts:
        raise ValueError(f"Corpus artifact not found: {root / f'corpus.{bundle_format}'}")

    raw_version = manifest.get("schema_version", manifest.get("format_version", 1))
    try:
        schema_version = int(raw_version)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid corpus schema version: {raw_version!r}") from error
    if schema_version >= SCHEMA_VERSION and not declared_artifacts:
        raise ValueError("A v2 manifest must declare its artifacts")
    return BundleInfo(root, bundle_format, schema_version, artifacts, manifest)


def _artifact_path(path: Path, artifact: ArtifactName) -> tuple[BundleInfo, Path]:
    info = detect_bundle(path)
    artifact_path = info.artifacts.get(artifact)
    if artifact_path is None:
        raise ValueError(f"Corpus bundle is missing {artifact}.{info.format}: {info.root}")
    return info, artifact_path


def _strings(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError("Expected a list of strings")
    return [str(item) for item in value]


def _required_id(row: Mapping[str, Any], field: str, artifact: ArtifactName) -> str:
    value = str(row.get(field, "")).strip()
    if not value:
        raise ValueError(f"A {artifact} row is missing {field}")
    return value


def normalize_row(artifact: ArtifactName, row: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one row to the public v2 schema."""

    if artifact == "corpus":
        return {
            "doc_id": _required_id(row, "doc_id", artifact),
            "title": str(row.get("title", "")),
            "text": str(row.get("text", "")),
            "source_type": str(row.get("source_type", "")),
            "path": str(row.get("path", "")),
            "content_hash": str(row.get("content_hash", "")),
        }
    if artifact == "queries":
        return {
            "query_id": _required_id(row, "query_id", artifact),
            "text": str(row.get("text", "")),
            "question_type": str(row.get("question_type", "")),
            "source_types": _strings(row.get("source_types")),
        }
    if artifact == "qrels":
        return {
            "query_id": _required_id(row, "query_id", artifact),
            "doc_id": _required_id(row, "doc_id", artifact),
            "relevance": int(row.get("relevance", 1)),
        }
    return {
        "query_id": _required_id(row, "query_id", artifact),
        "gold_answer": str(row.get("gold_answer", "")),
        "answer_facts": _strings(row.get("answer_facts")),
    }


def _logical_line(row: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def logical_digest(
    rows: Iterable[Mapping[str, Any]],
    *,
    artifact: ArtifactName | None = None,
) -> str:
    """Hash canonical rows; pass artifact to normalize them to the v2 schema first."""

    hasher = hashlib.sha256()
    for row in rows:
        hasher.update(_logical_line(normalize_row(artifact, row) if artifact else row))
    return hasher.hexdigest()


def _iter_artifact_rows(
    info: BundleInfo,
    artifact: ArtifactName,
    artifact_path: Path,
    parquet: pq.ParquetFile | None = None,
) -> Iterator[dict[str, Any]]:
    if info.format == "jsonl":
        with artifact_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSONL row {line_number}: {artifact_path}"
                    ) from error
                if not isinstance(value, dict):
                    raise ValueError(
                        f"Expected a JSON object at row {line_number}: {artifact_path}"
                    )
                yield normalize_row(artifact, value)
        return

    parquet_file = parquet or pq.ParquetFile(artifact_path)
    for batch in parquet_file.iter_batches(batch_size=2_048):
        for value in batch.to_pylist():
            yield normalize_row(artifact, value)


def iter_rows(path: Path, artifact: ArtifactName) -> Iterator[dict[str, Any]]:
    """Stream normalized rows from either a Parquet v2 or compatible JSONL bundle."""

    info, artifact_path = _artifact_path(path, artifact)
    yield from _iter_artifact_rows(info, artifact, artifact_path)


def read_rows(path: Path, artifact: ArtifactName) -> list[dict[str, Any]]:
    """Read all normalized rows for bounded evaluation artifacts."""

    return list(iter_rows(path, artifact))


def iter_parquet_rows(path: Path, artifact: ArtifactName) -> Iterator[dict[str, Any]]:
    """Stream a standalone Parquet artifact after enforcing the public v2 schema."""

    parquet = _validated_parquet_file(artifact, path.expanduser().resolve())
    for batch in parquet.iter_batches(batch_size=2_048):
        for value in batch.to_pylist():
            yield normalize_row(artifact, value)


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_rows(
    path: Path,
    artifact: ArtifactName,
    rows: Iterable[Mapping[str, Any]],
    *,
    format: BundleFormat,
    batch_size: int = 2_048,
) -> ArtifactStats:
    """Write one artifact in bounded batches and return physical/logical hashes."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    path.parent.mkdir(parents=True, exist_ok=True)
    logical = hashlib.sha256()
    count = 0
    if format == "jsonl":
        with path.open("wb") as handle:
            for raw_row in rows:
                row = normalize_row(artifact, raw_row)
                encoded = _logical_line(row)
                handle.write(encoded)
                logical.update(encoded)
                count += 1
    else:
        writer = pq.ParquetWriter(
            path,
            _SCHEMAS[artifact],
            compression="zstd",
            compression_level=3,
            use_dictionary=True,
            write_statistics=True,
        )
        batch: list[dict[str, Any]] = []
        try:
            for raw_row in rows:
                row = normalize_row(artifact, raw_row)
                logical.update(_logical_line(row))
                batch.append(row)
                count += 1
                if len(batch) >= batch_size:
                    writer.write_table(pa.Table.from_pylist(batch, schema=_SCHEMAS[artifact]))
                    batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=_SCHEMAS[artifact]))
        finally:
            writer.close()
    return ArtifactStats(count, _file_sha256(path), logical.hexdigest())


def revision_from_digests(digests: Mapping[str, str]) -> str:
    canonical = {artifact: str(digests[artifact]) for artifact in ARTIFACTS}
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def bundle_revision(path: Path) -> str:
    """Return the format-independent v2 revision, with a legacy physical-hash fallback."""

    info = detect_bundle(path)
    logical = info.manifest.get("logical_sha256")
    if isinstance(logical, dict) and all(artifact in logical for artifact in ARTIFACTS):
        revision = revision_from_digests(logical)
        declared = info.manifest.get("revision")
        if declared is not None and declared != revision:
            raise ValueError(f"Corpus logical revision mismatch: {info.root}")
        return revision
    declared = info.manifest.get("revision")
    if isinstance(declared, str) and declared:
        return declared
    physical = info.manifest.get("sha256", {})
    corpus_path = info.artifacts["corpus"]
    digest = physical.get(corpus_path.name) if isinstance(physical, dict) else None
    return str(digest or _file_sha256(corpus_path))


def _validated_parquet_file(artifact: ArtifactName, path: Path) -> pq.ParquetFile:
    try:
        parquet = pq.ParquetFile(path)
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid Parquet artifact for {artifact}: {path}") from error
    actual = parquet.schema_arrow
    expected = _SCHEMAS[artifact]
    if not actual.equals(expected, check_metadata=False):
        raise ValueError(
            f"Parquet schema mismatch for {artifact}: expected {expected}, found {actual}"
        )
    return parquet


def _validate_v2_content(info: BundleInfo, expected: tuple[ArtifactName, ...]) -> None:
    manifest = info.manifest
    if manifest.get("schema") != schema_descriptor():
        raise ValueError("Corpus manifest schema does not match the v2 contract")

    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        raise ValueError("A v2 manifest must declare artifact counts")
    declared_digests = manifest.get("logical_sha256")
    if not isinstance(declared_digests, dict):
        raise ValueError("A v2 manifest must declare logical hashes")
    declared_revision = manifest.get("revision")
    if not isinstance(declared_revision, str) or not declared_revision:
        raise ValueError("A v2 manifest must declare a logical revision")

    expected_set = set(expected)
    # ponytail: ID sets keep validation streaming for rows but assume IDs fit in memory;
    # replace them with temporary SQLite UNIQUE/foreign-key tables for multi-million-ID bundles.
    corpus_ids: set[str] = set()
    query_ids: set[str] = set()
    qrel_pairs: set[tuple[str, str]] = set()
    gold_ids: set[str] = set()
    actual_digests: dict[str, str] = {}

    for artifact in expected:
        artifact_path = info.artifacts[artifact]
        parquet = (
            _validated_parquet_file(artifact, artifact_path)
            if info.format == "parquet"
            else None
        )
        logical = hashlib.sha256()
        count = 0
        for row in _iter_artifact_rows(info, artifact, artifact_path, parquet):
            logical.update(_logical_line(row))
            count += 1
            if artifact == "corpus":
                doc_id = str(row["doc_id"])
                if doc_id in corpus_ids:
                    raise ValueError(f"Duplicate corpus doc_id: {doc_id}")
                corpus_ids.add(doc_id)
            elif artifact == "queries":
                query_id = str(row["query_id"])
                if query_id in query_ids:
                    raise ValueError(f"Duplicate queries query_id: {query_id}")
                query_ids.add(query_id)
            elif artifact == "qrels":
                query_id = str(row["query_id"])
                doc_id = str(row["doc_id"])
                pair = (query_id, doc_id)
                if pair in qrel_pairs:
                    raise ValueError(f"Duplicate qrels pair: {query_id}/{doc_id}")
                if "queries" in expected_set and query_id not in query_ids:
                    raise ValueError(f"qrels references unknown query_id: {query_id}")
                if "corpus" in expected_set and doc_id not in corpus_ids:
                    raise ValueError(f"qrels references unknown doc_id: {doc_id}")
                qrel_pairs.add(pair)
            else:
                query_id = str(row["query_id"])
                if query_id in gold_ids:
                    raise ValueError(f"Duplicate gold query_id: {query_id}")
                if "queries" in expected_set and query_id not in query_ids:
                    raise ValueError(f"gold references unknown query_id: {query_id}")
                gold_ids.add(query_id)

        count_key = _COUNT_KEYS[artifact]
        declared_count = counts.get(count_key)
        if (
            not isinstance(declared_count, int)
            or isinstance(declared_count, bool)
            or declared_count != count
        ):
            raise ValueError(
                f"Corpus count mismatch for {artifact}: expected {declared_count!r}, found {count}"
            )
        digest = logical.hexdigest()
        if declared_digests.get(artifact) != digest:
            raise ValueError(f"Corpus logical hash mismatch for {artifact}")
        actual_digests[artifact] = digest

    if {"queries", "gold"}.issubset(expected_set):
        missing_gold = sorted(query_ids - gold_ids)
        if missing_gold:
            raise ValueError(
                "Queries missing gold rows: " + ", ".join(missing_gold[:5])
            )
    if expected_set == set(ARTIFACTS):
        revision = revision_from_digests(actual_digests)
        if declared_revision != revision:
            raise ValueError(f"Corpus logical revision mismatch: {info.root}")


def validate_bundle(path: Path, *, complete: bool = True) -> BundleInfo:
    """Validate bundle files and the full typed/logical v2 contract."""

    info = detect_bundle(path)
    expected: tuple[ArtifactName, ...] = ARTIFACTS if complete else tuple(info.artifacts)
    missing = [artifact for artifact in expected if artifact not in info.artifacts]
    if missing:
        raise ValueError(f"Corpus bundle is missing artifacts: {', '.join(missing)}")
    if info.schema_version > SCHEMA_VERSION:
        raise ValueError(f"Unsupported corpus schema version: {info.schema_version}")
    hashes = info.manifest.get("sha256", {})
    if info.schema_version >= SCHEMA_VERSION and not isinstance(hashes, dict):
        raise ValueError("A v2 manifest must declare physical hashes")
    if isinstance(hashes, dict):
        mismatches = [
            artifact_path.name
            for artifact_path in info.artifacts.values()
            if hashes.get(artifact_path.name) != _file_sha256(artifact_path)
        ]
        if mismatches:
            raise ValueError(f"Corpus artifact hash mismatch: {', '.join(mismatches)}")
    if info.schema_version == SCHEMA_VERSION:
        _validate_v2_content(info, expected)
    return info
