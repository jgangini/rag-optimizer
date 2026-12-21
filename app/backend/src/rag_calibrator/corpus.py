from __future__ import annotations

import hashlib
import heapq
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, cast

from rag_calibrator.corpus_io import (
    ARTIFACTS,
    SCHEMA_VERSION,
    ArtifactName,
    ArtifactStats,
    BundleFormat,
    bundle_revision,
    iter_rows,
    read_rows,
    revision_from_digests,
    schema_descriptor,
    validate_bundle,
    write_rows,
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def normalize_document(path: Path, sources_root: Path) -> dict[str, Any]:
    root = sources_root.resolve()
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError(f"Document path escaped sources directory: {path}") from error

    payload = _read_json(resolved)
    doc_id = str(payload.get("dataset_doc_uuid", "")).strip()
    title_field = str(payload.get("title_field_name", "title"))
    content_fields = payload.get("content_field_names", ["content"])
    if not doc_id:
        raise ValueError(f"Missing dataset_doc_uuid: {path}")
    if not isinstance(content_fields, list):
        raise ValueError(f"content_field_names must be a list: {path}")

    if title_field not in payload:
        raise ValueError(f"title_field_name '{title_field}' not found: {path}")
    if not content_fields:
        raise ValueError(f"content_field_names is empty: {path}")
    missing = [str(field) for field in content_fields if str(field) not in payload]
    if missing:
        raise ValueError(f"Missing content fields {missing}: {path}")
    title = str(payload[title_field])
    if len(content_fields) == 1:
        text = str(payload[str(content_fields[0])])
    else:
        sections = []
        for field in content_fields:
            field_name = str(field)
            value = payload[field_name]
            if isinstance(value, list):
                value = "\n".join(str(item) for item in value)
            sections.append(f"{field_name}:\n{value}")
        text = "\n\n".join(sections)
    source_type = relative.split("/", 1)[0]
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "doc_id": doc_id,
        "title": title,
        "text": text,
        "source_type": source_type,
        "path": relative,
        "content_hash": digest,
    }


def iter_enterprise_documents(
    repo: Path,
    limit: int | None = None,
    *,
    start: int = 0,
    required_ids: set[str] | None = None,
) -> Iterator[dict[str, Any]]:
    sources = repo / "generated_data" / "sources"
    if not sources.is_dir():
        raise ValueError(f"EnterpriseRAG-Bench sources not found: {sources}")
    index_path = repo / "generated_data" / "uuid_index.json"
    index = _read_json(index_path)
    doc_ids = sorted(index)
    if required_ids:
        missing = required_ids - index.keys()
        if missing:
            raise ValueError(
                f"Corpus is missing {len(missing)} qrel document(s): "
                + ", ".join(sorted(missing)[:5])
            )
        if limit is not None and limit < len(required_ids):
            raise ValueError(
                f"limit_documents={limit} is smaller than the {len(required_ids)} "
                "documents required by the selected questions"
            )
        distractor_limit = None if limit is None else limit - len(required_ids)
        distractors = [doc_id for doc_id in doc_ids if doc_id not in required_ids]
        doc_ids = sorted(required_ids) + distractors[:distractor_limit]
    elif limit is not None:
        doc_ids = doc_ids[:limit]
    for doc_id in doc_ids[start:]:
        path = (sources / str(index[doc_id])).resolve()
        if sources.resolve() not in path.parents:
            raise ValueError(f"uuid_index path escaped sources directory: {index[doc_id]}")
        document = normalize_document(path, sources)
        if document["doc_id"] != doc_id:
            raise ValueError(f"uuid_index mismatch for {doc_id}: {path}")
        yield document


def iter_questions(repo: Path, limit: int | None = None) -> Iterator[dict[str, Any]]:
    path = repo / "questions.jsonl"
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if limit is not None and number > limit:
                break
            payload = json.loads(line)
            yield {
                "query_id": payload["question_id"],
                "text": payload["question"],
                "question_type": payload.get("question_type", ""),
                "source_types": payload.get("source_types", []),
                "gold_answer": payload.get("gold_answer", ""),
                "answer_facts": payload.get("answer_facts", []),
                "expected_doc_ids": payload.get("expected_doc_ids", []),
            }


def _revision(repo: Path) -> str:
    result = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={repo.as_posix()}",
            "-C",
            str(repo),
            "rev-parse",
            "HEAD",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _stratified_queries(
    rows: list[dict[str, Any]],
    count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if count > len(rows):
        raise ValueError(f"Requested {count} questions, but the corpus only has {len(rows)}")

    strata: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    for row in rows:
        query_id = str(row.get("query_id", "")).strip()
        if not query_id:
            raise ValueError("A query is missing query_id")
        if query_id in seen:
            raise ValueError(f"Duplicate query id: {query_id}")
        seen.add(query_id)
        strata.setdefault(str(row.get("question_type", "")), []).append(row)

    types = sorted(strata)
    allocations = {question_type: 0 for question_type in types}
    if count >= len(types):
        allocations = {question_type: 1 for question_type in types}
    remaining = count - sum(allocations.values())
    capacities = {
        question_type: len(strata[question_type]) - allocations[question_type]
        for question_type in types
    }
    total_capacity = sum(capacities.values())
    remainders: list[tuple[int, str]] = []
    if total_capacity:
        for question_type in types:
            numerator = remaining * capacities[question_type]
            additional, remainder = divmod(numerator, total_capacity)
            allocations[question_type] += additional
            remainders.append((remainder, question_type))
        missing = count - sum(allocations.values())
        for _, question_type in sorted(remainders, key=lambda item: (-item[0], item[1])):
            if not missing:
                break
            if allocations[question_type] < len(strata[question_type]):
                allocations[question_type] += 1
                missing -= 1

    selected = []
    for question_type in types:
        ranked = sorted(
            strata[question_type],
            key=lambda row: (
                hashlib.sha256(f"{seed}\0{question_type}\0{row['query_id']}".encode()).digest(),
                str(row["query_id"]),
            ),
        )
        selected.extend(ranked[: allocations[question_type]])
    selected.sort(key=lambda row: str(row["query_id"]))
    return selected, allocations


def _publish_sample(staging: Path, target: Path, force: bool) -> None:
    if not target.exists():
        os.replace(staging, target)
        return
    if not force:
        raise FileExistsError(f"Corpus sample already exists: {target}")
    backup = target.with_name(f".{target.name}.backup-{os.getpid()}")
    if backup.exists():
        raise FileExistsError(f"Stale sample backup exists: {backup}")
    os.replace(target, backup)
    try:
        os.replace(staging, target)
    except Exception:
        os.replace(backup, target)
        raise
    shutil.rmtree(backup)


def _enterprise_evaluation_rows(
    repo: Path,
    limit_questions: int | None,
    seen_documents: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    safe_queries = []
    gold_rows = []
    qrels = []
    missing_qrels = 0
    question_counts: Counter[str] = Counter()
    questions = sorted(iter_questions(repo, limit_questions), key=lambda item: item["query_id"])
    for question in questions:
        question_counts[question["question_type"]] += 1
        safe_queries.append(
            {key: question[key] for key in ("query_id", "text", "question_type", "source_types")}
        )
        gold_rows.append(
            {key: question[key] for key in ("query_id", "gold_answer", "answer_facts")}
        )
        for doc_id in dict.fromkeys(question["expected_doc_ids"]):
            if doc_id not in seen_documents:
                missing_qrels += 1
                continue
            qrels.append({"query_id": question["query_id"], "doc_id": doc_id, "relevance": 1})
    qrels.sort(key=lambda item: (item["query_id"], item["doc_id"]))
    if missing_qrels:
        raise ValueError(f"Corpus is missing {missing_qrels} qrel document(s)")
    return safe_queries, gold_rows, qrels, question_counts


def _bundle_format(value: str) -> BundleFormat:
    if value not in {"parquet", "jsonl"}:
        raise ValueError(f"Unsupported corpus format: {value}")
    return cast(BundleFormat, value)


def _artifact_names(format: BundleFormat) -> dict[ArtifactName, str]:
    return {artifact: f"{artifact}.{format}" for artifact in ARTIFACTS}


def _v2_manifest(
    *,
    format: BundleFormat,
    source: str,
    source_path: Path,
    source_revision: str,
    source_hashes: Mapping[str, str],
    stats: Mapping[ArtifactName, ArtifactStats],
    counts: Mapping[str, Any],
    evaluation_complete: bool,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    artifacts = _artifact_names(format)
    logical = {artifact: stats[artifact].logical_sha256 for artifact in ARTIFACTS}
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "format": format,
        "artifacts": artifacts,
        "schema": schema_descriptor(),
        "source": source,
        "source_path": str(source_path),
        "source_revision": source_revision,
        "source_sha256": dict(source_hashes),
        "evaluation_complete": evaluation_complete,
        "counts": dict(counts),
        "sha256": {
            artifacts[artifact]: stats[artifact].sha256 for artifact in ARTIFACTS
        },
        "logical_sha256": logical,
        "revision": revision_from_digests(logical),
    }
    if extra:
        manifest.update(extra)
    return manifest


def _current_v2(
    target: Path,
    *,
    format: BundleFormat,
    source_revision: str,
    parameters: Mapping[str, Any],
    force: bool,
) -> dict[str, Any] | None:
    if not target.exists() or force:
        return None
    info = validate_bundle(target)
    manifest = dict(info.manifest)
    if (
        info.format == format
        and manifest.get("source_revision") == source_revision
        and manifest.get("parameters") == parameters
    ):
        return manifest
    raise FileExistsError(f"Corpus output exists with different inputs: {target}")


def _stream_enterprise_documents(
    repo: Path,
    limit: int | None,
    seen: set[str],
    source_counts: Counter[str],
    required_ids: set[str] | None = None,
) -> Iterator[dict[str, Any]]:
    for document in iter_enterprise_documents(repo, limit, required_ids=required_ids):
        doc_id = str(document["doc_id"])
        if doc_id in seen:
            raise ValueError(f"Duplicate document id: {doc_id}")
        seen.add(doc_id)
        source_counts[str(document["source_type"])] += 1
        yield document


def _build_enterprise_v2(
    source: Path,
    output: Path,
    *,
    format: BundleFormat,
    force: bool,
    limit_documents: int | None,
    limit_questions: int | None,
) -> dict[str, Any]:
    if limit_documents is not None and limit_documents < 1:
        raise ValueError("limit_documents must be positive")
    if limit_questions is not None and limit_questions < 1:
        raise ValueError("limit_questions must be positive")
    repo = source.expanduser().resolve()
    target = output.expanduser().resolve()
    revision = _revision(repo)
    source_hashes = {
        "uuid_index.json": _file_sha256(repo / "generated_data" / "uuid_index.json"),
        "questions.jsonl": _file_sha256(repo / "questions.jsonl"),
    }
    limits = {"documents": limit_documents, "questions": limit_questions}
    current = _current_v2(
        target,
        format=format,
        source_revision=revision,
        parameters={"limits": limits},
        force=force,
    )
    if current is not None:
        return current

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.build-", dir=target.parent))
    names = _artifact_names(format)
    seen_documents: set[str] = set()
    source_counts: Counter[str] = Counter()
    try:
        required_ids = {
            str(doc_id)
            for question in iter_questions(repo, limit_questions)
            for doc_id in question["expected_doc_ids"]
        }
        stats: dict[ArtifactName, ArtifactStats] = {}
        stats["corpus"] = write_rows(
            staging / names["corpus"],
            "corpus",
            _stream_enterprise_documents(
                repo,
                limit_documents,
                seen_documents,
                source_counts,
                required_ids,
            ),
            format=format,
        )
        queries, gold, qrels, question_counts = _enterprise_evaluation_rows(
            repo, limit_questions, seen_documents
        )
        stats["queries"] = write_rows(
            staging / names["queries"], "queries", queries, format=format
        )
        stats["qrels"] = write_rows(
            staging / names["qrels"], "qrels", qrels, format=format
        )
        stats["gold"] = write_rows(staging / names["gold"], "gold", gold, format=format)
        manifest = _v2_manifest(
            format=format,
            source="EnterpriseRAG-Bench",
            source_path=repo,
            source_revision=revision,
            source_hashes=source_hashes,
            stats=stats,
            counts={
                "documents": stats["corpus"].count,
                "queries": stats["queries"].count,
                "qrels": stats["qrels"].count,
                "gold": stats["gold"].count,
                "qrels_without_local_document": 0,
                "documents_by_source": dict(sorted(source_counts.items())),
                "queries_by_type": dict(sorted(question_counts.items())),
            },
            evaluation_complete=limit_documents is None and limit_questions is None,
            extra={"limits": limits, "parameters": {"limits": limits}},
        )
        _write_json_atomic(staging / "manifest.json", manifest)
        validate_bundle(staging)
        _publish_sample(staging, target, force)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def build_enterprise_corpus(
    source: Path,
    output: Path,
    *,
    format: BundleFormat = "parquet",
    force: bool = False,
    limit_documents: int | None = None,
    limit_questions: int | None = None,
) -> dict[str, Any]:
    """Build a v2 bundle; Parquet is direct and JSONL remains audit-compatible."""

    selected_format = _bundle_format(format)
    return _build_enterprise_v2(
        source,
        output,
        format=selected_format,
        force=force,
        limit_documents=limit_documents,
        limit_questions=limit_questions,
    )


def _select_evaluation_rows(
    source: Path,
    selected_queries: list[dict[str, Any]],
    documents: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    selected_ids = {str(row["query_id"]) for row in selected_queries}
    gold_by_query: dict[str, dict[str, Any]] = {}
    for row in iter_rows(source, "gold"):
        query_id = str(row["query_id"])
        if query_id in gold_by_query:
            raise ValueError(f"Duplicate gold query id: {query_id}")
        gold_by_query[query_id] = row
    missing_gold = selected_ids - gold_by_query.keys()
    if missing_gold:
        raise ValueError(f"Selected queries are missing {len(missing_gold)} gold row(s)")
    selected_gold = [gold_by_query[str(row["query_id"])] for row in selected_queries]
    qrels_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for row in iter_rows(source, "qrels"):
        query_id = str(row["query_id"])
        if query_id not in selected_ids:
            continue
        pair = (query_id, str(row["doc_id"]))
        previous = qrels_by_pair.get(pair)
        # ponytail: duplicate judgments collapse to the strongest relevance; preserve
        # separate assessor votes only if the public bundle contract gains assessor IDs.
        if previous is None or int(row.get("relevance", 1)) > int(previous.get("relevance", 1)):
            qrels_by_pair[pair] = row
    selected_qrels = list(qrels_by_pair.values())
    selected_qrels.sort(
        key=lambda row: (
            str(row["query_id"]),
            str(row["doc_id"]),
            json.dumps(row, ensure_ascii=False, sort_keys=True),
        )
    )
    required_ids = {str(row["doc_id"]) for row in selected_qrels}
    if documents < len(required_ids):
        raise ValueError(
            f"documents={documents} is smaller than the {len(required_ids)} unique qrel "
            "documents required by the selected questions"
        )
    return selected_gold, selected_qrels, required_ids


def _sample_bundle_documents(
    source: Path,
    required_ids: set[str],
    count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    distractor_count = count - len(required_ids)
    required: dict[str, tuple[int, dict[str, Any]]] = {}
    distractors: list[tuple[int, int, dict[str, Any]]] = []
    source_count = 0
    for position, row in enumerate(iter_rows(source, "corpus")):
        source_count += 1
        doc_id = str(row["doc_id"])
        if doc_id in required_ids:
            if doc_id in required:
                raise ValueError(f"Duplicate qrel document in source corpus: {doc_id}")
            required[doc_id] = (position, row)
            continue
        if not distractor_count:
            continue
        rank = int.from_bytes(hashlib.sha256(f"{seed}\0{doc_id}".encode()).digest(), "big")
        item = (-rank, -position, row)
        if len(distractors) < distractor_count:
            heapq.heappush(distractors, item)
        elif (rank, position) < (-distractors[0][0], -distractors[0][1]):
            heapq.heapreplace(distractors, item)
    missing = sorted(required_ids - required.keys())
    if missing:
        raise ValueError(
            f"Source corpus is missing {len(missing)} qrel document(s): {', '.join(missing[:5])}"
        )
    if source_count < count:
        raise ValueError(f"Requested {count} documents, but the corpus only has {source_count}")
    positioned = list(required.values())
    positioned.extend((-item[1], item[2]) for item in distractors)
    positioned.sort(key=lambda item: item[0])
    return [row for _, row in positioned], source_count


def _source_hashes(source: Path) -> dict[str, str]:
    info = validate_bundle(source)
    return {
        "manifest.json": _file_sha256(source / "manifest.json"),
        **{path.name: _file_sha256(path) for path in info.artifacts.values()},
    }


def _write_derivative_bundle(
    *,
    source: Path,
    target: Path,
    format: BundleFormat,
    source_revision: str,
    source_hashes: Mapping[str, str],
    source_label: str,
    rows: Mapping[ArtifactName, Iterable[Mapping[str, Any]]],
    counts_extra: Mapping[str, Any],
    parameters: Mapping[str, Any],
    evaluation_complete: bool,
    force: bool,
    manifest_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.write-", dir=target.parent))
    names = _artifact_names(format)
    try:
        stats = {
            artifact: write_rows(
                staging / names[artifact], artifact, rows[artifact], format=format
            )
            for artifact in ARTIFACTS
        }
        counts = {
            "documents": stats["corpus"].count,
            "queries": stats["queries"].count,
            "qrels": stats["qrels"].count,
            "gold": stats["gold"].count,
            **counts_extra,
        }
        extra = {"parameters": dict(parameters), **dict(manifest_extra or {})}
        manifest = _v2_manifest(
            format=format,
            source=source_label,
            source_path=source,
            source_revision=source_revision,
            source_hashes=source_hashes,
            stats=stats,
            counts=counts,
            evaluation_complete=evaluation_complete,
            extra=extra,
        )
        _write_json_atomic(staging / "manifest.json", manifest)
        validate_bundle(staging)
        _publish_sample(staging, target, force)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def sample_corpus(
    source: Path,
    output: Path,
    *,
    questions: int,
    documents: int,
    seed: int = 0,
    format: BundleFormat = "parquet",
    force: bool = False,
) -> dict[str, Any]:
    """Create a bounded v2 sample directly from either bundle format."""

    selected_format = _bundle_format(format)
    if questions < 1:
        raise ValueError("questions must be positive")
    if documents < 1:
        raise ValueError("documents must be positive")
    corpus_dir = source.expanduser().resolve()
    target = output.expanduser().resolve()
    if corpus_dir == target:
        raise ValueError("Sample output must differ from the source corpus")
    validate_bundle(corpus_dir)
    revision = bundle_revision(corpus_dir)
    parameters = {"questions": questions, "documents": documents, "seed": seed}
    current = _current_v2(
        target,
        format=selected_format,
        source_revision=revision,
        parameters=parameters,
        force=force,
    )
    if current is not None:
        return current
    selected_queries, allocations = _stratified_queries(
        read_rows(corpus_dir, "queries"), questions, seed
    )
    selected_gold, selected_qrels, required_ids = _select_evaluation_rows(
        corpus_dir, selected_queries, documents
    )
    selected_documents, source_document_count = _sample_bundle_documents(
        corpus_dir, required_ids, documents, seed
    )
    return _write_derivative_bundle(
        source=corpus_dir,
        target=target,
        format=selected_format,
        source_revision=revision,
        source_hashes=_source_hashes(corpus_dir),
        source_label="canonical-corpus-sample",
        rows={
            "corpus": selected_documents,
            "queries": selected_queries,
            "qrels": selected_qrels,
            "gold": selected_gold,
        },
        counts_extra={
            "required_qrel_documents": len(required_ids),
            "distractor_documents": documents - len(required_ids),
            "source_documents": source_document_count,
        },
        parameters=parameters,
        evaluation_complete=False,
        force=force,
        manifest_extra={
            "stratification": {
                "method": "proportional-minimum-one-stable-hash",
                "questions_by_type": dict(sorted(allocations.items())),
            }
        },
    )


def migrate_corpus(
    source: Path,
    output: Path,
    *,
    format: BundleFormat = "parquet",
    force: bool = False,
) -> dict[str, Any]:
    """Migrate a complete bundle without creating an intermediate JSONL corpus."""

    selected_format = _bundle_format(format)
    corpus_dir = source.expanduser().resolve()
    target = output.expanduser().resolve()
    if corpus_dir == target:
        raise ValueError("Migration output must differ from the source corpus")
    info = validate_bundle(corpus_dir)
    revision = bundle_revision(corpus_dir)
    parameters = {"operation": "migrate", "format": selected_format}
    current = _current_v2(
        target,
        format=selected_format,
        source_revision=revision,
        parameters=parameters,
        force=force,
    )
    if current is not None:
        return current
    return _write_derivative_bundle(
        source=corpus_dir,
        target=target,
        format=selected_format,
        source_revision=revision,
        source_hashes=_source_hashes(corpus_dir),
        source_label="corpus-bundle-migration",
        rows={artifact: iter_rows(corpus_dir, artifact) for artifact in ARTIFACTS},
        counts_extra={},
        parameters=parameters,
        evaluation_complete=bool(info.manifest.get("evaluation_complete", False)),
        force=force,
    )
