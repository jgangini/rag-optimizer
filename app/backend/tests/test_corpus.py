from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import rag_calibrator.corpus as corpus_module
from rag_calibrator.corpus import (
    build_enterprise_corpus,
    iter_enterprise_documents,
    migrate_corpus,
    normalize_document,
    sample_corpus,
)
from rag_calibrator.corpus_io import (
    ARTIFACTS,
    bundle_revision,
    iter_rows,
    logical_digest,
    revision_from_digests,
    validate_bundle,
    write_rows,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "enterprise"
    sources = repo / "generated_data" / "sources"
    _write_json(
        sources / "slack" / "thread.json",
        {
            "channel": "engineering",
            "messages": [{"sender": "Aisha", "text": "The limit is 10 MiB."}],
            "title_field_name": "channel",
            "content_field_names": ["messages"],
            "dataset_doc_uuid": "dsid_1",
        },
    )
    _write_json(
        repo / "generated_data" / "uuid_index.json",
        {
            "dsid_1": "slack/thread.json",
            "dsid_2": "github/pull-request.json",
        },
    )
    _write_json(
        sources / "github" / "pull-request.json",
        {
            "title": "Add upload limits",
            "description": "Total request limit is 50 MiB.",
            "review_comments": ["Looks good"],
            "title_field_name": "title",
            "content_field_names": ["description", "review_comments"],
            "dataset_doc_uuid": "dsid_2",
        },
    )
    _write_json(
        sources / "jira" / "duplicate.json",
        {
            "summary": "Non-canonical duplicate",
            "description": "This physical file must be ignored.",
            "title_field_name": "summary",
            "content_field_names": ["description"],
            "dataset_doc_uuid": "dsid_1",
        },
    )
    questions = [
        {
            "question_id": "qst_1",
            "question_type": "basic",
            "source_types": ["slack"],
            "question": "What is the per-file limit?",
            "expected_doc_ids": ["dsid_1"],
            "gold_answer": "10 MiB",
            "answer_facts": ["The limit is 10 MiB"],
        },
        {
            "question_id": "qst_2",
            "question_type": "basic",
            "source_types": ["github"],
            "question": "What is the request limit?",
            "expected_doc_ids": ["dsid_2"],
            "gold_answer": "50 MiB",
            "answer_facts": ["The total is 50 MiB"],
        },
    ]
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "questions.jsonl").write_text(
        "".join(json.dumps(question) + "\n" for question in questions), encoding="utf-8"
    )
    return repo


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_canonical_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "canonical"
    corpus.mkdir()
    documents = [
        {
            "doc_id": f"doc_{number}",
            "title": f"Document {number}",
            "text": f"Canonical content {number}",
            "source_type": "fixture",
            "path": f"fixture/{number}.json",
            "content_hash": f"hash_{number}",
        }
        for number in range(1, 13)
    ]
    queries = [
        {
            "query_id": f"query_{number}",
            "text": f"Question {number}",
            "question_type": "basic" if number <= 4 else "multi-hop",
            "source_types": ["fixture"],
        }
        for number in range(1, 7)
    ]
    gold = [
        {
            "query_id": f"query_{number}",
            "gold_answer": f"Answer {number}",
            "answer_facts": [f"Fact {number}"],
        }
        for number in range(1, 7)
    ]
    qrels = [
        {"query_id": f"query_{number}", "doc_id": f"doc_{number}", "relevance": 1}
        for number in range(1, 7)
    ]
    qrels.append({"query_id": "query_1", "doc_id": "doc_7", "relevance": 1})
    for name, rows in (
        ("corpus.jsonl", documents),
        ("queries.jsonl", queries),
        ("qrels.jsonl", qrels),
        ("gold.jsonl", gold),
    ):
        (corpus / name).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    names = ("corpus.jsonl", "queries.jsonl", "qrels.jsonl", "gold.jsonl")
    _write_json(
        corpus / "manifest.json",
        {
            "format_version": 1,
            "source": "fixture",
            "source_revision": "fixture-revision",
            "sha256": {name: _sha256(corpus / name) for name in names},
        },
    )
    return corpus


def _rewrite_v2_artifact(
    bundle: Path,
    artifact: str,
    rows: list[dict[str, object]],
) -> None:
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    filename = manifest["artifacts"][artifact]
    stats = write_rows(bundle / filename, artifact, rows, format=manifest["format"])
    count_key = "documents" if artifact == "corpus" else artifact
    manifest["counts"][count_key] = stats.count
    manifest["sha256"][filename] = stats.sha256
    manifest["logical_sha256"][artifact] = stats.logical_sha256
    manifest["revision"] = revision_from_digests(manifest["logical_sha256"])
    _write_json(manifest_path, manifest)


def test_normalize_document_uses_declared_fields(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    sources = repo / "generated_data" / "sources"
    document = normalize_document(sources / "slack" / "thread.json", sources)

    assert document["doc_id"] == "dsid_1"
    assert document["title"] == "engineering"
    assert document["source_type"] == "slack"
    assert "'sender': 'Aisha'" in document["text"]
    assert "'text': 'The limit is 10 MiB.'" in document["text"]

    pull_request = normalize_document(sources / "github" / "pull-request.json", sources)
    assert pull_request["text"] == (
        "description:\nTotal request limit is 50 MiB.\n\nreview_comments:\nLooks good"
    )


def test_build_enterprise_corpus_is_deterministic(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    output = tmp_path / "corpus"

    first = build_enterprise_corpus(repo, output)
    second = build_enterprise_corpus(repo, output)
    forced = build_enterprise_corpus(repo, output, force=True)

    assert first == second == forced
    assert first["counts"]["documents"] == 2
    assert first["counts"]["queries"] == 2
    assert first["counts"]["qrels"] == 2
    assert first["counts"]["gold"] == 2
    assert first["counts"]["qrels_without_local_document"] == 0
    assert first["schema_version"] == 2
    assert first["format"] == "parquet"
    assert len(list(iter_rows(output, "corpus"))) == 2
    assert len(list(iter_rows(output, "queries"))) == 2
    assert len(list(iter_rows(output, "qrels"))) == 2
    assert len(list(iter_rows(output, "gold"))) == 2
    safe_query = next(iter_rows(output, "queries"))
    assert "gold_answer" not in safe_query
    assert "expected_doc_ids" not in safe_query


def test_jsonl_and_parquet_have_the_same_logical_revision(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    parquet = tmp_path / "parquet"
    jsonl = tmp_path / "jsonl"

    parquet_manifest = build_enterprise_corpus(repo, parquet)
    jsonl_manifest = build_enterprise_corpus(repo, jsonl, format="jsonl")

    assert parquet_manifest["revision"] == jsonl_manifest["revision"]
    assert bundle_revision(parquet) == bundle_revision(jsonl)
    for artifact in ARTIFACTS:
        assert list(iter_rows(parquet, artifact)) == list(iter_rows(jsonl, artifact))
        assert parquet_manifest["logical_sha256"][artifact] == logical_digest(
            iter_rows(jsonl, artifact), artifact=artifact
        )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("schema", "manifest schema"),
        ("count", "count mismatch for corpus"),
        ("logical", "logical hash mismatch for corpus"),
        ("revision", "logical revision mismatch"),
    ],
)
def test_v2_validation_rejects_manifest_contract_mismatches(
    tmp_path: Path,
    case: str,
    message: str,
) -> None:
    bundle = tmp_path / "bundle"
    build_enterprise_corpus(_fixture_repo(tmp_path), bundle)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if case == "schema":
        manifest["schema"]["corpus"]["text"] = "int64"
    elif case == "count":
        manifest["counts"]["documents"] += 1
    elif case == "logical":
        manifest["logical_sha256"]["corpus"] = "0" * 64
    else:
        manifest["revision"] = "0" * 64
    _write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match=message):
        validate_bundle(bundle)


def test_v2_validation_rejects_actual_parquet_schema_mismatch(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    build_enterprise_corpus(_fixture_repo(tmp_path), bundle)
    rows = list(iter_rows(bundle, "corpus"))
    corpus_path = bundle / "corpus.parquet"
    pq.write_table(
        pa.table(
            {
                "doc_id": list(range(len(rows))),
                "title": [row["title"] for row in rows],
                "text": [row["text"] for row in rows],
                "source_type": [row["source_type"] for row in rows],
                "path": [row["path"] for row in rows],
                "content_hash": [row["content_hash"] for row in rows],
            }
        ),
        corpus_path,
    )
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sha256"]["corpus.parquet"] = _sha256(corpus_path)
    _write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="Parquet schema mismatch for corpus"):
        validate_bundle(bundle)


@pytest.mark.parametrize(
    ("artifact", "message"),
    [
        ("corpus", "Duplicate corpus doc_id"),
        ("queries", "Duplicate queries query_id"),
        ("qrels", "Duplicate qrels pair"),
        ("gold", "Duplicate gold query_id"),
    ],
)
def test_v2_validation_rejects_duplicate_ids(
    tmp_path: Path,
    artifact: str,
    message: str,
) -> None:
    bundle = tmp_path / "bundle"
    build_enterprise_corpus(_fixture_repo(tmp_path), bundle)
    rows = list(iter_rows(bundle, artifact))
    rows.append(dict(rows[0]))
    _rewrite_v2_artifact(bundle, artifact, rows)

    with pytest.raises(ValueError, match=message):
        validate_bundle(bundle)


@pytest.mark.parametrize(
    ("artifact", "field", "message"),
    [
        ("qrels", "query_id", "qrels references unknown query_id"),
        ("qrels", "doc_id", "qrels references unknown doc_id"),
        ("gold", "query_id", "gold references unknown query_id"),
    ],
)
def test_v2_validation_rejects_broken_references(
    tmp_path: Path,
    artifact: str,
    field: str,
    message: str,
) -> None:
    bundle = tmp_path / "bundle"
    build_enterprise_corpus(_fixture_repo(tmp_path), bundle)
    rows = list(iter_rows(bundle, artifact))
    rows[0][field] = "missing"
    _rewrite_v2_artifact(bundle, artifact, rows)

    with pytest.raises(ValueError, match=message):
        validate_bundle(bundle)


def test_v2_validation_requires_one_gold_row_per_query(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    build_enterprise_corpus(_fixture_repo(tmp_path), bundle)
    rows = list(iter_rows(bundle, "gold"))
    _rewrite_v2_artifact(bundle, "gold", rows[:-1])

    with pytest.raises(ValueError, match="Queries missing gold rows"):
        validate_bundle(bundle)


def test_uuid_index_rejects_escaped_path(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    _write_json(
        repo / "generated_data" / "uuid_index.json",
        {"dsid_1": "../outside.json"},
    )
    _write_json(
        repo / "generated_data" / "outside.json",
        {
            "title": "Outside",
            "content": "Must not be read",
            "title_field_name": "title",
            "content_field_names": ["content"],
            "dataset_doc_uuid": "dsid_1",
        },
    )

    with pytest.raises(ValueError, match="escaped sources directory"):
        list(iter_enterprise_documents(repo))


def test_uuid_index_rejects_document_id_mismatch(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    path = repo / "generated_data" / "sources" / "slack" / "thread.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["dataset_doc_uuid"] = "dsid_wrong"
    _write_json(path, document)

    with pytest.raises(ValueError, match="uuid_index mismatch"):
        list(iter_enterprise_documents(repo))


def test_build_rejects_missing_qrel_document(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    question = {
        "question_id": "qst_3",
        "question_type": "basic",
        "source_types": ["slack"],
        "question": "Where is the missing document?",
        "expected_doc_ids": ["dsid_missing"],
        "gold_answer": "It is missing.",
        "answer_facts": ["The document is missing."],
    }
    with (repo / "questions.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(question) + "\n")

    with pytest.raises(ValueError, match="missing 1 qrel document"):
        build_enterprise_corpus(repo, tmp_path / "corpus")


def test_build_detects_tampered_output(tmp_path: Path) -> None:
    repo = _fixture_repo(tmp_path)
    output = tmp_path / "corpus"
    build_enterprise_corpus(repo, output)
    with (output / "corpus.parquet").open("ab") as handle:
        handle.write(b"tampered")

    with pytest.raises(ValueError, match="hash mismatch"):
        build_enterprise_corpus(repo, output)

    rebuilt = build_enterprise_corpus(repo, output, force=True)
    assert rebuilt["counts"]["documents"] == 2


def test_build_failure_does_not_publish_partial_parquet_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _fixture_repo(tmp_path)
    output = tmp_path / "corpus"
    original = corpus_module.iter_enterprise_documents

    def interrupt(
        repo_path: Path,
        limit: int | None = None,
        *,
        start: int = 0,
        required_ids: set[str] | None = None,
    ):
        for document in original(
            repo_path, limit, start=start, required_ids=required_ids
        ):
            yield document
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(corpus_module, "iter_enterprise_documents", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        build_enterprise_corpus(repo, output)
    assert not output.exists()


def test_sample_corpus_is_stratified_aligned_and_reproducible(tmp_path: Path) -> None:
    source = _fixture_canonical_corpus(tmp_path)
    first_output = tmp_path / "sample-one"
    second_output = tmp_path / "sample-two"

    first = sample_corpus(source, first_output, questions=4, documents=7, seed=23)
    reused = sample_corpus(source, first_output, questions=4, documents=7, seed=23)
    second = sample_corpus(source, second_output, questions=4, documents=7, seed=23)

    assert first == reused == second
    assert first["stratification"]["questions_by_type"] == {"basic": 3, "multi-hop": 1}
    assert first["counts"]["documents"] == 7
    assert first["counts"]["queries"] == first["counts"]["gold"] == 4
    assert first["format"] == "parquet"
    assert bundle_revision(first_output) == bundle_revision(second_output)

    documents = {row["doc_id"] for row in iter_rows(first_output, "corpus")}
    query_rows = list(iter_rows(first_output, "queries"))
    gold_rows = list(iter_rows(first_output, "gold"))
    qrel_rows = list(iter_rows(first_output, "qrels"))
    query_ids = [row["query_id"] for row in query_rows]
    assert query_ids == [row["query_id"] for row in gold_rows]
    assert {row["query_id"] for row in qrel_rows} <= set(query_ids)
    assert {row["doc_id"] for row in qrel_rows} <= documents


def test_sample_corpus_rejects_too_few_documents_without_publishing(tmp_path: Path) -> None:
    source = _fixture_canonical_corpus(tmp_path)
    output = tmp_path / "invalid-sample"

    with pytest.raises(ValueError, match="smaller than the .* unique qrel"):
        sample_corpus(source, output, questions=4, documents=1, seed=23)

    assert not output.exists()


def test_sample_corpus_rejects_tampered_source(tmp_path: Path) -> None:
    source = _fixture_canonical_corpus(tmp_path)
    with (source / "queries.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {"query_id": "query_7", "text": "Tampered", "question_type": "basic"}
            )
            + "\n"
        )

    with pytest.raises(ValueError, match="Corpus artifact hash mismatch: queries.jsonl"):
        sample_corpus(source, tmp_path / "sample", questions=4, documents=7, seed=23)


def test_migrate_legacy_jsonl_to_parquet_without_changing_rows(tmp_path: Path) -> None:
    source = _fixture_canonical_corpus(tmp_path)
    parquet = tmp_path / "migrated-parquet"
    jsonl_v2 = tmp_path / "migrated-jsonl"

    parquet_manifest = migrate_corpus(source, parquet)
    jsonl_manifest = migrate_corpus(source, jsonl_v2, format="jsonl")

    assert parquet_manifest["schema_version"] == 2
    assert parquet_manifest["format"] == "parquet"
    assert parquet_manifest["revision"] == jsonl_manifest["revision"]
    for artifact in ARTIFACTS:
        assert list(iter_rows(parquet, artifact)) == list(iter_rows(source, artifact))
