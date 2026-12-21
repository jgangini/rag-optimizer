from __future__ import annotations

import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path

import pytest

from rag_calibrator.corpus_io import (
    ARTIFACTS,
    read_rows,
    revision_from_digests,
    schema_descriptor,
    validate_bundle,
    write_rows,
)
from rag_calibrator.services import ProjectService
from rag_calibrator.storage import ProjectStore


def _zip(entries: dict[str, bytes | str]) -> bytes:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    return payload.getvalue()


def _evaluation_zip(
    tmp_path: Path,
    *,
    doc_id: str = "notes/product/limits.md",
    empty: bool = False,
) -> bytes:
    root = tmp_path / f"evaluation-{doc_id.replace('/', '-')}"
    root.mkdir()
    rows = {
        "queries": []
        if empty
        else [
            {
                "query_id": "q1",
                "text": "What is the limit?",
                "question_type": "fact",
                "source_types": ["markdown"],
            }
        ],
        "qrels": []
        if empty
        else [{"query_id": "q1", "doc_id": doc_id, "relevance": 2}],
        "gold": []
        if empty
        else [
            {
                "query_id": "q1",
                "gold_answer": "The limit is 10 MiB.",
                "answer_facts": ["Limit is 10 MiB"],
            }
        ],
    }
    for artifact, artifact_rows in rows.items():
        write_rows(
            root / f"{artifact}.parquet",
            artifact,
            artifact_rows,
            format="parquet",
        )
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for path in sorted(root.iterdir()):
            archive.write(path, path.name)
    return payload.getvalue()


def test_import_notes_creates_deterministic_exploratory_bundle(tmp_path: Path) -> None:
    payload = _zip(
        {
            "notes/product/limits.md": "# Product limits\r\n\r\nThe limit is 10 MiB.\r\n",
            "runbook.md": "No heading\rFallback title.\r",
        }
    )
    store = ProjectStore(tmp_path / "state")

    project = ProjectService(store).import_notes_zip("Markdown corpus", payload)

    root = Path(project.corpus_path)
    assert project.source_kind == "markdown"
    assert project.benchmark_status == "exploratory"
    info = validate_bundle(root, complete=True)
    assert info.manifest["source_kind"] == "markdown"
    assert info.manifest["benchmark_status"] == "exploratory"
    assert info.manifest["evaluation_complete"] is False
    assert info.manifest["counts"] == {
        "documents": 2,
        "queries": 0,
        "qrels": 0,
        "gold": 0,
    }
    assert (root / "notes" / "product" / "limits.md").read_bytes() == (
        b"# Product limits\n\nThe limit is 10 MiB.\n"
    )
    assert (root / "notes" / "runbook.md").read_bytes() == (
        b"No heading\nFallback title.\n"
    )
    documents = read_rows(root, "corpus")
    assert [row["doc_id"] for row in documents] == [
        "notes/product/limits.md",
        "notes/runbook.md",
    ]
    assert [row["title"] for row in documents] == ["Product limits", "runbook"]
    assert all(row["source_type"] == "markdown" for row in documents)
    assert documents[0]["content_hash"] == hashlib.sha256(
        documents[0]["text"].encode("utf-8")
    ).hexdigest()


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ({"../escape.md": "unsafe"}, "not allowed"),
        ({"note.md": b"\xff"}, "valid UTF-8"),
        ({"note.txt": "wrong"}, "Only Markdown"),
        ({"A.md": "first", "a.md": "second"}, "collides by case"),
    ],
)
def test_import_notes_rejects_invalid_archives(
    tmp_path: Path, entries: dict[str, bytes | str], message: str
) -> None:
    service = ProjectService(ProjectStore(tmp_path / "state"))

    with pytest.raises(ValueError, match=message):
        service.import_notes_zip("Unsafe", _zip(entries))


def test_import_notes_rejects_symlinks(tmp_path: Path) -> None:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        member = zipfile.ZipInfo("note.md")
        member.create_system = 3
        member.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(member, "target.md")

    with pytest.raises(ValueError, match="symlink"):
        ProjectService(ProjectStore(tmp_path / "state")).import_notes_zip(
            "Unsafe", payload.getvalue()
        )


def test_promote_evaluation_preserves_notes_and_refreshes_revision(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "state")
    service = ProjectService(store)
    project = service.import_notes_zip(
        "Markdown corpus",
        _zip({"product/limits.md": "# Limits\nThe limit is 10 MiB.\n"}),
    )
    root = Path(project.corpus_path)
    original_note = (root / "notes" / "product" / "limits.md").read_bytes()
    original_revision = project.corpus_revision

    promoted = service.promote_evaluation(project.id, _evaluation_zip(tmp_path))

    info = validate_bundle(root, complete=True)
    assert info.manifest["benchmark_status"] == "ready"
    assert info.manifest["evaluation_complete"] is True
    assert info.manifest["counts"] == {
        "documents": 1,
        "queries": 1,
        "qrels": 1,
        "gold": 1,
    }
    assert (root / "notes" / "product" / "limits.md").read_bytes() == original_note
    assert promoted.id == project.id
    assert promoted.source_kind == "markdown"
    assert promoted.benchmark_status == "ready"
    assert promoted.corpus_revision != original_revision
    assert promoted.index_revision is None
    assert read_rows(root, "qrels") == [
        {"query_id": "q1", "doc_id": "notes/product/limits.md", "relevance": 2}
    ]


def test_promote_evaluation_rejects_unknown_doc_without_changing_bundle(
    tmp_path: Path,
) -> None:
    store = ProjectStore(tmp_path / "state")
    service = ProjectService(store)
    project = service.import_notes_zip(
        "Markdown corpus", _zip({"note.md": "# Note\nEvidence.\n"})
    )
    root = Path(project.corpus_path)
    original_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="unknown doc_id"):
        service.promote_evaluation(
            project.id,
            _evaluation_zip(tmp_path, doc_id="notes/missing.md"),
        )

    assert json.loads((root / "manifest.json").read_text(encoding="utf-8")) == (
        original_manifest
    )
    assert (root / "notes" / "note.md").is_file()


def test_promote_evaluation_rejects_empty_benchmark(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "state")
    service = ProjectService(store)
    project = service.import_notes_zip(
        "Markdown corpus", _zip({"note.md": "# Note\nEvidence.\n"})
    )

    with pytest.raises(ValueError, match="must contain"):
        service.promote_evaluation(
            project.id,
            _evaluation_zip(tmp_path, empty=True),
        )


def test_parquet_import_does_not_materialize_markdown_notes(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    rows = {
        "corpus": [
            {
                "doc_id": "doc-1",
                "title": "Document",
                "text": "Evidence",
                "source_type": "fixture",
                "path": "fixture/doc-1",
                "content_hash": "hash",
            }
        ],
        "queries": [],
        "qrels": [],
        "gold": [],
    }
    stats = {
        artifact: write_rows(
            bundle / f"{artifact}.parquet",
            artifact,
            rows[artifact],
            format="parquet",
        )
        for artifact in ARTIFACTS
    }
    logical = {artifact: stats[artifact].logical_sha256 for artifact in ARTIFACTS}
    manifest = {
        "schema_version": 2,
        "format": "parquet",
        "artifacts": {artifact: f"{artifact}.parquet" for artifact in ARTIFACTS},
        "schema": schema_descriptor(),
        "counts": {"documents": 1, "queries": 0, "qrels": 0, "gold": 0},
        "sha256": {
            f"{artifact}.parquet": stats[artifact].sha256 for artifact in ARTIFACTS
        },
        "logical_sha256": logical,
        "revision": revision_from_digests(logical),
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for path in sorted(bundle.iterdir()):
            archive.write(path, path.name)

    project = ProjectService(ProjectStore(tmp_path / "state")).import_zip(
        "Parquet corpus", payload.getvalue()
    )

    assert not (Path(project.corpus_path) / "notes").exists()
    assert list(Path(project.corpus_path).rglob("*.md")) == []
