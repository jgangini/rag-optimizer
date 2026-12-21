from __future__ import annotations

import io
import json
import stat
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import rag_calibrator.api as api_module
from rag_calibrator.api import IndexRequest, _run_calibration_job, _run_index_job, create_app
from rag_calibrator.corpus_io import (
    ARTIFACTS,
    revision_from_digests,
    schema_descriptor,
    write_rows,
)
from rag_calibrator.models import CalibrationRequest, RunProgress
from rag_calibrator.services import ProjectService
from rag_calibrator.storage import ProjectStore
from rag_calibrator.strategies import pipeline_snapshot


def test_api_collection_does_not_recover_the_live_workspace() -> None:
    home = api_module.app.state.store.home
    assert home.name.startswith("rag-calibrator-tests-")
    assert home != Path(__file__).resolve().parents[3] / "data"


def _v2_zip(
    tmp_path: Path,
    rows: dict[str, list[dict[str, object]]] | None = None,
) -> bytes:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    rows = rows or {
        "corpus": [
            {
                "doc_id": "doc_1",
                "title": "Document",
                "text": "Corpus content",
                "source_type": "fixture",
                "path": "fixture/doc_1",
                "content_hash": "hash",
            }
        ],
        "queries": [
            {
                "query_id": "query_1",
                "text": "Question",
                "question_type": "fact",
                "source_types": ["fixture"],
            }
        ],
        "qrels": [{"query_id": "query_1", "doc_id": "doc_1", "relevance": 1}],
        "gold": [
            {"query_id": "query_1", "gold_answer": "Answer", "answer_facts": ["Fact"]}
        ],
    }
    artifacts = {artifact: f"{artifact}.parquet" for artifact in ARTIFACTS}
    stats = {
        artifact: write_rows(
            bundle / artifacts[artifact], artifact, rows[artifact], format="parquet"
        )
        for artifact in ARTIFACTS
    }
    logical = {artifact: stats[artifact].logical_sha256 for artifact in ARTIFACTS}
    manifest = {
        "schema_version": 2,
        "format": "parquet",
        "artifacts": artifacts,
        "schema": schema_descriptor(),
        "counts": {
            "documents": len(rows["corpus"]),
            "queries": len(rows["queries"]),
            "qrels": len(rows["qrels"]),
            "gold": len(rows["gold"]),
        },
        "sha256": {
            artifacts[artifact]: stats[artifact].sha256 for artifact in ARTIFACTS
        },
        "logical_sha256": logical,
        "revision": revision_from_digests(logical),
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (bundle / "README.md").write_text("Example bundle", encoding="utf-8")
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for path in bundle.iterdir():
            archive.write(path, path.name)
    return payload.getvalue()


def _notes_zip() -> bytes:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr(
            "notes/product/limits.md",
            "# Product limits\n\nThe limit is 10 MiB.\n",
        )
    return payload.getvalue()


def _evaluation_zip(tmp_path: Path) -> bytes:
    bundle = tmp_path / "evaluation"
    bundle.mkdir()
    rows = {
        "queries": [
            {
                "query_id": "query_1",
                "text": "What is the limit?",
                "question_type": "fact",
                "source_types": ["markdown"],
            }
        ],
        "qrels": [
            {
                "query_id": "query_1",
                "doc_id": "notes/product/limits.md",
                "relevance": 2,
            }
        ],
        "gold": [
            {
                "query_id": "query_1",
                "gold_answer": "The limit is 10 MiB.",
                "answer_facts": ["Limit is 10 MiB"],
            }
        ],
    }
    for artifact, artifact_rows in rows.items():
        write_rows(
            bundle / f"{artifact}.parquet",
            artifact,
            artifact_rows,
            format="parquet",
        )
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for path in sorted(bundle.iterdir()):
            archive.write(path, path.name)
    return payload.getvalue()


def test_api_imports_parquet_v2_zip_and_schedules_dense_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Recorder:
        args: tuple[object, ...] = ()

        def submit(self, *args: object) -> None:
            self.args = args

    recorder = Recorder()
    monkeypatch.setattr(api_module, "JOB_EXECUTOR", recorder)
    client = TestClient(create_app(tmp_path / "state"))

    response = client.post(
        "/api/projects/import",
        params={"name": "Imported corpus"},
        content=_v2_zip(tmp_path),
        headers={"content-type": "application/zip"},
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["job_id"].startswith("run_")
    assert payload["project"]["character_count"] == len("Corpus content")
    assert payload["project"]["manifest_counts"]["documents"] == 1
    assert recorder.args[-1].dense is True


def test_api_previews_parquet_artifact_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Recorder:
        def submit(self, *args: object) -> None:
            del args

    monkeypatch.setattr(api_module, "JOB_EXECUTOR", Recorder())
    client = TestClient(create_app(tmp_path / "state"))
    imported = client.post(
        "/api/projects/import",
        params={"name": "Preview corpus"},
        content=_v2_zip(tmp_path),
        headers={"content-type": "application/zip"},
    ).json()

    response = client.get(
        f"/api/projects/{imported['project']['id']}/artifacts/queries/preview"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["artifact"] == "queries"
    assert [column["name"] for column in payload["columns"]] == [
        "query_id",
        "text",
        "question_type",
        "source_types",
    ]
    assert payload["rows"] == [
        {
            "query_id": "query_1",
            "text": "Question",
            "question_type": "fact",
            "source_types": ["fixture"],
        }
    ]
    assert payload["total_rows"] == 1


def test_api_compares_one_question_across_selected_strategies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {}

    def compare(self: object, project_id: str, request: object) -> dict[str, object]:
        del self
        observed["project_id"] = project_id
        observed["request"] = request
        return {"conversation_id": "conv_comparison", "responses": []}

    monkeypatch.setattr(api_module.ChatService, "compare", compare)
    client = TestClient(create_app(tmp_path / "state"))

    response = client.post(
        "/api/projects/project_1/chat/compare",
        json={
            "question": "Compare this evidence",
            "strategy_ids": ["lexical_bm25", "hybrid_rrf"],
            "allow_external_processing": True,
        },
    )

    assert response.status_code == 200
    assert response.json() == {"conversation_id": "conv_comparison", "responses": []}
    assert observed["project_id"] == "project_1"
    assert observed["request"].strategy_ids == ["lexical_bm25", "hybrid_rrf"]


def test_api_streams_chat_comparison_progress_in_strategy_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeResponse:
        def __init__(self, strategy_id: str) -> None:
            self.strategy_id = strategy_id

        def model_dump(self, **_kwargs: object) -> dict[str, object]:
            return {
                "answer": f"answer from {self.strategy_id}",
                "strategy_id": self.strategy_id,
                "conversation_id": "conv_stream",
                "run_id": f"run_{self.strategy_id}",
                "citations": [],
                "metrics": {},
                "trace": [],
            }

    def compare_responses(self: object, project_id: str, request: object):
        del self
        assert project_id == "project_1"
        assert request.strategy_ids == ["lexical_bm25", "hybrid_rrf"]
        return "conv_stream", iter(
            [FakeResponse("lexical_bm25"), FakeResponse("hybrid_rrf")]
        )

    monkeypatch.setattr(api_module.ChatService, "compare_responses", compare_responses)
    client = TestClient(create_app(tmp_path / "state"))

    response = client.post(
        "/api/projects/project_1/chat/compare/stream",
        json={
            "question": "Compare this evidence",
            "strategy_ids": ["lexical_bm25", "hybrid_rrf"],
            "allow_external_processing": True,
        },
    )

    events = [json.loads(line) for line in response.text.splitlines()]
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert response.headers["x-accel-buffering"] == "no"
    assert [event["type"] for event in events] == [
        "started",
        "strategy_started",
        "strategy_completed",
        "strategy_started",
        "strategy_completed",
        "completed",
    ]
    assert events[0]["conversation_id"] == "conv_stream"
    assert events[2]["response"]["strategy_id"] == "lexical_bm25"
    assert events[4]["response"]["strategy_id"] == "hybrid_rrf"
    assert events[-1]["success"] is True


def test_api_stream_reports_strategy_failure_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def compare_responses(self: object, project_id: str, request: object):
        del self, request
        assert project_id == "project_1"

        def fail():
            raise RuntimeError("provider failed")
            yield

        return "conv_stream", fail()

    monkeypatch.setattr(api_module.ChatService, "compare_responses", compare_responses)
    client = TestClient(create_app(tmp_path / "state"))

    response = client.post(
        "/api/projects/project_1/chat/compare/stream",
        json={
            "question": "Compare this evidence",
            "strategy_ids": ["lexical_bm25", "hybrid_rrf"],
            "allow_external_processing": True,
        },
    )

    events = [json.loads(line) for line in response.text.splitlines()]
    assert [event["type"] for event in events] == [
        "started",
        "strategy_started",
        "strategy_failed",
        "completed",
    ]
    assert events[2]["strategy_id"] == "lexical_bm25"
    assert events[2]["error"] == "provider failed"
    assert events[-1]["success"] is False


def test_api_samples_questions_from_the_project_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Recorder:
        def submit(self, *args: object) -> None:
            del args

    monkeypatch.setattr(api_module, "JOB_EXECUTOR", Recorder())
    rows = {
        "corpus": [
            {
                "doc_id": "doc_1",
                "title": "Document one",
                "text": "Corpus content one",
                "source_type": "fixture",
                "path": "fixture/doc_1",
                "content_hash": "hash-1",
            },
            {
                "doc_id": "doc_2",
                "title": "Document two",
                "text": "Corpus content two",
                "source_type": "fixture",
                "path": "fixture/doc_2",
                "content_hash": "hash-2",
            },
        ],
        "queries": [
            {
                "query_id": "query_1",
                "text": "First test question",
                "question_type": "fact",
                "source_types": ["fixture"],
            },
            {
                "query_id": "query_2",
                "text": "Second test question",
                "question_type": "fact",
                "source_types": ["fixture"],
            },
        ],
        "qrels": [
            {"query_id": "query_1", "doc_id": "doc_1", "relevance": 1},
            {"query_id": "query_2", "doc_id": "doc_2", "relevance": 1},
        ],
        "gold": [
            {"query_id": "query_1", "gold_answer": "First answer", "answer_facts": ["First fact"]},
            {
                "query_id": "query_2",
                "gold_answer": "Second answer",
                "answer_facts": ["Second fact"],
            },
        ],
    }
    client = TestClient(create_app(tmp_path / "state"))
    imported = client.post(
        "/api/projects/import",
        params={"name": "Questions corpus"},
        content=_v2_zip(tmp_path, rows),
        headers={"content-type": "application/zip"},
    ).json()

    response = client.get(
        f"/api/projects/{imported['project']['id']}/benchmark-questions",
        params=[("limit", "3"), ("exclude_query_id", "query_1")],
    )

    assert response.status_code == 200
    assert response.json() == [{"query_id": "query_2", "text": "Second test question"}]


def test_api_filters_preview_rows_by_query_id_and_links_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Recorder:
        def submit(self, *args: object) -> None:
            del args

    documents = [
        {
            "doc_id": f"doc_{index}",
            "title": f"Document {index}",
            "text": f"Corpus content {index}",
            "source_type": "fixture",
            "path": f"fixture/doc_{index}",
            "content_hash": f"hash-{index}",
        }
        for index in range(1, 12)
    ]
    rows = {
        "corpus": documents,
        "queries": [
            {
                "query_id": "query_1",
                "text": "First question",
                "question_type": "fact",
                "source_types": ["fixture"],
            },
            {
                "query_id": "query_2",
                "text": "Second question",
                "question_type": "fact",
                "source_types": ["fixture"],
            },
        ],
        "qrels": [
            {"query_id": "query_1", "doc_id": "doc_1", "relevance": 1},
            {"query_id": "query_2", "doc_id": "doc_10", "relevance": 2},
            {"query_id": "query_2", "doc_id": "doc_11", "relevance": 1},
        ],
        "gold": [
            {"query_id": "query_1", "gold_answer": "First", "answer_facts": ["First"]},
            {"query_id": "query_2", "gold_answer": "Second", "answer_facts": ["Second"]},
        ],
    }
    monkeypatch.setattr(api_module, "JOB_EXECUTOR", Recorder())
    client = TestClient(create_app(tmp_path / "state"))
    imported = client.post(
        "/api/projects/import",
        params={"name": "Linked preview corpus"},
        content=_v2_zip(tmp_path, rows),
        headers={"content-type": "application/zip"},
    ).json()
    project_id = imported["project"]["id"]

    unfiltered = client.get(f"/api/projects/{project_id}/artifacts/corpus/preview")
    assert unfiltered.status_code == 200
    assert len(unfiltered.json()["rows"]) == 10
    assert unfiltered.json()["total_rows"] == 11
    assert unfiltered.json()["query_ids"] == ["query_1", "query_2"]

    second_page = client.get(
        f"/api/projects/{project_id}/artifacts/corpus/preview",
        params={"offset": 10},
    )
    assert second_page.status_code == 200
    assert [row["doc_id"] for row in second_page.json()["rows"]] == ["doc_11"]
    assert second_page.json()["total_rows"] == 11

    qrels = client.get(
        f"/api/projects/{project_id}/artifacts/qrels/preview",
        params={"query_id": "query_2"},
    )
    assert qrels.status_code == 200
    assert [row["doc_id"] for row in qrels.json()["rows"]] == ["doc_10", "doc_11"]
    assert qrels.json()["total_rows"] == 2

    corpus = client.get(
        f"/api/projects/{project_id}/artifacts/corpus/preview",
        params={"query_id": "query_2"},
    )
    assert corpus.status_code == 200
    assert [row["doc_id"] for row in corpus.json()["rows"]] == ["doc_10", "doc_11"]
    assert corpus.json()["total_rows"] == 2

    searched = client.get(
        f"/api/projects/{project_id}/artifacts/corpus/preview",
        params={"search": "Document 10"},
    )
    assert searched.status_code == 200
    assert [row["doc_id"] for row in searched.json()["rows"]] == ["doc_10"]
    assert searched.json()["total_rows"] == 1

    combined = client.get(
        f"/api/projects/{project_id}/artifacts/corpus/preview",
        params={"query_id": "query_2", "search": "Document 10"},
    )
    assert combined.status_code == 200
    assert [row["doc_id"] for row in combined.json()["rows"]] == ["doc_10"]
    assert combined.json()["total_rows"] == 1


def test_api_imports_markdown_as_exploratory_and_queues_lexical_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Recorder:
        args: tuple[object, ...] = ()

        def submit(self, *args: object) -> None:
            self.args = args

    recorder = Recorder()
    monkeypatch.setattr(api_module, "JOB_EXECUTOR", recorder)
    client = TestClient(create_app(tmp_path / "state"))

    response = client.post(
        "/api/projects/import-notes",
        params={"name": "Markdown notes"},
        content=_notes_zip(),
        headers={"content-type": "application/zip"},
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["job_id"].startswith("run_")
    assert payload["project"]["source_kind"] == "markdown"
    assert payload["project"]["benchmark_status"] == "exploratory"
    assert payload["project"]["manifest_counts"] == {
        "documents": 1,
        "queries": 0,
        "qrels": 0,
        "gold": 0,
    }
    assert recorder.args[-1].dense is False


def test_api_blocks_exploratory_markdown_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Recorder:
        def submit(self, *args: object) -> None:
            del args

    monkeypatch.setattr(api_module, "JOB_EXECUTOR", Recorder())
    client = TestClient(create_app(tmp_path / "state"))
    imported = client.post(
        "/api/projects/import-notes",
        params={"name": "Markdown notes"},
        content=_notes_zip(),
        headers={"content-type": "application/zip"},
    ).json()

    response = client.post(
        f"/api/projects/{imported['project']['id']}/calibrations",
        json={"strategies": ["agentic_search"], "sample_size": 1},
    )

    assert response.status_code == 409
    assert "require evaluation artifacts" in response.json()["detail"]


def test_api_promotes_markdown_evaluation_and_queues_dense_reindex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Recorder:
        calls: list[tuple[object, ...]] = []

        def submit(self, *args: object) -> None:
            self.calls.append(args)

    recorder = Recorder()
    monkeypatch.setattr(api_module, "JOB_EXECUTOR", recorder)
    client = TestClient(create_app(tmp_path / "state"))
    imported = client.post(
        "/api/projects/import-notes",
        params={"name": "Markdown notes"},
        content=_notes_zip(),
        headers={"content-type": "application/zip"},
    ).json()
    project_id = imported["project"]["id"]

    response = client.post(
        f"/api/projects/{project_id}/evaluation",
        content=_evaluation_zip(tmp_path),
        headers={"content-type": "application/zip"},
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["job_id"].startswith("run_")
    assert payload["project"]["id"] == project_id
    assert payload["project"]["source_kind"] == "markdown"
    assert payload["project"]["benchmark_status"] == "ready"
    assert payload["project"]["manifest_counts"] == {
        "documents": 1,
        "queries": 1,
        "qrels": 1,
        "gold": 1,
    }
    index_request = recorder.calls[-1][-1]
    assert index_request.dense is True
    assert index_request.force is True


@pytest.mark.parametrize("kind", ["zip-slip", "symlink", "case-collision"])
def test_zip_import_rejects_unsafe_members(tmp_path: Path, kind: str) -> None:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        if kind == "zip-slip":
            archive.writestr("../manifest.json", "{}")
        elif kind == "symlink":
            member = zipfile.ZipInfo("manifest.json")
            member.create_system = 3
            member.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(member, "corpus.parquet")
        else:
            archive.writestr("README.md", "first")
            archive.writestr("readme.md", "second")

    service = ProjectService(ProjectStore(tmp_path / "state"))
    with pytest.raises(ValueError):
        service.import_zip("Unsafe", payload.getvalue())


def test_api_creates_project_and_builds_local_index(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    document = {
        "doc_id": "dsid_1",
        "title": "Limits",
        "text": "The limit is 10 MiB.",
        "source_type": "github",
        "path": "github/limits.json",
        "content_hash": "hash",
    }
    (corpus / "corpus.jsonl").write_text(json.dumps(document) + "\n", encoding="utf-8")
    (corpus / "manifest.json").write_text(
        json.dumps({"sha256": {"corpus.jsonl": "abc"}}), encoding="utf-8"
    )
    client = TestClient(create_app(tmp_path / "state"))

    project_response = client.post(
        "/api/projects", json={"name": "Test", "corpus_path": str(corpus)}
    )
    assert project_response.status_code == 201
    project_payload = project_response.json()
    assert project_payload["lexical_ready"] is False
    assert project_payload["dense_ready"] is False
    assert project_payload["schema_version"] == 1
    assert project_payload["corpus_revision"] == "abc"
    assert project_payload["manifest_valid"] is True
    assert project_payload["manifest_hashes"] == {"corpus.jsonl": "abc"}
    project_id = project_payload["id"]
    job_id = client.post(
        f"/api/projects/{project_id}/index", json={"dense": False, "force": False}
    ).json()["job_id"]

    status = "pending"
    for _ in range(100):
        status = client.get(f"/api/jobs/{job_id}").json()["status"]
        if status in {"completed", "failed"}:
            break
        time.sleep(0.01)

    assert status == "completed"
    progress = client.get(f"/api/jobs/{job_id}").json()["progress"]
    assert progress["stage_id"] == "lexical"
    assert progress["completed_steps"] == 1
    assert progress["total_steps"] == 1
    listed = client.get("/api/projects").json()
    assert listed[0]["lexical_ready"] is True
    assert listed[0]["dense_ready"] is False
    fetched = client.get(f"/api/projects/{project_id}")
    assert fetched.status_code == 200
    assert fetched.json()["lexical_ready"] is True
    assert fetched.json()["dense_ready"] is False
    assert client.get("/api/strategies").status_code == 200


def test_project_build_creates_a_separate_openai_dense_index_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Embedder:
        revision = "fixture"
        max_seq_length = 512
        batch_size = 2

        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def embed(self, texts: list[str], input_type: str) -> np.ndarray:
            del input_type
            return np.asarray([[float(index + 1), 1.0] for index, _ in enumerate(texts)])

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text(
        json.dumps(
            {
                "doc_id": "doc_1",
                "title": "Document",
                "text": "Corpus content",
                "source_type": "fixture",
                "path": "fixture/doc_1",
                "content_hash": "hash",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (corpus / "manifest.json").write_text(
        json.dumps({"sha256": {"corpus.jsonl": "abc"}}), encoding="utf-8"
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    service = ProjectService(ProjectStore(tmp_path / "state"))
    project = service.create("Test", corpus)

    service.build_index(
        project.id,
        openai_dense=True,
        embedder=Embedder("nomic-fixture"),
        openai_embedder=Embedder("openai-fixture"),
    )

    openai_index = service.store.project_dir(project.id) / "index" / "dense-openai"
    assert (openai_index / "dense.manifest.json").is_file()
    assert (openai_index / "embeddings.f16.npy").is_file()
    assert (openai_index / "dense.ids.jsonl").is_file()


def test_project_capabilities_require_complete_index_artifacts(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    state = tmp_path / "state"
    client = TestClient(create_app(state))
    project_id = client.post(
        "/api/projects", json={"name": "Test", "corpus_path": str(corpus)}
    ).json()["id"]
    index = state / "projects" / project_id / "index"
    index.mkdir()
    (index / "documents.sqlite").touch()

    partial_lexical = client.get(f"/api/projects/{project_id}").json()
    assert partial_lexical["lexical_ready"] is False
    assert partial_lexical["dense_ready"] is False

    (index / "lexical.manifest.json").write_text("{}", encoding="utf-8")
    (index / "dense.manifest.json").write_text("{}", encoding="utf-8")
    (index / "embeddings.f16.npy").touch()
    partial_dense = client.get(f"/api/projects/{project_id}").json()
    assert partial_dense["lexical_ready"] is True
    assert partial_dense["dense_ready"] is False

    (index / "dense.ids.jsonl").touch()
    complete = client.get(f"/api/projects/{project_id}").json()
    assert complete["lexical_ready"] is True
    assert complete["dense_ready"] is True


def test_get_project_returns_not_found(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "state"))

    response = client.get("/api/projects/missing")

    assert response.status_code == 404
    assert response.json()["detail"] == "Unknown project: missing"


def test_api_deletes_project_and_preserves_external_corpus(tmp_path: Path) -> None:
    corpus = tmp_path / "external-corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    app = create_app(tmp_path / "state")
    client = TestClient(app)
    project = client.post(
        "/api/projects", json={"name": "Disposable", "corpus_path": str(corpus)}
    ).json()
    run_id = app.state.store.create_run(project["id"], "calibration", {})
    app.state.store.update_run(
        run_id,
        "completed",
        result={"sample_size": 1, "metrics": [], "benchmark": {}},
    )
    live_history = client.get("/api/calibrations")
    assert live_history.status_code == 200
    assert live_history.json()[0]["corpus_name"] == "Disposable"
    assert live_history.json()[0]["archived"] is False

    response = client.delete(f"/api/projects/{project['id']}")

    assert response.json() == {"status": "deleted"}
    assert client.get(f"/api/projects/{project['id']}").status_code == 404
    assert corpus.exists()
    history = client.get("/api/calibrations")
    assert history.status_code == 200
    assert history.json()[0]["id"] == run_id
    assert history.json()[0]["corpus_name"] == "Disposable"
    assert history.json()[0]["archived"] is True
    assert client.delete(f"/api/calibrations/{run_id}").json() == {
        "status": "deleted",
        "run_id": run_id,
    }


def test_api_cancels_active_runs_before_deleting_a_project(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    app = create_app(tmp_path / "state")
    client = TestClient(app)
    project = client.post(
        "/api/projects", json={"name": "Disposable", "corpus_path": str(corpus)}
    ).json()
    run_id = app.state.store.create_run(project["id"], "calibration", {})

    blocked = client.delete(f"/api/projects/{project['id']}")
    assert blocked.status_code == 409
    cancelling = client.delete(f"/api/projects/{project['id']}?cancel_active=true")
    assert cancelling.status_code == 202
    assert cancelling.json() == {"status": "cancellation_requested", "run_ids": [run_id]}
    assert app.state.store.get_run(run_id)["status"] == "cancel_requested"

    app.state.store.update_run(run_id, "cancelled", result={"cancelled": True})
    deleted = client.delete(f"/api/projects/{project['id']}?cancel_active=true")
    assert deleted.json() == {"status": "deleted"}


def test_api_lists_terminal_calibrations_for_one_project(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    app = create_app(tmp_path / "state")
    client = TestClient(app)
    first = client.post(
        "/api/projects", json={"name": "First", "corpus_path": str(corpus)}
    ).json()
    second = client.post(
        "/api/projects", json={"name": "Second", "corpus_path": str(corpus)}
    ).json()
    result = {
        "project_id": first["id"],
        "sample_size": 5,
        "metrics": [],
        "benchmark": {"corpus_revision": "revision", "query_ids_hash": "queries"},
    }
    completed_id = app.state.store.create_run(
        first["id"], "calibration", {"weights": {"quality": 50}}
    )
    incomplete_id = app.state.store.create_run(first["id"], "calibration", {})
    failed_id = app.state.store.create_run(first["id"], "calibration", {})
    other_id = app.state.store.create_run(second["id"], "calibration", {})
    app.state.store.update_run(completed_id, "completed", result=result)
    app.state.store.update_run(incomplete_id, "incomplete", result={**result, "incomplete": True})
    app.state.store.update_run(failed_id, "failed", error="failed")
    app.state.store.update_run(other_id, "completed", result={**result, "project_id": second["id"]})

    response = client.get(f"/api/projects/{first['id']}/calibrations")

    assert response.status_code == 200
    runs = response.json()
    assert {run["id"] for run in runs} == {completed_id, incomplete_id}
    assert all(run["result"]["benchmark"]["query_ids_hash"] == "queries" for run in runs)
    completed = next(run for run in runs if run["id"] == completed_id)
    assert completed["config"]["weights"]["quality"] == 50
    assert completed["progress"]["total_queries"] == 0
    assert completed["created_at"]
    assert completed["updated_at"]


def test_api_deletes_only_terminal_calibrations(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    app = create_app(tmp_path / "state")
    client = TestClient(app)
    project = client.post(
        "/api/projects", json={"name": "First", "corpus_path": str(corpus)}
    ).json()
    other_project = client.post(
        "/api/projects", json={"name": "Second", "corpus_path": str(corpus)}
    ).json()
    terminal_id = app.state.store.create_run(project["id"], "calibration", {})
    active_id = app.state.store.create_run(project["id"], "calibration", {})
    other_id = app.state.store.create_run(other_project["id"], "calibration", {})
    app.state.store.update_run(terminal_id, "incomplete", result={"incomplete": True})
    app.state.store.update_run(other_id, "completed", result={})

    calibration_url = f"/api/projects/{project['id']}/calibrations"
    deleted = client.delete(f"{calibration_url}/{terminal_id}")

    assert deleted.status_code == 200
    assert deleted.json() == {"status": "deleted", "run_id": terminal_id}
    assert client.get(f"{calibration_url}/{terminal_id}").status_code == 404
    assert client.delete(f"{calibration_url}/{active_id}").status_code == 409
    assert app.state.store.get_run(active_id)["status"] == "pending"
    assert client.delete(f"{calibration_url}/{other_id}").status_code == 404
    assert app.state.store.get_run(other_id)["status"] == "completed"


def test_app_recovers_runs_interrupted_by_a_restart(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    state = tmp_path / "state"
    store = ProjectStore(state)
    project = store.create_project("Restart", corpus)
    running_id = store.create_run(project.id, "calibration", {})
    requested_id = store.create_run(project.id, "index", {})
    assert store.start_run(running_id) is True
    assert store.request_run_cancellation(requested_id) == "cancel_requested"

    create_app(state)

    assert store.get_run(running_id)["status"] == "failed"
    assert store.get_run(requested_id)["status"] == "cancelled"


def test_index_worker_honors_cancellation_before_start(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Index", corpus)
    run_id = store.create_run(project.id, "index", {})
    store.request_run_cancellation(run_id)

    class NeverBuilds:
        def build_index(self, *args: object, **kwargs: object) -> dict[str, object]:
            raise AssertionError("cancelled index must not run")

    _run_index_job(store, NeverBuilds(), project.id, run_id, IndexRequest())  # type: ignore[arg-type]
    assert store.get_run(run_id)["status"] == "cancelled"


def test_api_persists_calibration_config_and_exposes_conversation_history(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    app = create_app(tmp_path / "state")
    client = TestClient(app)
    project = client.post(
        "/api/projects", json={"name": "Test", "corpus_path": str(corpus)}
    ).json()
    config = {
        "strategies": ["hybrid_rrf"],
        "strategy_configs": {"hybrid_rrf": {"top_k": 7, "candidate_k": 30}},
        "sample_size": 500,
    }

    saved = client.put(
        f"/api/projects/{project['id']}/calibration-config", json=config
    )
    assert saved.status_code == 200
    assert client.get(
        f"/api/projects/{project['id']}/calibration-config"
    ).json()["strategy_configs"] == config["strategy_configs"]

    store = app.state.store
    conversation_id = store.create_conversation(project["id"], "conv_api")
    run_id = store.create_run(project["id"], "chat", {})
    response = {"answer": "Persisted response", "citations": []}
    store.add_message(conversation_id, "user", "Find persisted chats", run_id=run_id)
    store.add_message(
        conversation_id,
        "assistant",
        "Persisted response",
        "hybrid_rrf",
        run_id,
    )
    store.update_run(run_id, "completed", result=response)

    summaries = client.get(
        "/api/conversations",
        params={"search": "persisted", "project_id": project["id"], "limit": 10},
    ).json()
    assert summaries[0]["id"] == conversation_id
    detail = client.get(f"/api/conversations/{conversation_id}").json()
    assert detail["messages"][1]["response"] == response
    assert client.delete(f"/api/conversations/{conversation_id}").json() == {
        "status": "deleted"
    }
    assert client.get(f"/api/conversations/{conversation_id}").status_code == 404


def test_strategy_api_reports_provider_availability_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    payload = TestClient(create_app(tmp_path / "state")).get("/api/strategies").json()
    by_id = {item["id"]: item for item in payload}

    assert by_id["lexical_bm25"]["available"] is True
    assert by_id["hybrid_rrf_cohere"]["available"] is False
    assert by_id["hybrid_rrf_cohere"]["provider"] == "Cohere"
    assert by_id["agentic_search"]["available"] is False
    assert all("API_KEY" not in str(item) for item in payload)

    monkeypatch.setenv("OPENAI_API_KEY", "configured-but-never-returned")
    disabled = TestClient(create_app(tmp_path / "state-2")).get(
        "/api/strategies", params={"allow_remote_context": False}
    ).json()
    assert next(item for item in disabled if item["id"] == "agentic_search")[
        "available"
    ] is False


def test_api_rejects_calibration_until_project_is_indexed(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    client = TestClient(create_app(tmp_path / "state"))
    project = client.post(
        "/api/projects", json={"name": "  Test  ", "corpus_path": str(corpus)}
    ).json()

    response = client.post(
        f"/api/projects/{project['id']}/calibrations",
        json={"strategies": ["lexical_bm25"], "sample_size": 1},
    )

    assert project["name"] == "Test"
    assert response.status_code == 409
    assert response.json()["detail"] == "Project must be indexed first"


def test_calibration_worker_honors_cancellation_before_start(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    run_id = store.create_run(project.id, "calibration", {})
    store.request_run_cancellation(run_id)

    class NeverRuns:
        def run(self, *args, **kwargs):
            raise AssertionError("cancelled job must not run")

    _run_calibration_job(
        store,
        NeverRuns(),  # type: ignore[arg-type]
        project.id,
        run_id,
        CalibrationRequest(),
    )

    run = store.get_run(run_id)
    assert run["status"] == "cancelled"
    assert run["result"] == {"cancelled": True}


def test_calibration_worker_persists_progress_and_pipeline(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    run_id = store.create_run(project.id, "calibration", {})

    class ReportsProgress:
        def run(self, _project_id, _request, *, should_cancel, on_progress):
            assert should_cancel() is False
            on_progress(
                RunProgress(
                    strategy_id="hybrid_rrf",
                    stage_id="rrf",
                    completed_queries=2,
                    total_queries=3,
                ),
                pipeline_snapshot("hybrid_rrf", "corpus-rev"),
            )
            return {"metrics": []}

    _run_calibration_job(
        store,
        ReportsProgress(),  # type: ignore[arg-type]
        project.id,
        run_id,
        CalibrationRequest(),
    )

    run = store.get_run(run_id)
    assert run["status"] == "completed"
    assert run["progress"]["stage_id"] == "rrf"
    assert run["progress"]["completed_queries"] == 2
    assert run["pipeline_snapshot"]["strategy_id"] == "hybrid_rrf"


def test_api_stores_calibration_sample_as_project_reference(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "state"))
    rows = {
        "corpus": [
            {
                "doc_id": "doc_1",
                "title": "Document",
                "text": "Corpus content",
                "source_type": "fixture",
                "path": "fixture/doc_1",
                "content_hash": "hash",
            }
        ],
        "queries": [
            {
                "query_id": "query_1",
                "text": "Question",
                "question_type": "fact",
                "source_types": ["fixture"],
            },
            {
                "query_id": "query_2",
                "text": "Unanswerable question",
                "question_type": "info_not_found",
                "source_types": [],
            },
        ],
        "qrels": [{"query_id": "query_1", "doc_id": "doc_1", "relevance": 1}],
        "gold": [
            {"query_id": "query_1", "gold_answer": "Answer", "answer_facts": ["Fact"]},
            {
                "query_id": "query_2",
                "gold_answer": "Insufficient evidence",
                "answer_facts": [],
            },
        ],
    }
    project = client.app.state.projects.import_zip("Sample corpus", _v2_zip(tmp_path, rows))
    payload = (
        b'{"query_id":"query_2","text":"Unanswerable question",'
        b'"question_type":"info_not_found"}\n'
    )

    response = client.post(
        f"/api/projects/{project.id}/calibration-samples",
        content=payload,
        headers={"content-type": "application/x-ndjson"},
    )

    assert response.status_code == 201
    saved = response.json()
    assert saved["query_count"] == 1
    assert saved["evaluation_file"].startswith("evaluation-samples/")
    sample = client.app.state.store.resolve_calibration_sample(
        project.id, saved["evaluation_file"]
    )
    assert json.loads(sample.read_text(encoding="utf-8")) == {
        "query_id": "query_2",
        "text": "Unanswerable question",
        "question_type": "info_not_found",
    }

    config = client.put(
        f"/api/projects/{project.id}/calibration-config",
        json={"evaluation_file": saved["evaluation_file"], "sample_size": 500},
    )
    assert config.status_code == 200
    assert config.json()["sample_size"] == 1


def test_api_rejects_invalid_or_external_calibration_samples(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "state"))
    project = client.app.state.projects.import_zip("Sample corpus", _v2_zip(tmp_path))
    endpoint = f"/api/projects/{project.id}/calibration-samples"

    duplicate = client.post(
        endpoint,
        content=b'{"query_id":"query_1","text":"One"}\n{"query_id":"query_1","text":"Two"}\n',
        headers={"content-type": "application/x-ndjson"},
    )
    assert duplicate.status_code == 400
    assert "repeats" in duplicate.json()["detail"]

    unknown = client.post(
        endpoint,
        content=b'{"query_id":"unknown","text":"Question"}\n',
        headers={"content-type": "application/x-ndjson"},
    )
    assert unknown.status_code == 400
    assert "queries and gold" in unknown.json()["detail"]

    external = client.put(
        f"/api/projects/{project.id}/calibration-config",
        json={"evaluation_file": "C:\\\\outside.jsonl", "sample_size": 1},
    )
    assert external.status_code == 400
    assert "project-local" in external.json()["detail"]


def test_api_persists_masked_provider_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    state = tmp_path / "state"
    client = TestClient(create_app(state))

    initial = client.get("/api/settings/providers")
    assert initial.status_code == 200
    assert initial.json()["openai"] == {"configured": False, "masked_key": None}

    response = client.put(
        "/api/settings/providers",
        json={"openai_api_key": "sk-local-secret-1234", "cohere_api_key": "cohere-local-5678"},
    )

    assert response.status_code == 200
    assert response.json()["openai"] == {"configured": True, "masked_key": "••••1234"}
    assert response.json()["cohere"] == {"configured": True, "masked_key": "••••5678"}
    assert "sk-local-secret-1234" not in response.text

    restarted = TestClient(create_app(state)).get("/api/settings/providers")
    assert restarted.status_code == 200
    assert restarted.json()["openai"]["masked_key"] == "••••1234"


def test_api_persists_agent_models_and_context_retry_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = ["gpt-5.4-nano", "gpt-5.5"]
    monkeypatch.setattr(
        "rag_calibrator.settings_api.list_available_models", lambda **_: models
    )
    monkeypatch.setattr(
        "rag_calibrator.settings_api._available_models_for_candidate_key",
        lambda _key: models,
    )
    state = tmp_path / "state"
    client = TestClient(create_app(state))

    response = client.put(
        "/api/settings/providers",
        json={
            "openai_api_key": "sk-local-agent-1234",
            "calibration_advisor_model": "gpt-5.5",
            "benchmark_generation_model": "gpt-5.4-nano",
            "benchmark_evaluation_model": "gpt-5.5",
            "calibration_advisor_retry_limit": 2,
        },
    )

    assert response.status_code == 200
    advisor = response.json()["calibration_advisor"]
    assert advisor["model"] == "gpt-5.5"
    assert advisor["generation_model"] == "gpt-5.4-nano"
    assert advisor["evaluation_model"] == "gpt-5.5"
    assert advisor["retry_limit"] == 2
    assert client.app.state.calibration.answerer.model_name == "gpt-5.4-nano"
    assert client.app.state.calibration.judge.model_name == "gpt-5.5"

    restarted = TestClient(create_app(state)).get("/api/settings/providers")
    assert restarted.status_code == 200
    assert restarted.json()["calibration_advisor"]["retry_limit"] == 2


def test_provider_settings_reject_model_before_persisting_candidate_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        "rag_calibrator.settings_api._available_models_for_candidate_key",
        lambda _key: ["gpt-4.1"],
    )
    state = tmp_path / "state"
    client = TestClient(create_app(state))

    response = client.put(
        "/api/settings/providers",
        json={
            "openai_api_key": "sk-must-not-persist-1234",
            "calibration_advisor_model": "gpt-5.5",
        },
    )

    assert response.status_code == 400
    assert client.app.state.provider_settings.status()["openai"] == {
        "configured": False,
        "masked_key": None,
    }
    assert not (state / "provider-settings.json").exists()
