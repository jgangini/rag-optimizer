from __future__ import annotations

import io
import json
import sqlite3
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rag_calibrator.corpus_io import (
    ARTIFACTS,
    revision_from_digests,
    schema_descriptor,
    write_rows,
)
from rag_calibrator.models import CalibrationRequest, RunProgress, StrategyRunConfig
from rag_calibrator.services import ProjectService
from rag_calibrator.storage import ProjectStore, calibrator_home
from rag_calibrator.strategies import pipeline_snapshot


def test_default_home_remains_at_repository_data_after_reorganization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_CALIBRATOR_HOME", raising=False)

    assert calibrator_home() == Path(__file__).resolve().parents[3] / "data"


def test_project_store_creates_unique_local_projects(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")

    first = store.create_project("Enterprise RAG Bench", corpus)
    second = store.create_project("Enterprise RAG Bench", corpus)

    assert first.id == "enterprise-rag-bench"
    assert second.id == "enterprise-rag-bench-2"
    assert [project.id for project in store.list_projects()] == [first.id, second.id]


def test_project_store_rejects_missing_corpus(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "state")

    with pytest.raises(ValueError):
        store.create_project("Missing", tmp_path / "missing")


def test_project_store_rejects_incomplete_v2_bundle(tmp_path: Path) -> None:
    corpus = tmp_path / "incomplete"
    corpus.mkdir()
    (corpus / "corpus.parquet").write_bytes(b"PAR1")
    (corpus / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "format": "parquet",
                "artifacts": {"corpus": "corpus.parquet"},
                "revision": "not-validated",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid v2 corpus bundle"):
        ProjectStore(tmp_path / "state").create_project("Incomplete", corpus)


def test_project_store_exposes_legacy_and_parquet_bundle_metadata(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "corpus.jsonl").write_text("", encoding="utf-8")
    (legacy / "manifest.json").write_text(
        json.dumps({"format_version": 1, "sha256": {"corpus.jsonl": "legacy-rev"}}),
        encoding="utf-8",
    )
    parquet = tmp_path / "parquet"
    parquet.mkdir()
    artifacts = {
        name: f"{name}.parquet" for name in ("corpus", "queries", "qrels", "gold")
    }
    rows = {
        "corpus": [
            {
                "doc_id": "doc_1",
                "title": "Document",
                "text": "Content",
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
    stats = {
        artifact: write_rows(
            parquet / artifacts[artifact],
            artifact,
            rows[artifact],
            format="parquet",
        )
        for artifact in ARTIFACTS
    }
    physical = {artifacts[name]: stats[name].sha256 for name in ARTIFACTS}
    logical = {name: stats[name].logical_sha256 for name in ARTIFACTS}
    revision = revision_from_digests(logical)
    (parquet / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "format": "parquet",
                "artifacts": artifacts,
                "schema": schema_descriptor(),
                "counts": {"documents": 1, "queries": 1, "qrels": 1, "gold": 1},
                "sha256": physical,
                "logical_sha256": logical,
                "revision": revision,
            }
        ),
        encoding="utf-8",
    )
    store = ProjectStore(tmp_path / "state")

    legacy_project = store.create_project("Legacy", legacy)
    parquet_project = store.create_project("Parquet", parquet)

    assert legacy_project.schema_version == 1
    assert legacy_project.corpus_revision == "legacy-rev"
    assert legacy_project.manifest_valid is True
    assert parquet_project.schema_version == 2
    assert parquet_project.corpus_revision == revision
    assert parquet_project.manifest_valid is True
    assert parquet_project.manifest_counts["documents"] == 1
    assert parquet_project.manifest_hashes["corpus.parquet"] == physical["corpus.parquet"]
    assert parquet_project.character_count == len("Content")

    (parquet / "manifest.json").write_text("{}", encoding="utf-8")
    persisted = ProjectStore(tmp_path / "state").get_project(parquet_project.id)
    assert persisted.corpus_revision == revision
    assert persisted.manifest_valid is True
    assert persisted.character_count == len("Content")


def test_project_store_persists_markdown_lifecycle_contract(tmp_path: Path) -> None:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("notes/guide.md", "# Guide\nEvidence.\n")
    state = tmp_path / "state"
    created = ProjectService(ProjectStore(state)).import_notes_zip(
        "Markdown", payload.getvalue()
    )

    persisted = ProjectStore(state).get_project(created.id)

    assert persisted.source_kind == "markdown"
    assert persisted.benchmark_status == "exploratory"


def test_conversation_cannot_cross_project_boundary(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    first = store.create_project("First", corpus)
    second = store.create_project("Second", corpus)
    conversation_id = store.create_conversation(first.id, "conv_shared")

    assert store.create_conversation(first.id, conversation_id) == conversation_id
    with pytest.raises(ValueError, match="different project"):
        store.create_conversation(second.id, conversation_id)


def test_conversation_history_is_searchable_persistent_and_deletable(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    state = tmp_path / "state"
    store = ProjectStore(state)
    project = store.create_project("Test", corpus)
    conversation_id = store.create_conversation(project.id, "conv_history")
    run_id = store.create_run(project.id, "chat", {})
    response = {
        "answer": "Stored answer",
        "strategy_id": "lexical_bm25",
        "conversation_id": conversation_id,
        "run_id": run_id,
        "citations": [],
        "metrics": {},
        "trace": [],
    }
    store.add_message(conversation_id, "user", "How does retention work?", run_id=run_id)
    store.add_message(
        conversation_id,
        "assistant",
        "Stored answer",
        "lexical_bm25",
        run_id,
    )
    store.update_run(run_id, "completed", result=response)

    summaries = store.list_conversations(search="retention", project_id=project.id)
    assert [item.id for item in summaries] == [conversation_id]
    assert summaries[0].title == "How does retention work?"

    detail = ProjectStore(state).get_conversation(conversation_id)
    assert [message.role for message in detail.messages] == ["user", "assistant"]
    assert detail.messages[1].response == response

    store.delete_conversation(conversation_id)
    with pytest.raises(KeyError, match="Unknown conversation"):
        store.get_conversation(conversation_id)


def test_calibration_config_is_persisted_per_project(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    state = tmp_path / "state"
    store = ProjectStore(state)
    project = store.create_project("Test", corpus)
    config = CalibrationRequest(
        strategies=["hybrid_rrf"],
        strategy_configs={"hybrid_rrf": StrategyRunConfig(top_k=7, candidate_k=30)},
        sample_size=500,
    )

    assert store.set_calibration_config(project.id, config) == config
    assert ProjectStore(state).get_calibration_config(project.id) == config


def test_run_start_and_cancellation_are_atomic(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    run_id = store.create_run(project.id, "calibration", {})

    assert store.request_run_cancellation(run_id) == "cancel_requested"
    assert store.start_run(run_id) is False
    assert store.get_run(run_id)["status"] == "cancel_requested"

    running_id = store.create_run(project.id, "calibration", {})
    assert store.start_run(running_id) is True
    assert store.request_run_cancellation(running_id) == "cancel_requested"
    store.update_run(
        running_id,
        "completed",
        result={"metrics": [], "recommendation": {"recommended_strategy": "bm25"}},
        honor_cancellation=True,
    )
    finished = store.get_run(running_id)
    assert finished["status"] == "cancelled"
    assert finished["result"] == {"metrics": [], "cancelled": True}


def test_store_recovers_interrupted_runs_and_cancels_a_project_runs(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    pending_id = store.create_run(project.id, "index", {})
    running_id = store.create_run(project.id, "calibration", {})
    assert store.start_run(running_id) is True

    assert store.request_project_cancellation(project.id) == [pending_id, running_id]
    assert store.get_run(pending_id)["status"] == "cancel_requested"
    assert store.get_run(running_id)["status"] == "cancel_requested"
    assert store.recover_interrupted_runs() == [pending_id, running_id]
    assert store.get_run(pending_id)["status"] == "cancelled"
    assert store.get_run(running_id)["status"] == "cancelled"


def test_store_pauses_and_archives_resumable_calibration_experiments(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Test", corpus)
    experiment_id = store.create_run(
        project.id,
        "calibration_experiment",
        {"profile": "balanced"},
    )
    assert store.start_run(experiment_id) is True

    assert store.recover_interrupted_runs() == [experiment_id]
    assert store.get_run(experiment_id)["status"] == "paused"

    evidence = {"report": {"executive_recommendation": "Use lexical"}}
    store.update_run(experiment_id, "completed", result=evidence)
    store.delete_project(project.id)

    with store.connect() as connection:
        archived = connection.execute(
            "SELECT kind, result_json FROM calibration_history WHERE id = ?",
            (experiment_id,),
        ).fetchone()
    assert archived is not None
    assert archived["kind"] == "calibration_experiment"
    assert json.loads(archived["result_json"]) == evidence


def test_store_migrates_old_runs_and_persists_progress_snapshot(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    state = tmp_path / "state"
    state.mkdir()
    now = datetime.now(UTC).isoformat()
    with sqlite3.connect(state / "calibrator.sqlite") as connection:
        connection.executescript(
            """
            CREATE TABLE projects (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, corpus_path TEXT NOT NULL,
                created_at TEXT NOT NULL, index_revision TEXT
            );
            CREATE TABLE runs (
                id TEXT PRIMARY KEY, project_id TEXT NOT NULL, kind TEXT NOT NULL,
                status TEXT NOT NULL, config_json TEXT NOT NULL, result_json TEXT,
                error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            """
        )
        connection.execute(
            "INSERT INTO projects VALUES(?,?,?,?,?)",
            ("project", "Project", str(corpus), now, "index-rev"),
        )
        connection.execute(
            "INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?)",
            ("run_old", "project", "calibration", "running", "{}", None, None, now, now),
        )

    store = ProjectStore(state)
    migrated_project = store.get_project("project")
    assert migrated_project.source_kind == "parquet"
    assert migrated_project.benchmark_status == "ready"
    old_run = store.get_run("run_old")
    assert old_run["progress"] == {
        "strategy_id": None,
        "stage_id": None,
        "completed_queries": 0,
        "total_queries": 0,
        "completed_steps": 0,
        "total_steps": 0,
    }
    assert old_run["pipeline_snapshot"] is None

    snapshot = pipeline_snapshot("hybrid_rrf", "corpus-rev")
    store.update_run_progress(
        "run_old",
        RunProgress(
            strategy_id="hybrid_rrf",
            stage_id="rrf",
            completed_queries=3,
            total_queries=5,
        ),
        snapshot,
    )
    updated = store.get_run("run_old")
    assert updated["progress"]["stage_id"] == "rrf"
    assert updated["progress"]["completed_queries"] == 3
    assert updated["pipeline_snapshot"]["corpus_revision"] == "corpus-rev"


def test_answer_evaluation_cache_round_trip_is_persistent_and_immutable(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    state = tmp_path / "state"
    store = ProjectStore(state)
    project = store.create_project("Test", corpus)
    expected = {"correctness": 0.75, "completeness": 0.5}

    store.put_answer_evaluation(
        "cache-key",
        project_id=project.id,
        corpus_revision="revision-1",
        query_id="query-1",
        answer_hash="answer-hash",
        judge_model="judge-model",
        rubric_version="rubric-v1",
        result=expected,
    )
    store.put_answer_evaluation(
        "cache-key",
        project_id=project.id,
        corpus_revision="revision-1",
        query_id="query-1",
        answer_hash="different-answer-hash",
        judge_model="judge-model",
        rubric_version="rubric-v1",
        result={"correctness": 0.0, "completeness": 0.0},
    )

    assert ProjectStore(state).get_answer_evaluation("cache-key") == expected
    assert store.get_answer_evaluation("missing") is None
