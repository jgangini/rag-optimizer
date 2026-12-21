from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from rag_calibrator.cli import build_parser, load_project_env, main
from rag_calibrator.providers import OpenAIAnswerer, OpenAIAnswerJudge


def test_project_env_loads_values_without_overriding_process_environment(
    tmp_path: Path, monkeypatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY='from-file'\nCOHERE_API_KEY=cohere-value\nINVALID KEY=nope\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "from-process")
    monkeypatch.delenv("COHERE_API_KEY", raising=False)

    load_project_env(env_file)

    assert os.environ["OPENAI_API_KEY"] == "from-process"
    assert os.environ["COHERE_API_KEY"] == "cohere-value"


def test_project_env_finds_the_repository_parent_from_backend_directory(
    tmp_path: Path, monkeypatch
) -> None:
    repository = tmp_path / "repository"
    backend = repository / "app" / "backend"
    backend.mkdir(parents=True)
    (repository / ".env").write_text("COHERE_API_KEY=from-parent\n", encoding="utf-8")
    monkeypatch.chdir(backend)
    monkeypatch.delenv("COHERE_API_KEY", raising=False)

    load_project_env()

    assert os.environ["COHERE_API_KEY"] == "from-parent"


def test_cli_serve_allows_explicit_development_reload() -> None:
    args = build_parser().parse_args(["serve", "--reload"])

    assert args.reload is True


def test_cli_reports_unknown_run_without_keyerror_quotes(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("RAG_CALIBRATOR_HOME", str(tmp_path / "state"))

    exit_code = main(["calibrate", "cancel", "--run", "run_missing"])

    assert exit_code == 2
    assert capsys.readouterr().err.strip() == "error: Unknown run: run_missing"


def test_cli_project_index_and_calibration_flow(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        OpenAIAnswerer,
        "answer",
        lambda self, question, hits: (
            f"The upload limit is 10 MiB. [{hits[0].doc_id}]",
            {
                "input_tokens": 8,
                "output_tokens": 4,
                "external_context_chars": 100,
                "remote_calls": 1,
            },
        ),
    )
    monkeypatch.setattr(
        OpenAIAnswerJudge,
        "evaluate",
        lambda self, **kwargs: {"correctness": 1.0, "completeness": 1.0},
    )
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    rows = {
        "corpus.jsonl": {
            "doc_id": "doc_1",
            "title": "Limits",
            "text": "The upload limit is 10 MiB.",
            "source_type": "test",
            "path": "limits.txt",
            "content_hash": "hash",
        },
        "queries.jsonl": {
            "query_id": "query_1",
            "text": "upload limit",
            "question_type": "fact",
        },
            "qrels.jsonl": {
                "query_id": "query_1",
                "doc_id": "doc_1",
                "relevance": 1,
            },
            "gold.jsonl": {
                "query_id": "query_1",
                "gold_answer": "The upload limit is 10 MiB.",
                "answer_facts": ["The upload limit is 10 MiB."],
            },
        }
    for filename, row in rows.items():
        (corpus / filename).write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setenv("RAG_CALIBRATOR_HOME", str(tmp_path / "state"))

    assert main(["project", "create", "--name", "Demo", "--corpus", str(corpus)]) == 0
    project = json.loads(capsys.readouterr().out)
    assert main(["index", "build", "--project", project["id"]]) == 0
    index_result = json.loads(capsys.readouterr().out)
    assert index_result["run_id"].startswith("run_")

    assert (
        main(
            [
                "calibrate",
                "run",
                "--project",
                project["id"],
                "--sample-size",
                "1",
                "--strategies",
                "lexical_bm25",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)

    assert result["metrics"][0]["strategy_id"] == "lexical_bm25"
    assert result["metrics"][0]["recall_at_10"] == 1.0


def test_cli_corpus_sample(tmp_path: Path, capsys) -> None:
    source = tmp_path / "canonical"
    source.mkdir()
    rows = {
        "corpus.jsonl": {"doc_id": "doc_1", "title": "One", "text": "Content"},
        "queries.jsonl": {
            "query_id": "query_1",
            "text": "Question",
            "question_type": "fact",
        },
        "qrels.jsonl": {"query_id": "query_1", "doc_id": "doc_1", "relevance": 1},
        "gold.jsonl": {"query_id": "query_1", "gold_answer": "Answer"},
    }
    for name, row in rows.items():
        (source / name).write_text(json.dumps(row) + "\n", encoding="utf-8")
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "sha256": {
                    name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                    for name in rows
                }
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "sample"

    exit_code = main(
        [
            "corpus",
            "sample",
            "--source",
            str(source),
            "--output",
            str(output),
            "--questions",
            "1",
            "--documents",
            "1",
            "--seed",
            "9",
        ]
    )

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert result["parameters"] == {"documents": 1, "questions": 1, "seed": 9}
    assert result["format"] == "parquet"
    assert (output / "corpus.parquet").is_file()
    assert (output / "manifest.json").is_file()


def test_cli_corpus_migrate_defaults_to_parquet(tmp_path: Path, capsys) -> None:
    source = tmp_path / "legacy"
    source.mkdir()
    rows = {
        "corpus.jsonl": {"doc_id": "doc_1", "title": "One", "text": "Content"},
        "queries.jsonl": {"query_id": "query_1", "text": "Question"},
        "qrels.jsonl": {"query_id": "query_1", "doc_id": "doc_1", "relevance": 1},
        "gold.jsonl": {"query_id": "query_1", "gold_answer": "Answer"},
    }
    for name, row in rows.items():
        (source / name).write_text(json.dumps(row) + "\n", encoding="utf-8")
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "sha256": {
                    name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                    for name in rows
                }
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "parquet"

    exit_code = main(
        ["corpus", "migrate", "--source", str(source), "--output", str(output)]
    )

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert result["schema_version"] == 2
    assert result["format"] == "parquet"
    assert (output / "corpus.parquet").is_file()
