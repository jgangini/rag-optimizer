import json
from importlib import import_module
from pathlib import Path

import pytest

from rag_calibrator.storage import ProjectStore


@pytest.fixture
def importer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "scripts"))
    return import_module("import_defense_reports")


def test_publish_is_atomic_and_preserves_the_original_report(tmp_path, importer):
    store = ProjectStore(tmp_path)
    plan = {"project_id": "reference-corpus"}
    report = {"experiment_id": "original", "created_at": "2026-07-15", "inconclusive": True}
    entry = ("Original", plan, report, {})
    with store.connect() as db:
        importer.publish(db, [entry])
        db.execute("UPDATE calibration_history SET result_json="
                   "json_remove(result_json,'$.question_details')")
        db.commit()
        details = {"basic": {"strategies": ["dense_local"], "score": 0.88}}
        enriched = ("Original", plan, report, details)
        importer.publish(db, [enriched])
        importer.publish(db, [enriched])
        new = ("Comparison", plan, {**report, "experiment_id": "extension"}, {})
        conflict = ("Original", plan, {**report, "inconclusive": False}, {})
        with pytest.raises(ValueError, match="Archive ID conflict"):
            importer.publish(db, [new, conflict])
        rows = db.execute("SELECT result_json FROM calibration_history").fetchall()
        assert len(rows) == 1
        assert json.loads(rows[0][0])["report"] == report
        assert json.loads(rows[0][0])["question_details"] == details


def test_type_scores_preserve_ties_and_group_failures_without_raw_errors(importer):
    question = dict(query_id="q", question_type="basic", correctness=1)
    rows = {
        "a": [question], "b": [question],
        "c": [{**question, "error": "Agentic execution exceeded its token budget"}],
        "d": [{**question, "error": "token_budget"}],
        "e": [{**question, "error": "private error message"}],
    }
    strategies = dict(a="dense_local", b="lexical_bm25", c="agentic_dense",
                      d="agentic_dense", e="agentic_search")
    weights = importer.CalibrationWeights()
    summary, details = importer.by_type(rows, strategies, weights)
    assert summary["basic"]["query_count"] == 1
    assert summary["basic"]["failure_count"] == 3
    assert details["basic"] == {
        "score": 1, "strategies": ["dense_local", "lexical_bm25"],
        "failures": [
            {"strategy": "agentic_dense", "reason": "token_budget", "count": 2},
            {"strategy": "agentic_search", "reason": "unknown", "count": 1},
        ],
    }
    with pytest.raises(ValueError, match="Unmatched"):
        importer.by_type({**rows, "a": []}, strategies, weights)


def test_comparison_rejects_overlapping_pilot_and_duplicate_evaluations(
    tmp_path, monkeypatch, importer
):
    monkeypatch.setattr(importer, "EXT", tmp_path)
    protocol = {"order": list(range(490)), "pilot": list(range(10))}
    with pytest.raises(ValueError, match="pilot overlap"):
        importer.read_pairs(protocol, set())
    protocol["pilot"] = list(range(490, 500))
    row = {
        "query_id": 2,
        "question_type": "basic",
        "strategy_id": "agentic_dense",
        "pilot": False,
        "tfm": False,
        "status": "failed",
        "error": "token_budget",
        "quality": 0,
        "recall_at_10": 0,
        "ndcg_at_10": 0,
        "latency_ms": 2300,
        "external_context_chars": 20,
        "usage": {"input_tokens": 30000, "output_tokens": 900, "remote_calls": 10},
    }
    (tmp_path / "observations.jsonl").write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate pair"):
        importer.read_pairs(protocol, set())
