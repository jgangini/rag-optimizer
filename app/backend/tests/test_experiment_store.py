from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from rag_calibrator.experiment_models import ExperimentTrial, QueryObservation
from rag_calibrator.experiment_store import ExperimentStore
from rag_calibrator.storage import ProjectStore


def _store(tmp_path: Path) -> tuple[ExperimentStore, str]:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text("", encoding="utf-8")
    projects = ProjectStore(tmp_path / "state")
    project = projects.create_project("Campaign", corpus)
    experiment_id = projects.create_run(project.id, "calibration_experiment", {})
    return ExperimentStore(projects), experiment_id


def test_store_creates_only_the_three_campaign_tables(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)

    with sqlite3.connect(store.project_store.db_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                """SELECT name FROM sqlite_master
                   WHERE type = 'table' AND name LIKE 'campaign_%'"""
            )
        }

    assert tables == {
        "campaign_trials",
        "campaign_observations",
        "campaign_events",
    }


def test_trials_are_upserted_updated_and_filtered_idempotently(tmp_path: Path) -> None:
    store, experiment_id = _store(tmp_path)
    baseline = {
        "trial_id": "trial-a",
        "candidate_id": "candidate-a",
        "strategy_id": "lexical_bm25",
        "status": "pending",
        "parameters": {"top_k": 10},
    }

    assert store.upsert_trial(experiment_id, baseline) == baseline
    assert store.upsert_trial(experiment_id, baseline) == baseline
    updated = store.update_trial(
        experiment_id,
        "trial-a",
        status="completed",
        result={"score": 0.75},
    )

    assert updated["status"] == "completed"
    assert updated["result"] == {"score": 0.75}
    assert store.get_trial(experiment_id, "missing") is None
    assert store.list_trials(experiment_id, strategy_id="lexical_bm25") == [updated]
    assert store.list_trials(experiment_id, status="pending") == []
    repeated = store.upsert_trial(
        experiment_id,
        {**baseline, "trial_id": "trial-a-validation", "status": "validating"},
    )
    assert repeated["candidate_id"] == "candidate-a"
    store.update_trial(experiment_id, "trial-a", status="running")
    assert [
        trial["trial_id"]
        for trial in store.list_trials(experiment_id, order_by_activity=True)
    ] == ["trial-a-validation", "trial-a"]
    store.upsert_trial(
        experiment_id,
        {
            **baseline,
            "trial_id": "trial-b",
            "candidate_id": "candidate-b",
            "status": "pending",
        },
    )
    first_candidates = store.list_candidate_trials(experiment_id)
    assert [item["candidate_id"] for item in first_candidates] == [
        "candidate-a",
        "candidate-b",
    ]
    assert first_candidates[0]["first_trial_sequence"] < first_candidates[1][
        "first_trial_sequence"
    ]
    with pytest.raises(KeyError, match="Unknown trial"):
        store.update_trial(experiment_id, "missing", status="failed")


def test_observation_identity_includes_repetition_and_put_is_idempotent(
    tmp_path: Path,
) -> None:
    store, experiment_id = _store(tmp_path)
    store.upsert_trial(
        experiment_id,
        trial_id="trial-a",
        candidate_id="candidate-a",
        strategy_id="lexical_bm25",
    )
    observation = {
        "trial_id": "trial-a",
        "query_id": "query-1",
        "repetition": 0,
        "split": "tuning",
        "question_type": "fact",
        "correctness": 0.5,
    }

    store.put_observation(experiment_id, observation)
    store.put_observation(experiment_id, {**observation, "correctness": 0.75})
    store.put_observation(experiment_id, {**observation, "repetition": 1})

    rows = store.list_observations(experiment_id, trial_id="trial-a")
    assert [(row["repetition"], row["correctness"]) for row in rows] == [
        (0, 0.75),
        (1, 0.5),
    ]
    assert store.list_observations(experiment_id, split="holdout") == []
    assert len(store.list_observations(experiment_id, candidate_id="candidate-a")) == 2
    assert store.observation_counts_by_trial(experiment_id) == {"trial-a": 2}
    with pytest.raises(ValueError, match="non-negative"):
        store.put_observation(experiment_id, {**observation, "repetition": -1})


def test_events_deduplicate_retries_and_delete_is_atomic(tmp_path: Path) -> None:
    store, experiment_id = _store(tmp_path)
    store.upsert_trial(
        experiment_id,
        trial_id="trial-a",
        candidate_id="candidate-a",
        strategy_id="lexical_bm25",
    )
    store.put_observation(
        experiment_id,
        trial_id="trial-a",
        query_id="query-1",
        repetition=0,
    )

    first = store.append_event(experiment_id, "trial_started", {"trial_id": "trial-a"})
    retried = store.append_event(
        experiment_id, "trial_started", {"trial_id": "trial-a"}
    )

    assert retried == first
    assert len(store.list_events(experiment_id, event_type="trial_started")) == 1
    assert store.delete_campaign_data(experiment_id) == {
        "trials": 1,
        "observations": 1,
        "events": 1,
    }
    assert store.delete_campaign_data(experiment_id) == {
        "trials": 0,
        "observations": 0,
        "events": 0,
    }


def test_delete_events_removes_only_the_requested_conversation_records(tmp_path: Path) -> None:
    store, experiment_id = _store(tmp_path)
    store.append_event(experiment_id, "advisor_message", {"message": "Pregunta"})
    store.append_event(experiment_id, "advisor_response", {"response": {"message": "Respuesta"}})
    store.append_event(experiment_id, "trial_completed", {"trial_id": "trial-a"})

    deleted = store.delete_events(
        experiment_id,
        event_types=("advisor_message", "advisor_response", "advisor_proposal_decided"),
    )

    assert deleted == 2
    assert [event["event_type"] for event in store.list_events(experiment_id)] == [
        "trial_completed"
    ]


def test_payload_json_is_compact(tmp_path: Path) -> None:
    store, experiment_id = _store(tmp_path)
    store.upsert_trial(
        experiment_id,
        trial_id="trial-a",
        candidate_id="candidate-a",
        strategy_id="lexical_bm25",
        parameters={"top_k": 10},
    )

    with store.project_store.connect() as connection:
        raw = connection.execute(
            "SELECT payload_json FROM campaign_trials WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()["payload_json"]

    assert ": " not in raw
    assert json.loads(raw)["parameters"] == {"top_k": 10}


def test_store_accepts_the_shared_trial_and_observation_contracts(tmp_path: Path) -> None:
    store, experiment_id = _store(tmp_path)
    trial = ExperimentTrial(
        experiment_id=experiment_id,
        trial_id="trial-contract",
        candidate_id="candidate-contract",
        strategy_id="lexical_bm25",
        parameters={"top_k": 5},
        query_ids=["query-1"],
    )
    observation = QueryObservation(
        experiment_id=experiment_id,
        trial_id=trial.trial_id,
        candidate_id=trial.candidate_id,
        strategy_id=trial.strategy_id,
        query_id="query-1",
        correctness=1,
    )

    persisted_trial = store.upsert_trial(experiment_id, trial)
    persisted_observation = store.put_observation(experiment_id, observation)

    assert persisted_trial["experiment_id"] == experiment_id
    assert persisted_observation["total_tokens"] == 0
    with pytest.raises(ValueError, match="does not match"):
        store.upsert_trial("another-experiment", trial)
