from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from rag_calibrator.experiment_models import ExperimentTrial, QueryObservation
from rag_calibrator.storage import ProjectStore


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _object(value: object) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        payload = value.model_dump(mode="json")  # type: ignore[union-attr]
    elif isinstance(value, Mapping):
        payload = dict(value)
    else:
        raise TypeError("Campaign values must be mappings or Pydantic models")
    if not isinstance(payload, dict):
        raise TypeError("Campaign values must serialize to a JSON object")
    return payload


def _json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        default=_json_default,
    )


def _json_default(value: object) -> object:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")  # type: ignore[union-attr]
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _required_id(payload: Mapping[str, Any], name: str) -> str:
    value = str(payload.get(name, "")).strip()
    if not value:
        raise ValueError(f"{name} is required")
    return value


def _validate_experiment(payload: Mapping[str, Any], experiment_id: str) -> None:
    payload_id = payload.get("experiment_id")
    if payload_id is not None and payload_id != experiment_id:
        raise ValueError("Payload experiment_id does not match its campaign")


class ExperimentStore:
    """Focused campaign persistence layered on the existing project database."""

    def __init__(self, project_store: ProjectStore) -> None:
        self.project_store = project_store
        self._initialize()

    def _initialize(self) -> None:
        with self.project_store.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS campaign_trials (
                    experiment_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                    trial_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, trial_id)
                );
                CREATE TABLE IF NOT EXISTS campaign_observations (
                    experiment_id TEXT NOT NULL,
                    trial_id TEXT NOT NULL,
                    query_id TEXT NOT NULL,
                    repetition INTEGER NOT NULL CHECK (repetition >= 0),
                    split TEXT,
                    question_type TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, trial_id, query_id, repetition),
                    FOREIGN KEY (experiment_id, trial_id)
                        REFERENCES campaign_trials(experiment_id, trial_id)
                        ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS campaign_events (
                    experiment_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                    event_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (experiment_id, event_id)
                );
                CREATE INDEX IF NOT EXISTS idx_campaign_trials_candidate
                    ON campaign_trials(experiment_id, candidate_id);
                """
            )

    def upsert_trial(
        self,
        experiment_id: str,
        trial: ExperimentTrial | Mapping[str, Any] | None = None,
        **values: Any,
    ) -> dict[str, Any]:
        payload = _object(trial) if trial is not None else {}
        payload.update(values)
        _validate_experiment(payload, experiment_id)
        trial_id = _required_id(payload, "trial_id")
        candidate_id = _required_id(payload, "candidate_id")
        strategy_id = _required_id(payload, "strategy_id")
        status = str(payload.get("status", "pending")).strip() or "pending"
        payload.update(
            trial_id=trial_id,
            candidate_id=candidate_id,
            strategy_id=strategy_id,
            status=status,
        )
        now = _now()
        with self.project_store.connect() as connection:
            connection.execute(
                """INSERT INTO campaign_trials(
                       experiment_id, trial_id, candidate_id, strategy_id, status,
                       payload_json, created_at, updated_at
                   ) VALUES(?,?,?,?,?,?,?,?)
                   ON CONFLICT(experiment_id, trial_id) DO UPDATE SET
                       candidate_id = excluded.candidate_id,
                       strategy_id = excluded.strategy_id,
                       status = excluded.status,
                       payload_json = excluded.payload_json,
                       updated_at = excluded.updated_at""",
                (
                    experiment_id,
                    trial_id,
                    candidate_id,
                    strategy_id,
                    status,
                    _json(payload),
                    now,
                    now,
                ),
            )
        return self.get_trial(experiment_id, trial_id)  # type: ignore[return-value]

    def update_trial(
        self,
        experiment_id: str,
        trial_id: str,
        *,
        status: str | None = None,
        result: Mapping[str, Any] | None = None,
        **changes: Any,
    ) -> dict[str, Any]:
        current = self.get_trial(experiment_id, trial_id)
        if current is None:
            raise KeyError(f"Unknown trial: {trial_id}")
        if "trial_id" in changes and changes["trial_id"] != trial_id:
            raise ValueError("trial_id cannot be changed")
        current.update(changes)
        if status is not None:
            current["status"] = status
        if result is not None:
            current["result"] = dict(result)
        return self.upsert_trial(experiment_id, current)

    def get_trial(self, experiment_id: str, trial_id: str) -> dict[str, Any] | None:
        with self.project_store.connect() as connection:
            row = connection.execute(
                """SELECT payload_json FROM campaign_trials
                   WHERE experiment_id = ? AND trial_id = ?""",
                (experiment_id, trial_id),
            ).fetchone()
        return json.loads(row["payload_json"]) if row is not None else None

    def list_trials(
        self,
        experiment_id: str,
        *,
        strategy_id: str | None = None,
        status: str | None = None,
        order_by_activity: bool = False,
    ) -> list[dict[str, Any]]:
        clauses = ["experiment_id = ?"]
        parameters: list[object] = [experiment_id]
        if strategy_id is not None:
            clauses.append("strategy_id = ?")
            parameters.append(strategy_id)
        if status is not None:
            clauses.append("status = ?")
            parameters.append(status)
        query = (
            "SELECT payload_json FROM campaign_trials WHERE "
            + " AND ".join(clauses)
            + (
                " ORDER BY updated_at, created_at, trial_id"
                if order_by_activity
                else " ORDER BY created_at, trial_id"
            )
        )
        with self.project_store.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def list_candidate_trials(
        self, experiment_id: str, *, strategy_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Return each candidate's first trial in stable SQLite insertion order."""
        query = (
            "SELECT rowid AS first_trial_sequence, payload_json "
            "FROM campaign_trials WHERE experiment_id = ?"
        )
        parameters: list[object] = [experiment_id]
        if strategy_id is not None:
            query += " AND strategy_id = ?"
            parameters.append(strategy_id)
        query += " ORDER BY rowid"
        with self.project_store.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        output: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in rows:
            payload = json.loads(row["payload_json"])
            identifier = str(payload.get("candidate_id", ""))
            if not identifier or identifier in seen:
                continue
            seen.add(identifier)
            output.append(
                {**payload, "first_trial_sequence": int(row["first_trial_sequence"])}
            )
        return output

    def put_observation(
        self,
        experiment_id: str,
        observation: QueryObservation | Mapping[str, Any] | None = None,
        **values: Any,
    ) -> dict[str, Any]:
        payload = _object(observation) if observation is not None else {}
        payload.update(values)
        _validate_experiment(payload, experiment_id)
        trial_id = _required_id(payload, "trial_id")
        query_id = _required_id(payload, "query_id")
        repetition = int(payload.get("repetition", 0))
        if repetition < 0:
            raise ValueError("repetition must be non-negative")
        payload.update(trial_id=trial_id, query_id=query_id, repetition=repetition)
        now = _now()
        with self.project_store.connect() as connection:
            connection.execute(
                """INSERT INTO campaign_observations(
                       experiment_id, trial_id, query_id, repetition, split,
                       question_type, payload_json, created_at, updated_at
                   ) VALUES(?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(experiment_id, trial_id, query_id, repetition) DO UPDATE SET
                       split = excluded.split,
                       question_type = excluded.question_type,
                       payload_json = excluded.payload_json,
                       updated_at = excluded.updated_at""",
                (
                    experiment_id,
                    trial_id,
                    query_id,
                    repetition,
                    payload.get("split"),
                    payload.get("question_type"),
                    _json(payload),
                    now,
                    now,
                ),
            )
        return self._get_observation(experiment_id, trial_id, query_id, repetition)

    def _get_observation(
        self, experiment_id: str, trial_id: str, query_id: str, repetition: int
    ) -> dict[str, Any]:
        with self.project_store.connect() as connection:
            row = connection.execute(
                """SELECT payload_json FROM campaign_observations
                   WHERE experiment_id = ? AND trial_id = ?
                     AND query_id = ? AND repetition = ?""",
                (experiment_id, trial_id, query_id, repetition),
            ).fetchone()
        if row is None:  # pragma: no cover - protected by the preceding upsert
            raise RuntimeError("Observation was not persisted")
        return json.loads(row["payload_json"])

    def list_observations(
        self,
        experiment_id: str,
        *,
        trial_id: str | None = None,
        candidate_id: str | None = None,
        query_id: str | None = None,
        split: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["observation.experiment_id = ?"]
        parameters: list[object] = [experiment_id]
        for column, value in (
            ("trial_id", trial_id),
            ("query_id", query_id),
            ("split", split),
        ):
            if value is not None:
                clauses.append(f"observation.{column} = ?")
                parameters.append(value)
        if candidate_id is not None:
            clauses.append("trial.candidate_id = ?")
            parameters.append(candidate_id)
        query = (
            "SELECT observation.payload_json FROM campaign_observations AS observation "
            "JOIN campaign_trials AS trial "
            "ON trial.experiment_id = observation.experiment_id "
            "AND trial.trial_id = observation.trial_id WHERE "
            + " AND ".join(clauses)
            + " ORDER BY observation.trial_id, observation.query_id, "
            "observation.repetition"
        )
        with self.project_store.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def observation_counts_by_trial(self, experiment_id: str) -> dict[str, int]:
        with self.project_store.connect() as connection:
            rows = connection.execute(
                """SELECT trial_id, COUNT(*) AS observation_count
                   FROM campaign_observations
                   WHERE experiment_id = ?
                   GROUP BY trial_id""",
                (experiment_id,),
            ).fetchall()
        return {
            str(row["trial_id"]): int(row["observation_count"])
            for row in rows
        }

    def append_event(
        self,
        experiment_id: str,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        event_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        event_type = event_type.strip()
        if not event_type:
            raise ValueError("event_type is required")
        details = dict(payload or {})
        if event_id is None:
            identity = _json(
                {
                    "experiment_id": experiment_id,
                    "event_type": event_type,
                    "payload": details,
                }
            )
            event_id = "evt_" + hashlib.sha256(identity.encode()).hexdigest()[:24]
        timestamp = created_at or _now()
        event = {
            "event_id": event_id,
            "experiment_id": experiment_id,
            "event_type": event_type,
            "payload": details,
            "created_at": timestamp,
        }
        with self.project_store.connect() as connection:
            connection.execute(
                """INSERT INTO campaign_events(
                       experiment_id, event_id, event_type, payload_json, created_at
                   ) VALUES(?,?,?,?,?)
                   ON CONFLICT(experiment_id, event_id) DO NOTHING""",
                (experiment_id, event_id, event_type, _json(event), timestamp),
            )
            row = connection.execute(
                """SELECT payload_json FROM campaign_events
                   WHERE experiment_id = ? AND event_id = ?""",
                (experiment_id, event_id),
            ).fetchone()
        if row is None:  # pragma: no cover - protected by the preceding insert
            raise RuntimeError("Event was not persisted")
        return json.loads(row["payload_json"])

    def list_events(
        self, experiment_id: str, *, event_type: str | None = None
    ) -> list[dict[str, Any]]:
        query = "SELECT payload_json FROM campaign_events WHERE experiment_id = ?"
        parameters: list[object] = [experiment_id]
        if event_type is not None:
            query += " AND event_type = ?"
            parameters.append(event_type)
        query += " ORDER BY created_at, event_id"
        with self.project_store.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def delete_events(self, experiment_id: str, *, event_types: Sequence[str]) -> int:
        types = tuple(dict.fromkeys(event_type for event_type in event_types if event_type))
        if not types:
            return 0
        placeholders = ", ".join("?" for _ in types)
        with self.project_store.connect() as connection:
            deleted = connection.execute(
                "DELETE FROM campaign_events "
                f"WHERE experiment_id = ? AND event_type IN ({placeholders})",
                (experiment_id, *types),
            ).rowcount
        return max(0, deleted)

    def delete_campaign_data(self, experiment_id: str) -> dict[str, int]:
        with self.project_store.connect() as connection:
            observations = connection.execute(
                "DELETE FROM campaign_observations WHERE experiment_id = ?",
                (experiment_id,),
            ).rowcount
            trials = connection.execute(
                "DELETE FROM campaign_trials WHERE experiment_id = ?", (experiment_id,)
            ).rowcount
            events = connection.execute(
                "DELETE FROM campaign_events WHERE experiment_id = ?", (experiment_id,)
            ).rowcount
        return {
            "trials": max(0, trials),
            "observations": max(0, observations),
            "events": max(0, events),
        }
