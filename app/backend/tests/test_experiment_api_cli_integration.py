from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from rag_calibrator.api import create_app
from rag_calibrator.cli import build_parser, main
from rag_calibrator.experiment_service import ExperimentService
from rag_calibrator.models import CalibrationRequest
from rag_calibrator.providers import ProviderUnavailable
from rag_calibrator.storage import ProjectStore


def test_create_app_registers_experiment_service_and_routes(tmp_path: Path) -> None:
    app = create_app(tmp_path / "state")
    paths = set(app.openapi()["paths"])

    assert isinstance(app.state.experiments, ExperimentService)
    assert "/api/projects/{project_id}/calibration-experiments" in paths
    assert "/api/projects/{project_id}/calibration-experiments/context-analysis" in paths
    assert "/api/calibration-experiments/{experiment_id}/approve" in paths
    assert "/api/calibration-experiments/{experiment_id}/recommendations/apply" in paths
    assert "/api/calibration-experiments/{experiment_id}/observations" in paths
    assert "/api/calibration-experiments/{experiment_id}/report" in paths


def test_experiment_parser_exposes_profiles_and_lifecycle_commands() -> None:
    plan = build_parser().parse_args(
        [
            "experiment",
            "plan",
            "--project",
            "project_1",
            "--advisor-model",
            "gpt-5.5",
            "--profile",
            "exhaustive",
        ]
    )
    lifecycle = build_parser().parse_args(["experiment", "resume", "--run", "run_1"])

    assert plan.profile == "exhaustive"
    assert plan.advisor_model == "gpt-5.5"
    assert lifecycle.experiment_command == "resume"

    automatic = build_parser().parse_args(["experiment", "plan", "--project", "project_1"])
    assert automatic.profile is None


def test_experiment_cli_plan_reuses_saved_calibration(tmp_path: Path, monkeypatch, capsys) -> None:
    captured: dict[str, Any] = {}

    class FakeExperimentService:
        def __init__(self, *args: object) -> None:
            pass

        def plan(self, project_id: str, request: object) -> dict[str, str]:
            captured["project_id"] = project_id
            captured["request"] = request
            return {"id": "run_1", "status": "awaiting_approval"}

    monkeypatch.setenv("RAG_CALIBRATOR_SKIP_DOTENV", "1")
    monkeypatch.setenv("RAG_CALIBRATOR_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(
        ProjectStore,
        "get_calibration_config",
        lambda self, project_id: CalibrationRequest(
            strategies=["lexical_bm25"], sample_size=40, max_p95_ms=900
        ),
    )
    monkeypatch.setattr("rag_calibrator.cli.ExperimentService", FakeExperimentService)

    assert (
        main(
            [
                "experiment",
                "plan",
                "--project",
                "project_1",
                "--advisor-model",
                "gpt-5.5",
                "--profile",
                "moderate",
                "--sample-size",
                "25",
            ]
        )
        == 0
    )

    request = captured["request"]
    assert captured["project_id"] == "project_1"
    assert request.profile == "moderate"
    assert request.calibration.sample_size == 25
    assert request.calibration.max_p95_ms == 900
    assert json.loads(capsys.readouterr().out)["status"] == "awaiting_approval"


def test_experiment_cli_approve_executes_and_export_writes_report(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    calls: list[str] = []

    class FakeExperimentService:
        def __init__(self, *args: object) -> None:
            pass

        def get(self, run_id: str) -> dict[str, str]:
            calls.append("get")
            return {"id": run_id, "status": "awaiting_approval"}

        def approve(self, run_id: str, plan_hash: str | None) -> dict[str, str]:
            calls.append(f"approve:{plan_hash}")
            return {"id": run_id, "status": "pending"}

        def execute(self, run_id: str) -> dict[str, str]:
            calls.append("execute")
            return {"id": run_id, "status": "completed"}

        def render_report(self, run_id: str, format: str) -> tuple[str, str]:
            calls.append(f"export:{format}")
            return "# Report\n", "text/markdown"

    monkeypatch.setenv("RAG_CALIBRATOR_SKIP_DOTENV", "1")
    monkeypatch.setenv("RAG_CALIBRATOR_HOME", str(tmp_path / "state"))
    monkeypatch.setattr("rag_calibrator.cli.ExperimentService", FakeExperimentService)

    assert (
        main(
            [
                "experiment",
                "approve",
                "--run",
                "run_1",
                "--plan-hash",
                "hash_1",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "completed"

    output = tmp_path / "report.md"
    assert (
        main(
            [
                "experiment",
                "export",
                "--run",
                "run_1",
                "--format",
                "markdown",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert output.read_text(encoding="utf-8") == "# Report\n"
    assert calls == ["approve:hash_1", "execute", "export:markdown"]


def test_experiment_api_binds_approval_hash_and_dispatches_proposal_decision(
    tmp_path: Path,
) -> None:
    calls: list[object] = []

    class FakeExperiments:
        def approve(self, experiment_id: str, plan_hash: str) -> dict[str, str]:
            calls.append(("approve", experiment_id, plan_hash))
            return {"id": experiment_id, "status": "pending"}

        def decide_advisor_proposal(
            self, experiment_id: str, proposal_id: str, decision: str
        ) -> dict[str, object]:
            calls.append(("decision", experiment_id, proposal_id, decision))
            return {
                "experiment_id": experiment_id,
                "message": "queued",
                "proposal_id": proposal_id,
                "requires_approval": False,
            }

        def get(self, experiment_id: str) -> dict[str, str]:
            return {"id": experiment_id, "status": "pending"}

        def execute(self, experiment_id: str) -> None:
            calls.append(("execute", experiment_id))

    class FakeExecutor:
        def submit(self, function, experiment_id: str) -> None:
            calls.append(("submit", function.__name__, experiment_id))

    app = create_app(tmp_path / "state")
    app.state.experiments = FakeExperiments()
    app.state.job_executor = FakeExecutor()
    client = TestClient(app)

    assert client.post("/api/calibration-experiments/run_1/approve").status_code == 422
    approved = client.post(
        "/api/calibration-experiments/run_1/approve",
        json={"plan_hash": "hash_1"},
    )
    decided = client.post(
        "/api/calibration-experiments/run_1/advisor/messages",
        json={"proposal_id": "proposal_1", "decision": "approve"},
    )

    assert approved.status_code == 200
    assert decided.status_code == 200
    assert calls == [
        ("approve", "run_1", "hash_1"),
        ("submit", "execute", "run_1"),
        ("decision", "run_1", "proposal_1", "approve"),
        ("submit", "execute", "run_1"),
    ]


def test_experiment_api_rejects_advisor_messages_over_500_characters(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "state"))

    response = client.post(
        "/api/calibration-experiments/run_1/advisor/messages",
        json={"message": "x" * 501},
    )

    assert response.status_code == 422


def test_experiment_api_reports_catalog_failure_as_service_unavailable(tmp_path: Path) -> None:
    class OfflineExperiments:
        def analyze_use_case(self, project_id: str, payload: object) -> None:
            raise ProviderUnavailable("No se pudo consultar el catálogo de OpenAI.")

        plan = analyze_use_case

    app = create_app(tmp_path / "state")
    app.state.experiments = OfflineExperiments()
    client = TestClient(app)
    path = "/api/projects/project_1/calibration-experiments"
    payload = {"calibration": {}, "advisor_model": "gpt-5.4-mini"}
    for response in (
        client.post(path, json=payload),
        client.post(f"{path}/context-analysis", json={**payload, "description": "Prueba"}),
    ):
        assert response.status_code == 503
        assert response.json()["detail"] == "No se pudo consultar el catálogo de OpenAI."


def test_experiment_api_clears_advisor_messages(tmp_path: Path) -> None:
    calls: list[str] = []

    class FakeExperiments:
        def clear_advisor_messages(self, experiment_id: str) -> dict[str, int]:
            calls.append(experiment_id)
            return {"deleted": 3}

    app = create_app(tmp_path / "state")
    app.state.experiments = FakeExperiments()
    client = TestClient(app)

    response = client.delete("/api/calibration-experiments/run_1/advisor/messages")

    assert response.status_code == 200
    assert response.json() == {"deleted": 3}
    assert calls == ["run_1"]


def test_experiment_api_exports_only_requested_observations(tmp_path: Path) -> None:
    class FakeCampaignStore:
        def list_observations(self, experiment_id: str) -> list[dict[str, object]]:
            return [
                {
                    "experiment_id": experiment_id,
                    "trial_id": "trial_1",
                    "query_id": "query_1",
                    "repetition": 0,
                }
            ]

    class FakeExperiments:
        campaign_store = FakeCampaignStore()

        def get(self, experiment_id: str) -> dict[str, str]:
            return {"experiment_id": experiment_id}

    app = create_app(tmp_path / "state")
    app.state.experiments = FakeExperiments()
    client = TestClient(app)

    response = client.get("/api/calibration-experiments/run_1/observations")

    assert response.status_code == 200
    assert response.json() == [
        {
            "experiment_id": "run_1",
            "trial_id": "trial_1",
            "query_id": "query_1",
            "repetition": 0,
        }
    ]


def test_experiment_api_forwards_optional_advisor_report_ids(tmp_path: Path) -> None:
    calls: list[tuple[str, str, list[str] | None]] = []

    class FakeExperiments:
        def advise(
            self,
            experiment_id: str,
            message: str,
            *,
            report_ids: list[str] | None = None,
        ) -> dict[str, object]:
            calls.append((experiment_id, message, report_ids))
            return {"experiment_id": experiment_id, "message": "ok"}

    app = create_app(tmp_path / "state")
    app.state.experiments = FakeExperiments()
    client = TestClient(app)

    legacy = client.post(
        "/api/calibration-experiments/run_1/advisor/messages",
        json={"message": "Resume"},
    )
    compared = client.post(
        "/api/calibration-experiments/run_1/advisor/messages",
        json={"message": "Compara", "report_ids": ["run_1", "run_2", "run_3"]},
    )
    too_many = client.post(
        "/api/calibration-experiments/run_1/advisor/messages",
        json={"message": "Compara", "report_ids": ["run_1", "run_2", "run_3", "run_4"]},
    )
    duplicated = client.post(
        "/api/calibration-experiments/run_1/advisor/messages",
        json={"message": "Compara", "report_ids": ["run_1", "run_1"]},
    )
    empty = client.post(
        "/api/calibration-experiments/run_1/advisor/messages",
        json={"message": "Resume", "report_ids": []},
    )

    assert legacy.status_code == 200
    assert compared.status_code == 200
    assert too_many.status_code == 422
    assert duplicated.status_code == 422
    assert empty.status_code == 422
    assert calls == [
        ("run_1", "Resume", None),
        ("run_1", "Compara", ["run_1", "run_2", "run_3"]),
    ]


def test_experiment_context_analysis_and_recommendation_apply_bind_contracts(
    tmp_path: Path,
) -> None:
    calls: list[object] = []

    class FakeExperiments:
        def analyze_use_case(self, project_id: str, payload: object) -> dict[str, object]:
            calls.append(("context", project_id, payload))
            return {
                "context": {
                    "original_description": payload.description,
                    "normalized_summary": "Asistente regulatorio.",
                    "objectives": [],
                    "priority_question_types": [],
                    "suggestions": [],
                    "accepted_suggestion_ids": [],
                    "origin": "user",
                },
                "fallback": False,
            }

        def apply_recommendations(
            self, experiment_id: str, recommendation_ids: list[str]
        ) -> dict[str, object]:
            calls.append(("apply", experiment_id, recommendation_ids))
            return {
                "experiment_id": experiment_id,
                "calibration": {
                    "strategies": ["lexical_bm25"],
                    "sample_size": 30,
                },
                "applied_recommendation_ids": recommendation_ids,
            }

    app = create_app(tmp_path / "state")
    app.state.experiments = FakeExperiments()
    client = TestClient(app)
    calibration = CalibrationRequest(
        strategies=["lexical_bm25"],
        sample_size=30,
    ).model_dump(mode="json")

    analyzed = client.post(
        "/api/projects/project_1/calibration-experiments/context-analysis",
        json={
            "description": "Necesito respuestas regulatorias precisas.",
            "calibration": calibration,
            "advisor_model": "gpt-5.5",
        },
    )
    applied = client.post(
        "/api/calibration-experiments/run_1/recommendations/apply",
        json={"recommendation_ids": ["rec_1"]},
    )

    assert analyzed.status_code == 200
    assert analyzed.json()["context"]["origin"] == "user"
    assert applied.status_code == 200
    assert applied.json()["applied_recommendation_ids"] == ["rec_1"]
    assert calls[0][0:2] == ("context", "project_1")
    assert calls[1] == ("apply", "run_1", ["rec_1"])


def test_experiment_cli_applies_recommendations_without_executing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    calls: list[object] = []

    class FakeExperimentService:
        def __init__(self, *args: object) -> None:
            pass

        def apply_recommendations(
            self, run_id: str, recommendation_ids: list[str]
        ) -> dict[str, object]:
            calls.append((run_id, recommendation_ids))
            return {
                "experiment_id": run_id,
                "calibration": CalibrationRequest().model_dump(mode="json"),
                "applied_recommendation_ids": recommendation_ids,
            }

    monkeypatch.setenv("RAG_CALIBRATOR_SKIP_DOTENV", "1")
    monkeypatch.setenv("RAG_CALIBRATOR_HOME", str(tmp_path / "state"))
    monkeypatch.setattr("rag_calibrator.cli.ExperimentService", FakeExperimentService)

    assert (
        main(
            [
                "experiment",
                "apply",
                "--run",
                "run_1",
                "--recommendations",
                "rec_1,rec_2",
            ]
        )
        == 0
    )
    assert calls == [("run_1", ["rec_1", "rec_2"])]
    assert json.loads(capsys.readouterr().out)["applied_recommendation_ids"] == [
        "rec_1",
        "rec_2",
    ]
