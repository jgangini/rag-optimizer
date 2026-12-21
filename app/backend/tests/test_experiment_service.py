from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rag_calibrator.experiment_math import candidate_id, canonicalize_candidate
from rag_calibrator.experiment_models import (
    ExperimentAdvisorResponse,
    ExperimentPlan,
    ExperimentRequest,
)
from rag_calibrator.experiment_service import (
    CANDIDATE_EXCLUSION_REASON,
    ExperimentService,
    _CampaignPaused,
)
from rag_calibrator.models import CalibrationRequest, StrategyRunConfig
from rag_calibrator.provider_settings import ProviderSettingsStore
from rag_calibrator.storage import ProjectStore


class FakeCalibration:
    def __init__(
        self,
        pause_after_first: bool = False,
        cancel_after_first: bool = False,
        fail_after_first: bool = False,
    ) -> None:
        self.answerer = SimpleNamespace(model_name="generator-test")
        self.judge = SimpleNamespace(model_name="judge-test", rubric_version="rubric-test")
        self.pause_after_first = pause_after_first
        self.cancel_after_first = cancel_after_first
        self.fail_after_first = fail_after_first
        self.remote_calls = 2
        self.quality_for = None
        self.store: ProjectStore | None = None
        self.experiment_id: str | None = None
        self.progress_snapshots: list[dict[str, object]] = []

    def run(
        self,
        _project_id: str,
        request: CalibrationRequest,
        should_cancel=None,
        *,
        query_ids: list[str],
        on_observation=None,
        **_kwargs: Any,
    ) -> dict[str, object]:
        config = request.strategy_configs[request.strategies[0]]
        for index, query_id in enumerate(query_ids):
            quality = (
                float(self.quality_for(request.strategies[0], query_id))
                if callable(self.quality_for)
                else 0.7
            )
            if should_cancel and should_cancel():
                return {"cancelled": True}
            if on_observation:
                on_observation(
                    {
                        "query_id": query_id,
                        "question_type": "comparison" if int(query_id[1:]) % 2 else "fact",
                        "retrieved_doc_ids": ["doc_1"],
                        "recall_at_10": quality,
                        "ndcg_at_10": quality,
                        "correctness": quality,
                        "completeness": quality,
                        "judge_rationale": "fixture",
                        "latency_ms": 100 + config.top_k,
                        "input_tokens": 10,
                        "output_tokens": 2,
                        "remote_calls": self.remote_calls,
                        "external_context_chars": 0,
                        "citations": [],
                        "tools_used": [],
                        "answer": "fixture",
                        "error": None,
                    }
                )
                if self.store is not None and self.experiment_id is not None:
                    progress = (self.store.get_run(self.experiment_id).get("result") or {}).get(
                        "progress", {}
                    )
                    self.progress_snapshots.append(json.loads(json.dumps(progress)))
            if index == 0 and self.fail_after_first:
                raise RuntimeError("fixture trial failure")
            if (
                index == 0
                and self.pause_after_first
                and self.store is not None
                and self.experiment_id is not None
            ):
                with self.store.connect() as connection:
                    connection.execute(
                        "UPDATE runs SET status = 'pause_requested' WHERE id = ?",
                        (self.experiment_id,),
                    )
            if (
                index == 0
                and self.cancel_after_first
                and self.store is not None
                and self.experiment_id is not None
            ):
                self.store.request_run_cancellation(self.experiment_id)
        return {"cancelled": False}


class FakeAdvisor:
    def __init__(self, _model_name: str, *, use_case_retry_limit: int = 1) -> None:
        assert 0 <= use_case_retry_limit <= 3
        pass

    def propose_candidate(self, **_kwargs: Any) -> None:
        return None

    def narrate_report(self, *, experiment_id: str, **_kwargs: Any) -> ExperimentAdvisorResponse:
        return ExperimentAdvisorResponse(
            experiment_id=experiment_id,
            message="Narrativa basada solo en la evidencia calculada.",
            fallback=True,
        )

    def chat(self, *, experiment_id: str, **_kwargs: Any) -> ExperimentAdvisorResponse:
        return ExperimentAdvisorResponse(
            experiment_id=experiment_id,
            message="Respuesta acotada al experimento.",
            fallback=True,
        )


class CapturingAdvisor(FakeAdvisor):
    def __init__(self, model_name: str) -> None:
        super().__init__(model_name)
        self.chat_calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        experiment_id: str,
        message: str,
        evidence: dict[str, Any],
        **_kwargs: Any,
    ) -> ExperimentAdvisorResponse:
        self.chat_calls.append({"message": message, "evidence": evidence})
        return ExperimentAdvisorResponse(
            experiment_id=experiment_id,
            message=f"Respuesta con memoria: {message}",
        )


class ProposalAdvisor(FakeAdvisor):
    def chat(
        self,
        *,
        experiment_id: str,
        message: str,
        known_trial_ids: set[str],
        **_kwargs: Any,
    ) -> ExperimentAdvisorResponse:
        top_k = 5 if "cinco" in message else 20
        return ExperimentAdvisorResponse(
            experiment_id=experiment_id,
            message="Propongo una revisión acotada.",
            referenced_trial_ids=sorted(known_trial_ids),
            proposal={
                "strategy_id": "lexical_bm25",
                "hypothesis": f"Comparar top_k={top_k} con la evidencia existente.",
                "parameters": {"top_k": top_k},
                "referenced_trial_ids": sorted(known_trial_ids),
            },
        )


class InvalidHybridAdvisor(FakeAdvisor):
    def propose_candidate(self, **_kwargs: Any) -> dict[str, object]:
        return {"parameters": {"candidate_k": 13}}


class RotatingCandidateAdvisor(FakeAdvisor):
    calls = 0

    def propose_candidate(
        self, *, known_candidates: list[dict[str, Any]], **_kwargs: Any
    ) -> dict[str, object] | None:
        type(self).calls += 1
        known_top_k = {
            int(candidate["parameters"]["top_k"])
            for candidate in known_candidates
        }
        top_k = next(
            (value for value in (5, 8, 13, 15, 20) if value not in known_top_k),
            None,
        )
        return {"parameters": {"top_k": top_k}} if top_k is not None else None


def _service(
    tmp_path: Path,
    query_count: int,
    *,
    pause_after_first: bool = False,
    cancel_after_first: bool = False,
    fail_after_first: bool = False,
) -> tuple[ExperimentService, ProjectStore, FakeCalibration, str]:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text(
        json.dumps(
            {
                "doc_id": "doc_1",
                "title": "Fixture",
                "text": "Evidence",
                "source_type": "fixture",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (corpus / "queries.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "query_id": f"q{index}",
                    "text": f"Question {index}",
                    "question_type": "comparison" if index % 2 else "fact",
                }
            )
            + "\n"
            for index in range(query_count)
        ),
        encoding="utf-8",
    )
    (corpus / "qrels.jsonl").write_text(
        "".join(
            json.dumps({"query_id": f"q{index}", "doc_id": "doc_1", "relevance": 1}) + "\n"
            for index in range(query_count)
        ),
        encoding="utf-8",
    )
    (corpus / "gold.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "query_id": f"q{index}",
                    "gold_answer": "Evidence",
                    "answer_facts": ["Evidence"],
                }
            )
            + "\n"
            for index in range(query_count)
        ),
        encoding="utf-8",
    )
    store = ProjectStore(tmp_path / "state")
    project = store.create_project("Experiment Fixture", corpus)
    store.set_index_revision(project.id, "fixture-index")
    calibration = FakeCalibration(
        pause_after_first=pause_after_first,
        cancel_after_first=cancel_after_first,
        fail_after_first=fail_after_first,
    )
    calibration.store = store
    service = ExperimentService(
        store,
        calibration,  # type: ignore[arg-type]
        ProviderSettingsStore(store.home),
        advisor_factory=FakeAdvisor,  # type: ignore[arg-type]
        model_lister=lambda: ["gpt-5.5"],
    )
    return service, store, calibration, project.id


def _request(query_count: int, *strategies: str) -> ExperimentRequest:
    return ExperimentRequest(
        calibration=CalibrationRequest(
            strategies=list(strategies) or ["lexical_bm25"],
            sample_size=query_count,
        ),
        advisor_model="gpt-5.5",
        seed=7,
    )


def test_baseline_campaign_freezes_plan_requires_hash_and_exports(
    tmp_path: Path,
) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 10)

    planned = service.plan(project_id, _request(10, "lexical_bm25"))

    assert planned["status"] == "awaiting_approval"
    assert planned["plan"]["mode"] == "baseline"
    assert planned["plan"]["question_ids"] == planned["plan"]["query_ids"]
    assert planned["plan"]["budget"]["max_questions"] == 10
    with pytest.raises(ValueError, match="plan hash"):
        service.approve(planned["id"])
    with pytest.raises(ValueError, match="does not match"):
        service.approve(planned["id"], "wrong")

    approved = service.approve(planned["id"], planned["plan"]["plan_hash"])
    completed = service.execute(approved["id"])

    assert completed["status"] == "completed"
    assert completed["report"]["inconclusive"] is True, completed["report"]["comparison"]
    assert completed["report"]["recommended_candidate_id"] is None
    assert len(completed["trials"]) == 1
    body, media_type = service.render_report(completed["id"], "markdown")
    assert "Mejor configuración por estrategia" in body
    assert media_type.startswith("text/markdown")


def test_progress_tracks_each_strategy_trial_and_question_in_plan_order(
    tmp_path: Path,
) -> None:
    service, store, calibration, project_id = _service(tmp_path, 10)
    planned = service.plan(
        project_id,
        _request(10, "lexical_bm25", "dense_local"),
    )
    experiment_id = planned["id"]
    max_trials = planned["progress"]["total_trials"]
    assert max_trials == 2
    calibration.experiment_id = experiment_id
    service.approve(experiment_id, planned["plan"]["plan_hash"])

    completed = service.execute(experiment_id)

    first = calibration.progress_snapshots[0]
    assert first["active_strategy_id"] == "lexical_bm25"
    assert first["active_trial_id"]
    assert first["completed_queries"] == 1
    assert first["total_queries"] == 10
    assert first["completed_query_evaluations"] == 1
    assert [item["strategy_id"] for item in first["strategy_progress"]] == [
        "lexical_bm25",
        "dense_local",
    ]
    dense_started = next(
        item
        for item in calibration.progress_snapshots
        if item["active_strategy_id"] == "dense_local"
    )
    lexical, dense = dense_started["strategy_progress"]
    assert lexical["status"] == "completed"
    assert lexical["is_final"] is True
    assert lexical["latest_trial"]["ordinal"] == 1
    assert dense["latest_trial"]["ordinal"] == 2
    assert dense["latest_trial"]["completed_queries"] == 1

    progress = completed["progress"]
    assert progress["active_strategy_id"] is None
    assert progress["active_trial_id"] is None
    assert progress["completed_query_evaluations"] == 20
    assert progress["max_query_evaluations"] == 20
    assert progress["completed_queries"] == 10
    assert progress["total_queries"] == 10
    assert progress["total_trials"] == max_trials
    assert all(item["is_final"] for item in progress["strategy_progress"])
    assert set(completed["report"]["scores_by_candidate"]) == set(
        completed["report"]["metrics_by_candidate"]
    )

    store.delete_project(project_id)
    archived = service.get(experiment_id)
    assert archived["archived"] is True
    assert archived["progress"] == progress


def test_adaptive_progress_marks_a_finished_strategy_as_nonfinal_stage(
    tmp_path: Path,
) -> None:
    service, _store, calibration, project_id = _service(tmp_path, 20)
    planned = service.plan(
        project_id,
        _request(20, "lexical_bm25", "dense_local"),
    )
    experiment_id = planned["id"]
    max_trials = planned["progress"]["total_trials"]
    assert max_trials == 8
    calibration.experiment_id = experiment_id
    service.approve(experiment_id, planned["plan"]["plan_hash"])

    completed = service.execute(experiment_id)

    dense_started = next(
        item
        for item in calibration.progress_snapshots
        if item["active_strategy_id"] == "dense_local"
    )
    lexical = dense_started["strategy_progress"][0]
    assert lexical["status"] == "completed"
    assert lexical["is_final"] is False
    assert all(
        snapshot["total_trials"] == max_trials
        for snapshot in calibration.progress_snapshots
    )
    assert completed["status"] == "completed"
    assert completed["progress"]["total_trials"] == max_trials
    assert all(item["is_final"] for item in completed["progress"]["strategy_progress"])


def test_progress_uses_latest_trial_activity_and_keeps_the_planned_maximum(
    tmp_path: Path,
) -> None:
    service, store, _calibration, project_id = _service(tmp_path, 20)
    planned = service.plan(project_id, _request(20, "lexical_bm25"))
    experiment_id = planned["id"]
    service.approve(experiment_id, planned["plan"]["plan_hash"])
    assert store.start_run(experiment_id) is True
    plan = service.get(experiment_id)["plan"]
    service._set_progress(
        experiment_id,
        "running",
        "exploration",
        "Ejecutando fixture",
    )
    service.campaign_store.upsert_trial(
        experiment_id,
        trial_id="trial-a",
        candidate_id="candidate-a",
        strategy_id="lexical_bm25",
        parameters={"top_k": 5},
        phase="exploration",
        query_ids=["q0"],
        status="pending",
    )
    service.campaign_store.upsert_trial(
        experiment_id,
        trial_id="trial-b",
        candidate_id="candidate-b",
        strategy_id="lexical_bm25",
        parameters={"top_k": 10},
        phase="exploration",
        query_ids=["q0"],
        status="completed",
    )
    service.campaign_store.update_trial(experiment_id, "trial-a", status="running")

    service._refresh_trial_progress(
        experiment_id,
        ExperimentPlan.model_validate(plan),
    )
    running = service.get(experiment_id)["progress"]

    assert running["active_trial_id"] == "trial-a"
    assert running["strategy_progress"][0]["latest_trial"]["trial_id"] == "trial-a"
    assert running["strategy_progress"][0]["latest_trial"]["ordinal"] == 1
    assert running["total_trials"] == planned["progress"]["total_trials"] == 4

    service.campaign_store.update_trial(experiment_id, "trial-a", status="completed")
    service._refresh_trial_progress(
        experiment_id,
        ExperimentPlan.model_validate(plan),
    )
    finished_stage = service.get(experiment_id)["progress"]
    assert finished_stage["strategy_progress"][0]["latest_trial"]["trial_id"] == "trial-a"
    assert finished_stage["total_trials"] == 4


def test_pause_resume_and_restart_recovery_keep_status_and_progress_in_sync(
    tmp_path: Path,
) -> None:
    service, store, _calibration, project_id = _service(tmp_path, 10)
    planned = service.plan(project_id, _request(10, "lexical_bm25"))
    experiment_id = planned["id"]
    service.approve(experiment_id, planned["plan"]["plan_hash"])
    assert store.start_run(experiment_id) is True
    service._set_progress(experiment_id, "running", "baseline", "Ejecutando fixture")

    pause_requested = service.pause(experiment_id)
    assert pause_requested["status"] == "pause_requested"
    assert pause_requested["progress"]["status"] == "pause_requested"
    with pytest.raises(_CampaignPaused):
        service._check_control(experiment_id)
    paused = service.get(experiment_id)
    assert paused["status"] == paused["progress"]["status"] == "paused"

    resumed = service.resume(experiment_id)
    assert resumed["status"] == resumed["progress"]["status"] == "pending"

    assert store.start_run(experiment_id) is True
    service._set_progress(experiment_id, "running", "baseline", "Ejecutando fixture")
    service.campaign_store.upsert_trial(
        experiment_id,
        trial_id="restart-trial",
        candidate_id="restart-candidate",
        strategy_id="lexical_bm25",
        parameters={"top_k": 10},
        phase="baseline",
        query_ids=["q0"],
        status="running",
    )
    service._refresh_trial_progress(
        experiment_id,
        ExperimentPlan.model_validate(planned["plan"]),
    )
    assert store.recover_interrupted_runs() == [experiment_id]

    recovered = service.get(experiment_id)
    assert recovered["status"] == recovered["progress"]["status"] == "paused"
    assert recovered["progress"]["active_strategy_id"] is None
    assert recovered["progress"]["active_trial_id"] is None
    recovered_strategy = recovered["progress"]["strategy_progress"][0]
    assert recovered_strategy["status"] == "pending"
    assert recovered_strategy["latest_trial"]["status"] == "pending"
    assert service.campaign_store.get_trial(
        experiment_id, "restart-trial"
    )["status"] == "pending"
    resumed_after_restart = service.resume(experiment_id)
    assert (
        resumed_after_restart["status"]
        == resumed_after_restart["progress"]["status"]
        == "pending"
    )


@pytest.mark.parametrize("control_status", ["pause_requested", "cancel_requested"])
def test_progress_cas_does_not_overwrite_a_concurrent_control_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    control_status: str,
) -> None:
    service, store, _calibration, project_id = _service(tmp_path, 10)
    planned = service.plan(project_id, _request(10, "lexical_bm25"))
    experiment_id = planned["id"]
    service.approve(experiment_id, planned["plan"]["plan_hash"])
    assert store.start_run(experiment_id) is True
    service._set_progress(experiment_id, "running", "baseline", "Ejecutando fixture")
    original_update = store.update_run
    injected = False

    def racing_update(run_id: str, status: str, **kwargs: Any) -> bool:
        nonlocal injected
        if not injected and kwargs.get("expected_status") == "running":
            injected = True
            current = store.get_run(run_id)
            assert original_update(run_id, control_status, result=current["result"])
        return original_update(run_id, status, **kwargs)

    monkeypatch.setattr(store, "update_run", racing_update)

    service._set_progress(
        experiment_id,
        "analyzing",
        "sensitivity",
        "No debe revertir el control",
    )

    protected = service.get(experiment_id)
    assert protected["status"] == control_status
    assert protected["progress"]["status"] == control_status


def test_cancelled_and_failed_trials_publish_terminal_strategy_progress(
    tmp_path: Path,
) -> None:
    cancelled_root = tmp_path / "cancelled"
    cancelled_root.mkdir()
    cancelled_service, _store, cancellation, project_id = _service(
        cancelled_root,
        10,
        cancel_after_first=True,
    )
    cancelled_plan = cancelled_service.plan(project_id, _request(10, "lexical_bm25"))
    cancellation.experiment_id = cancelled_plan["id"]
    cancelled_service.approve(
        cancelled_plan["id"], cancelled_plan["plan"]["plan_hash"]
    )

    cancelled = cancelled_service.execute(cancelled_plan["id"])

    assert cancelled["status"] == "cancelled"
    assert cancelled["progress"]["completed_query_evaluations"] == 1
    cancelled_strategy = cancelled["progress"]["strategy_progress"][0]
    assert cancelled_strategy["status"] == "cancelled"
    assert cancelled_strategy["is_final"] is True
    assert cancelled_strategy["latest_trial"]["status"] == "cancelled"

    failed_root = tmp_path / "failed"
    failed_root.mkdir()
    failed_service, _store, failure, project_id = _service(
        failed_root,
        10,
        fail_after_first=True,
    )
    failed_plan = failed_service.plan(project_id, _request(10, "lexical_bm25"))
    failure.experiment_id = failed_plan["id"]
    failed_service.approve(failed_plan["id"], failed_plan["plan"]["plan_hash"])

    failed = failed_service.execute(failed_plan["id"])

    assert failed["status"] == "incomplete"
    assert failed["progress"]["completed_query_evaluations"] == 1
    failed_strategy = failed["progress"]["strategy_progress"][0]
    assert failed_strategy["status"] == "failed"
    assert failed_strategy["is_final"] is True
    assert failed_strategy["latest_trial"]["error"] == "fixture trial failure"


def test_plan_uses_the_requested_question_count_independently_of_profile(
    tmp_path: Path,
) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 80)

    planned = service.plan(project_id, _request(75, "lexical_bm25"))

    assert len(planned["plan"]["question_ids"]) == 75
    assert planned["plan"]["budget"]["max_questions"] == 75
    assert planned["plan"]["optimization_policy"]["source"] == "auto"
    assert planned["plan"]["optimization_policy"]["max_candidates_per_strategy"] == 4


def test_plan_rejects_instead_of_silently_reducing_the_selected_questions(
    tmp_path: Path,
) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 5)

    with pytest.raises(ValueError, match="exceeds the available"):
        service.plan(project_id, _request(6, "lexical_bm25"))


def test_candidate_slots_survive_reconstruction_and_block_a_fifth_candidate(
    tmp_path: Path,
) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 30)
    service.advisor_factory = RotatingCandidateAdvisor  # type: ignore[assignment]
    RotatingCandidateAdvisor.calls = 0
    planned = service.plan(project_id, _request(30, "lexical_bm25"))
    experiment_id = planned["id"]
    plan = ExperimentPlan.model_validate(planned["plan"])
    request = ExperimentRequest.model_validate(planned["config"])

    groups = service._candidate_groups(experiment_id, plan, request)
    assert len(groups["lexical_bm25"]) == 2
    service._add_refined_candidate(
        experiment_id,
        plan,
        request,
        "lexical_bm25",
        groups["lexical_bm25"],
        [],
    )
    groups = service._candidate_groups(experiment_id, plan, request)
    assert len(groups["lexical_bm25"]) == 3
    service._add_refined_candidate(
        experiment_id,
        plan,
        request,
        "lexical_bm25",
        groups["lexical_bm25"],
        [],
    )
    groups = service._candidate_groups(experiment_id, plan, request)
    identifiers = [item.candidate_id for item in groups["lexical_bm25"]]
    assert len(identifiers) == len(set(identifiers)) == 4
    calls_at_limit = RotatingCandidateAdvisor.calls

    service._add_refined_candidate(
        experiment_id,
        plan,
        request,
        "lexical_bm25",
        groups["lexical_bm25"],
        [],
    )
    reconstructed = service._candidate_groups(experiment_id, plan, request)
    budget = service.get(experiment_id)["result"]["candidate_budget"]

    assert [item.candidate_id for item in reconstructed["lexical_bm25"]] == identifiers
    assert [entry["slot"] for entry in budget["strategies"]["lexical_bm25"]["eligible"]] == [
        1,
        2,
        3,
        4,
    ]
    assert RotatingCandidateAdvisor.calls == calls_at_limit
    assert not service.campaign_store.list_observations(experiment_id, split="holdout")


def test_fifth_persisted_candidate_is_excluded_from_selection_but_kept_as_evidence(
    tmp_path: Path,
) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 20)
    legacy_balanced_request = _request(20, "lexical_bm25").model_copy(
        update={"profile": "balanced"}
    )
    planned = service.plan(project_id, legacy_balanced_request)
    experiment_id = planned["id"]
    plan = ExperimentPlan.model_validate(planned["plan"])
    request = ExperimentRequest.model_validate(planned["config"])
    candidate_ids: list[str] = []
    qualities = (0.4, 0.5, 0.6, 0.7, 1.0)
    for index, (top_k, quality) in enumerate(
        zip((10, 5, 8, 13, 15), qualities, strict=True)
    ):
        parameters = canonicalize_candidate("lexical_bm25", {"top_k": top_k})
        identifier = candidate_id("lexical_bm25", parameters)
        candidate_ids.append(identifier)
        trial_identifier = f"trial-candidate-budget-{index}"
        service.campaign_store.upsert_trial(
            experiment_id,
            {
                "trial_id": trial_identifier,
                "candidate_id": identifier,
                "strategy_id": "lexical_bm25",
                "parameters": parameters,
                "phase": "baseline" if index == 0 else "exploration",
                "rung_percent": 100,
                "repetition": 0,
                "query_ids": list(plan.tuning_query_ids),
                "status": "completed",
            },
        )
        for query_id in plan.tuning_query_ids:
            service.campaign_store.put_observation(
                experiment_id,
                {
                    "trial_id": trial_identifier,
                    "candidate_id": identifier,
                    "strategy_id": "lexical_bm25",
                    "query_id": query_id,
                    "repetition": 0,
                    "split": "tuning",
                    "question_type": "fact",
                    "correctness": quality,
                    "completeness": quality,
                    "recall_at_10": quality,
                    "ndcg_at_10": quality,
                    "latency_ms": 10,
                    "error": None,
                },
            )

    groups = service._candidate_groups(experiment_id, plan, request)
    budget = service.get(experiment_id)["result"]["candidate_budget"]
    eligible = budget["strategies"]["lexical_bm25"]["eligible"]
    excluded = budget["strategies"]["lexical_bm25"]["excluded"]
    tuning_metrics = service._complete_tuning_metrics(experiment_id, plan)
    best = service._best_by_strategy(tuning_metrics, request.calibration)
    report = service._build_report(experiment_id, plan, request, tuning_metrics)

    assert [item.candidate_id for item in groups["lexical_bm25"]] == candidate_ids[:4]
    assert [entry["candidate_id"] for entry in eligible] == candidate_ids[:4]
    assert excluded == [
        {
            "candidate_id": candidate_ids[4],
            "parameters": {"top_k": 15},
            "source": "grid",
            "first_trial_sequence": excluded[0]["first_trial_sequence"],
            "reason": CANDIDATE_EXCLUSION_REASON,
        }
    ]
    assert len(
        service.campaign_store.list_observations(
            experiment_id, candidate_id=candidate_ids[4]
        )
    ) == len(plan.tuning_query_ids)
    assert set(report.metrics_by_candidate) == set(candidate_ids[:4])
    assert best["lexical_bm25"] == candidate_ids[3]
    assert report.recommended_candidate_id != candidate_ids[4]
    assert report.provenance["candidate_budget"]["excluded_candidates"][0][
        "candidate_id"
    ] == candidate_ids[4]
    assert report.evidence_packet["candidate_budget"] == report.provenance[
        "candidate_budget"
    ]


def test_report_infers_context_and_applies_a_tested_finalist_without_rerunning(
    tmp_path: Path,
) -> None:
    service, store, _calibration, project_id = _service(tmp_path, 20)
    planned = service.plan(project_id, _request(20, "lexical_bm25"))
    service.approve(planned["id"], planned["plan"]["plan_hash"])
    completed = service.execute(planned["id"])

    report = completed["report"]
    assert report["use_case_context"]["origin"] == "inferred"
    assert "no representa un requisito" in report["use_case_context"]["normalized_summary"]
    assert "comparison" in report["use_case_context"]["normalized_summary"]
    assert "fact" in report["use_case_context"]["objectives"][0]
    assert report["stop_reason"]
    assert report["parameter_recommendations"]
    recommendation = report["parameter_recommendations"][0]
    strategy_report = report["best_configurations"]["lexical_bm25"]
    assert strategy_report["baseline"]["parameters"] == {"top_k": 10}
    assert strategy_report["finalist"]["parameters"] == recommendation[
        "proposed_parameters"
    ]
    assert strategy_report["robust_range"]
    report_before = json.loads(json.dumps(report))
    trial_ids_before = [item["trial_id"] for item in completed["trials"]]

    applied = service.apply_recommendations(
        completed["id"], [recommendation["recommendation_id"]]
    )

    assert applied.calibration.strategy_configs["lexical_bm25"].top_k == recommendation[
        "proposed_parameters"
    ]["top_k"]
    assert store.get_calibration_config(project_id) == applied.calibration
    refreshed = service.get(completed["id"])
    assert refreshed["report"] == report_before
    assert [item["trial_id"] for item in refreshed["trials"]] == trial_ids_before


def test_invalid_partial_hybrid_advisor_candidate_falls_back_without_aborting(
    tmp_path: Path,
) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 20)
    service.advisor_factory = InvalidHybridAdvisor  # type: ignore[assignment]
    request = ExperimentRequest(
        calibration=CalibrationRequest(
            strategies=["hybrid_rrf"],
            sample_size=20,
            strategy_configs={
                "hybrid_rrf": StrategyRunConfig(top_k=20, candidate_k=25)
            },
        ),
        advisor_model="gpt-5.5",
        seed=7,
    )

    planned = service.plan(project_id, request)
    assert planned["plan"]["budget"]["max_query_evaluations"] == 45
    service.approve(planned["id"], planned["plan"]["plan_hash"])
    completed = service.execute(planned["id"])

    assert completed["status"] == "completed"
    assert all(
        trial["parameters"]["candidate_k"] >= trial["parameters"]["top_k"]
        for trial in completed["trials"]
    )
    assert all(trial["parameters"]["candidate_k"] != 13 for trial in completed["trials"])


def test_statistical_campaign_keeps_holdout_hidden_and_reports_uncertainty(
    tmp_path: Path,
) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 30)
    planned = service.plan(
        project_id,
        _request(30, "lexical_bm25", "dense_local", "hybrid_rrf"),
    )
    experiment_id = planned["id"]
    assert planned["plan"]["mode"] == "statistical"
    assert not service.campaign_store.list_observations(experiment_id, split="holdout")

    service.approve(experiment_id, planned["plan"]["plan_hash"])
    completed = service.execute(experiment_id)

    holdout = service.campaign_store.list_observations(experiment_id, split="holdout")
    frozen = completed["result"]["finalist_candidate_ids"]
    candidate_budget = completed["result"]["candidate_budget"]
    validation_trials = [
        trial for trial in completed["trials"] if trial["phase"] == "validation"
    ]
    assert len(frozen) == 2
    assert len(set(frozen)) == 2
    assert len(holdout) == 2 * 2 * 8
    assert len(validation_trials) == 2 * 2
    assert {trial["candidate_id"] for trial in validation_trials} == set(frozen)
    assert candidate_budget["max_candidates_per_strategy"] == 4
    assert all(
        len(strategy["eligible"]) <= 4
        for strategy in candidate_budget["strategies"].values()
    )
    assert completed["report"]["provenance"]["candidate_budget"] == candidate_budget
    assert completed["report"]["evidence_packet"]["candidate_budget"] == candidate_budget
    assert all(len(trial["query_ids"]) == 8 for trial in validation_trials)
    assert completed["report"]["comparison"]["ordered_finalist_candidate_ids"] == frozen
    assert completed["report"]["comparison"]["orientation"] == "s1_minus_s2"
    assert len(completed["report"]["comparison"]["holdout_metrics_by_candidate"]) == 2
    assert completed["report"]["comparison"]["paired_queries"] > 0
    assert completed["report"]["inconclusive"] is True, completed["report"]["comparison"]
    assert completed["report"]["recommended_candidate_id"] is None
    assert len(completed["report"]["best_by_strategy"]) == 3
    assert len(completed["report"]["best_configurations"]) == 3
    assert len(completed["report"]["metrics_by_candidate"]) == 3
    assert sum(
        summary["validated_finalist"]
        for summary in completed["report"]["best_configurations"].values()
    ) == 2
    assert any(trial["phase"] == "retrieval" for trial in completed["trials"])


def test_holdout_cannot_reverse_the_two_finalists_frozen_from_tuning(
    tmp_path: Path,
) -> None:
    service, _store, calibration, project_id = _service(tmp_path, 30)
    planned = service.plan(
        project_id,
        _request(30, "lexical_bm25", "hybrid_rrf"),
    )
    holdout_ids = set(planned["plan"]["holdout_query_ids"])
    calibration.quality_for = lambda strategy_id, query_id: (
        (0.0 if strategy_id == "lexical_bm25" else 1.0)
        if query_id in holdout_ids
        else (1.0 if strategy_id == "lexical_bm25" else 0.0)
    )
    service.approve(planned["id"], planned["plan"]["plan_hash"])

    completed = service.execute(planned["id"])

    frozen = completed["result"]["finalist_selection"]
    comparison = completed["report"]["comparison"]
    assert frozen["strategy_ids"] == ["lexical_bm25", "hybrid_rrf"]
    assert comparison["ordered_finalist_candidate_ids"] == frozen["candidate_ids"]
    assert comparison["candidate_id"] == frozen["candidate_ids"][0]
    assert comparison["alternative_candidate_id"] == frozen["candidate_ids"][1]
    assert comparison["paired_quality_delta"] < 0
    assert comparison["ci95"][1] < 0
    assert completed["report"]["inconclusive"] is True
    assert completed["report"]["recommended_candidate_id"] is None
    assert "no se invierte" in completed["report"]["executive_recommendation"]
    assert all(
        summary["selection_split"] == "tuning"
        for summary in completed["report"]["by_question_type"].values()
    )


def test_resume_reuses_the_finalist_order_persisted_before_holdout(tmp_path: Path) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 30)
    planned = service.plan(
        project_id,
        _request(30, "lexical_bm25", "hybrid_rrf"),
    )
    experiment_id = planned["id"]
    service.approve(experiment_id, planned["plan"]["plan_hash"])
    original_validate = service._validate

    def pause_after_freeze(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        result = service.store.get_run(experiment_id)["result"]
        assert len(result["finalist_candidate_ids"]) == 2
        service._update_result(experiment_id, status="paused")
        raise _CampaignPaused

    service._validate = pause_after_freeze  # type: ignore[method-assign]
    paused = service.execute(experiment_id)
    frozen = list(paused["result"]["finalist_candidate_ids"])

    assert paused["status"] == "paused"
    assert not service.campaign_store.list_observations(experiment_id, split="holdout")

    service._validate = original_validate  # type: ignore[method-assign]

    def fail_if_reselected(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("resume must reuse the frozen finalists")

    service._tuning_finalist_selection = fail_if_reselected  # type: ignore[method-assign]
    service.resume(experiment_id)
    completed = service.execute(experiment_id)

    frozen_events = [
        event
        for event in completed["events"]
        if event["event_type"] == "finalists_frozen"
    ]
    assert completed["status"] == "completed"
    assert completed["result"]["finalist_candidate_ids"] == frozen
    assert completed["report"]["comparison"]["ordered_finalist_candidate_ids"] == frozen
    assert len(frozen_events) == 1


def test_statistical_campaign_without_two_strategies_does_not_open_holdout(
    tmp_path: Path,
) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 30)
    planned = service.plan(project_id, _request(30, "lexical_bm25"))
    experiment_id = planned["id"]
    service.approve(experiment_id, planned["plan"]["plan_hash"])

    completed = service.execute(experiment_id)

    assert completed["status"] == "incomplete"
    assert completed["result"]["finalist_candidate_ids"]
    assert not service.campaign_store.list_observations(experiment_id, split="holdout")


def test_pause_and_resume_reuses_per_query_checkpoints(tmp_path: Path) -> None:
    service, _store, calibration, project_id = _service(tmp_path, 10, pause_after_first=True)
    planned = service.plan(project_id, _request(10, "lexical_bm25"))
    experiment_id = planned["id"]
    calibration.experiment_id = experiment_id
    service.approve(experiment_id, planned["plan"]["plan_hash"])

    paused = service.execute(experiment_id)

    assert paused["status"] == "paused"
    assert len(service.campaign_store.list_observations(experiment_id)) == 1
    assert paused["progress"]["active_strategy_id"] is None
    assert paused["progress"]["completed_query_evaluations"] == 1
    paused_strategy = paused["progress"]["strategy_progress"][0]
    assert paused_strategy["status"] == "pending"
    assert paused_strategy["latest_trial"]["completed_queries"] == 1
    assert paused_strategy["latest_trial"]["total_queries"] == 10
    calibration.pause_after_first = False
    service.resume(experiment_id)
    completed = service.execute(experiment_id)

    assert completed["status"] == "completed"
    assert len(service.campaign_store.list_observations(experiment_id)) == 10
    assert completed["progress"]["completed_query_evaluations"] == 10


def test_resume_retries_only_transient_quota_error_observation(tmp_path: Path) -> None:
    service, _store, calibration, project_id = _service(tmp_path, 10, pause_after_first=True)
    planned = service.plan(project_id, _request(10, "lexical_bm25"))
    experiment_id = planned["id"]
    calibration.experiment_id = experiment_id
    service.approve(experiment_id, planned["plan"]["plan_hash"])
    service.execute(experiment_id)

    failed = service.campaign_store.list_observations(experiment_id)[0]
    trial = service.campaign_store.list_trials(experiment_id)[0]
    permanent_id = next(
        str(query_id) for query_id in trial["query_ids"] if query_id != failed["query_id"]
    )
    service.campaign_store.put_observation(
        experiment_id, {**failed, "error": "429 insufficient_quota"}
    )
    service.campaign_store.put_observation(
        experiment_id,
        {**failed, "query_id": permanent_id, "error": "permanent provider failure"},
    )
    calibration.pause_after_first = False
    service.resume(experiment_id)
    completed = service.execute(experiment_id)

    observations = service.campaign_store.list_observations(experiment_id)
    assert completed["status"] == "completed"
    assert len(observations) == 10
    by_query = {str(observation["query_id"]): observation for observation in observations}
    assert by_query[str(failed["query_id"])]["error"] is None
    assert by_query[permanent_id]["error"] == "permanent provider failure"


def test_unavailable_advisor_model_blocks_planning_without_fallback(
    tmp_path: Path,
) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 10)
    service.model_lister = lambda: ["gpt-4.1"]

    with pytest.raises(ValueError, match="not available"):
        service.plan(project_id, _request(10, "lexical_bm25"))


def test_chat_proposal_decisions_persist_parameters_for_a_future_run(
    tmp_path: Path,
) -> None:
    service, store, _calibration, project_id = _service(tmp_path, 10)
    planned = service.plan(project_id, _request(10, "lexical_bm25"))
    experiment_id = planned["id"]
    service.approve(experiment_id, planned["plan"]["plan_hash"])
    service.execute(experiment_id)
    service.advisor_factory = ProposalAdvisor  # type: ignore[assignment]

    rejected_proposal = service.advise(experiment_id, "Propón cinco documentos")
    rejected = service.decide_advisor_proposal(
        experiment_id, rejected_proposal["proposal_id"], "reject"
    )
    assert rejected["proposal"]["status"] == "rejected"
    assert len(service.campaign_store.list_trials(experiment_id)) == 1

    finished = service.get(experiment_id)
    report_before = finished["report"]
    trial_ids_before = [item["trial_id"] for item in finished["trials"]]
    approved_proposal = service.advise(experiment_id, "Propón veinte documentos")
    approved = service.decide_advisor_proposal(
        experiment_id, approved_proposal["proposal_id"], "approve"
    )
    revised = service.get(experiment_id)

    assert approved["proposal"]["status"] == "applied"
    assert revised["status"] == "completed"
    assert [item["trial_id"] for item in revised["trials"]] == trial_ids_before
    assert revised["report"] == report_before
    assert store.get_calibration_config(project_id).strategy_configs["lexical_bm25"].top_k == 20


def test_report_chat_uses_persisted_history_and_comparable_report_evidence(
    tmp_path: Path,
) -> None:
    service, _store, _calibration, project_id = _service(tmp_path, 10)

    report_ids: list[str] = []
    for sample_size in (10, 10, 5):
        planned = service.plan(project_id, _request(sample_size, "lexical_bm25"))
        service.approve(planned["id"], planned["plan"]["plan_hash"])
        service.execute(planned["id"])
        report_ids.append(planned["id"])

    advisor = CapturingAdvisor("gpt-5.5")
    service.advisor_factory = lambda _model_name: advisor  # type: ignore[assignment]
    selected_id = report_ids[1]

    selected_report_ids = [selected_id, report_ids[0], report_ids[2]]
    service.advise(
        selected_id,
        "Compara este reporte con el anterior",
        report_ids=selected_report_ids,
    )
    service.advise(
        selected_id,
        "Compara este reporte con el anterior",
        report_ids=selected_report_ids,
    )
    service.advise(
        selected_id,
        "¿Y cuál tuvo menor latencia p95?",
        report_ids=selected_report_ids,
    )

    evidence = advisor.chat_calls[2]["evidence"]
    assert evidence["conversation_history"] == [
        {"role": "user", "message": "Compara este reporte con el anterior"},
        {
            "role": "assistant",
            "message": "Respuesta con memoria: Compara este reporte con el anterior",
        },
        {"role": "user", "message": "Compara este reporte con el anterior"},
        {
            "role": "assistant",
            "message": "Respuesta con memoria: Compara este reporte con el anterior",
        },
    ]
    comparable = {
        item["experiment_id"]: item for item in evidence["comparison_reports"]
    }
    assert comparable[report_ids[0]]["comparability"] == "strict"
    assert comparable[report_ids[0]]["comparability_limitations"] == []
    assert comparable[report_ids[2]]["comparability"] == "directional"
    assert "query_ids" in comparable[report_ids[2]]["comparability_limitations"]
    assert comparable[report_ids[0]]["metrics_by_candidate"]
    assert comparable[report_ids[0]]["report_label"]
    messages = service.get(selected_id)["advisor_messages"]
    assert [item["role"] for item in messages] == ["user", "assistant"] * 3
    assert [item["message"] for item in messages[:2]] == [
        "Compara este reporte con el anterior",
        "Respuesta con memoria: Compara este reporte con el anterior",
    ]
    assert all(item["created_at"] for item in messages)


def test_report_chat_defaults_to_one_report_and_validates_explicit_selection(
    tmp_path: Path,
) -> None:
    service, store, _calibration, project_id = _service(tmp_path, 10)
    planned = service.plan(project_id, _request(10, "lexical_bm25"))
    service.approve(planned["id"], planned["plan"]["plan_hash"])
    service.execute(planned["id"])
    advisor = CapturingAdvisor("gpt-5.5")
    service.advisor_factory = lambda _model_name: advisor  # type: ignore[assignment]

    service.advise(planned["id"], "Resume la calidad")

    assert advisor.chat_calls[-1]["evidence"]["comparison_reports"] == []
    with pytest.raises(ValueError, match="at least one"):
        service.advise(planned["id"], "Resume", report_ids=[])
    with pytest.raises(ValueError, match="at most three"):
        service.advise(
            planned["id"],
            "Compara",
            report_ids=[planned["id"], "run_2", "run_3", "run_4"],
        )
    with pytest.raises(ValueError, match="selected report must be the first"):
        service.advise(planned["id"], "Compara", report_ids=["run_2"])
    with pytest.raises(ValueError, match="selected report must be the first"):
        service.advise(
            planned["id"],
            "Compara",
            report_ids=["run_2", planned["id"]],
        )

    other_project = store.create_project("Other experiment fixture", tmp_path / "corpus")
    store.set_index_revision(other_project.id, "fixture-index")
    other = service.plan(other_project.id, _request(10, "lexical_bm25"))
    service.approve(other["id"], other["plan"]["plan_hash"])
    service.execute(other["id"])
    with pytest.raises(ValueError, match="same project and corpus"):
        service.advise(
            planned["id"],
            "Compara",
            report_ids=[planned["id"], other["id"]],
        )


def test_campaign_stops_incomplete_when_approved_resource_budget_is_exceeded(
    tmp_path: Path,
) -> None:
    service, _store, calibration, project_id = _service(tmp_path, 10)
    calibration.remote_calls = 1_000
    planned = service.plan(project_id, _request(10, "lexical_bm25"))
    service.approve(planned["id"], planned["plan"]["plan_hash"])

    stopped = service.execute(planned["id"])

    assert stopped["status"] == "incomplete"
    assert "límite aprobado" in stopped["report"]["limitations"][0]


@pytest.mark.parametrize(
    ("query_count", "classification"),
    ((1, "resultado descriptivo"), (4, "resultado descriptivo"), (9, "resultado descriptivo")),
)
def test_question_type_recommendations_respect_minimum_sample_levels(
    query_count: int,
    classification: str,
) -> None:
    rows = [
        {
            "query_id": f"q{index}",
            "trial_id": f"trial-{candidate}",
            "question_type": "fact",
            "candidate_id": candidate,
            "strategy_id": strategy,
            "correctness": quality,
            "completeness": quality,
            "recall_at_10": quality,
            "ndcg_at_10": quality,
            "latency_ms": 10,
            "error": "fallo de prueba" if candidate == "cand-b" else None,
        }
        for index in range(query_count)
        for candidate, strategy, quality in (
            ("cand-a", "lexical_bm25", 1.0),
            ("cand-b", "dense_local", 0.0),
        )
    ]
    service = object.__new__(ExperimentService)
    service.store = SimpleNamespace(  # type: ignore[assignment]
        get_run=lambda *_args, **_kwargs: {"result": {}}
    )
    service.campaign_store = SimpleNamespace(  # type: ignore[assignment]
        list_observations=lambda *_args, **_kwargs: rows,
        list_trials=lambda *_args, **_kwargs: [
            {
                "trial_id": f"trial-{candidate}",
                "phase": "exploration",
                "rung_percent": 100,
                "status": "completed",
            }
            for candidate in ("cand-a", "cand-b")
        ],
    )

    result = service._recommend_by_question_type("experiment", CalibrationRequest())

    assert result["fact"]["classification"] == classification
    assert result["fact"]["recommended_candidate_id"] is None
    assert result["fact"]["observed_strategy_ids"] == ["lexical_bm25"]
    assert result["fact"]["observation_count"] == query_count * 2
    assert result["fact"]["successful_observation_count"] == query_count
    assert result["fact"]["failure_count"] == query_count
    assert result["fact"]["failure_rate"] == 0.5


def test_json_export_backfills_question_type_failures_for_live_legacy_report(
    tmp_path: Path,
) -> None:
    service, store, _calibration, project_id = _service(tmp_path, 10)
    planned = service.plan(project_id, _request(10, "lexical_bm25"))
    service.approve(planned["id"], planned["plan"]["plan_hash"])
    completed = service.execute(planned["id"])
    run = store.get_run(completed["id"])
    result = dict(run["result"])
    report = dict(result["report"])
    report["by_question_type"] = {
        question_type: {
            key: value
            for key, value in summary.items()
            if key not in {
                "observation_count",
                "successful_observation_count",
                "failure_count",
                "failure_rate",
                "observed_strategy_ids",
            }
        }
        for question_type, summary in report["by_question_type"].items()
    }
    result["report"] = report
    store.update_run(completed["id"], "completed", result=result)

    body, media_type = service.render_report(completed["id"], "json")
    exported = json.loads(body)

    assert media_type == "application/json"
    assert exported["by_question_type"]
    assert all(
        summary["observation_count"] == summary["successful_observation_count"]
        and summary["failure_count"] == 0
        and summary["failure_rate"] == 0
        and summary["observed_strategy_ids"] == ["lexical_bm25"]
        for summary in exported["by_question_type"].values()
    )


def test_question_type_recommendation_requires_ten_paired_queries_and_nonzero_ci() -> None:
    rows = [
        {
            "query_id": f"q{index}",
            "trial_id": f"trial-{candidate}",
            "question_type": "fact",
            "candidate_id": candidate,
            "strategy_id": strategy,
            "correctness": quality,
            "completeness": quality,
            "recall_at_10": quality,
            "ndcg_at_10": quality,
            "latency_ms": 10,
        }
        for index in range(10)
        for candidate, strategy, quality in (
            ("cand-a", "lexical_bm25", 1.0),
            ("cand-b", "dense_local", 0.0),
        )
    ]
    service = object.__new__(ExperimentService)
    service.store = SimpleNamespace(  # type: ignore[assignment]
        get_run=lambda *_args, **_kwargs: {"result": {}}
    )
    service.campaign_store = SimpleNamespace(  # type: ignore[assignment]
        list_observations=lambda *_args, **_kwargs: rows,
        list_trials=lambda *_args, **_kwargs: [
            {
                "trial_id": f"trial-{candidate}",
                "phase": "exploration",
                "rung_percent": 100,
                "status": "completed",
            }
            for candidate in ("cand-a", "cand-b")
        ],
    )

    result = service._recommend_by_question_type("experiment", CalibrationRequest())

    assert result["fact"]["classification"] == "recomendación respaldada"
    assert result["fact"]["recommended_candidate_id"] == "cand-a"
