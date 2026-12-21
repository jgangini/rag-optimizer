from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from rag_calibrator.calibration import (
    CalibrationService,
    _selected_strategies,
    quality_score,
)
from rag_calibrator.corpus_io import read_rows
from rag_calibrator.experiment_advisor import ExperimentAdvisor, get_model_catalog
from rag_calibrator.experiment_math import (
    aggregate_observations,
    candidate_id,
    canonicalize_candidate,
    generate_candidates,
    paired_bootstrap,
    pareto_candidate_ids,
    search_space,
    select_candidate,
    split_queries,
    stable_hash,
    successive_halving_rungs,
    trial_id,
    weight_sensitivity,
)
from rag_calibrator.experiment_models import (
    ApplyRecommendationsResponse,
    ExperimentAdvisorResponse,
    ExperimentBudget,
    ExperimentCandidate,
    ExperimentPlan,
    ExperimentProgress,
    ExperimentReport,
    ExperimentRequest,
    ExperimentStrategyMetrics,
    ExperimentStrategyProgress,
    ExperimentTrial,
    ExperimentTrialProgress,
    ParameterRecommendation,
    QueryObservation,
    ResolvedOptimizationPolicy,
    UseCaseAnalysis,
    UseCaseAnalysisRequest,
    UseCaseContext,
)
from rag_calibrator.experiment_store import ExperimentStore
from rag_calibrator.models import CalibrationRequest, StrategyRunConfig
from rag_calibrator.provider_settings import ProviderSettingsStore
from rag_calibrator.storage import ProjectStore
from rag_calibrator.strategies import STRATEGIES, pipeline_snapshot

TERMINAL_EXPERIMENT_STATUSES = {"completed", "incomplete", "failed", "cancelled"}
CANDIDATE_BUDGET_VERSION = 1
CANDIDATE_EXCLUSION_REASON = "exceeds_persistent_max_candidates_per_strategy"


class _CampaignPaused(Exception):
    pass


class _CampaignCancelled(Exception):
    pass


class _CampaignBudgetExceeded(Exception):
    pass


def _now() -> datetime:
    return datetime.now(UTC)


def _json_object(value: object) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")  # type: ignore[union-attr]
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("Expected a mapping or Pydantic model")


def _report_label(experiment: Mapping[str, Any]) -> str:
    corpus = str(experiment.get("corpus_name") or experiment.get("project_id") or "Reporte")
    timestamp = str(experiment.get("updated_at") or experiment.get("created_at") or "")
    try:
        date = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return corpus
    return f"{corpus} · {date:%Y-%m-%d-%H%M%S}"


class ExperimentService:
    """Run bounded calibration campaigns directly inside the single job worker."""

    def __init__(
        self,
        store: ProjectStore,
        calibration: CalibrationService,
        provider_settings: ProviderSettingsStore,
        *,
        campaign_store: ExperimentStore | None = None,
        advisor_factory: Callable[..., ExperimentAdvisor] = ExperimentAdvisor,
        model_lister: Callable[[], list[str]] = get_model_catalog,
    ) -> None:
        self.store = store
        self.calibration = calibration
        self.provider_settings = provider_settings
        self.campaign_store = campaign_store or ExperimentStore(store)
        self.advisor_factory = advisor_factory
        self.model_lister = model_lister

    @staticmethod
    def _validate_context_adjustments(
        calibration: CalibrationRequest,
        context: UseCaseContext | None,
    ) -> None:
        if context is None:
            return
        accepted = set(context.accepted_suggestion_ids)
        for suggestion in context.suggestions:
            if suggestion.field.startswith("weights."):
                actual: float | None = float(
                    getattr(calibration.weights, suggestion.field.removeprefix("weights."))
                )
            else:
                actual = calibration.max_p95_ms
            expected = (
                suggestion.proposed_value
                if suggestion.suggestion_id in accepted
                else suggestion.current_value
            )
            if expected is None:
                matches = actual is None
            else:
                matches = actual is not None and math.isclose(
                    float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9
                )
            if not matches:
                raise ValueError(
                    "Calibration values must match the explicitly accepted context suggestions"
                )

    def analyze_use_case(
        self,
        project_id: str,
        payload: UseCaseAnalysisRequest,
    ) -> UseCaseAnalysis:
        self.store.get_project(project_id)
        if payload.advisor_model not in self.model_lister():
            raise ValueError("The selected calibration advisor model is not available for this key")
        calibration = self.store.normalize_calibration_config(project_id, payload.calibration)
        return self.advisor_factory(
            payload.advisor_model,
            use_case_retry_limit=self.provider_settings.advisor_retry_limit(),
        ).analyze_use_case(
            description=payload.description,
            calibration=calibration,
        )

    def plan(self, project_id: str, request: ExperimentRequest) -> dict[str, Any]:
        project = self.store.get_project(project_id)
        if project.benchmark_status != "ready":
            raise ValueError("Calibration experiments require complete evaluation artifacts")
        available_models = self.model_lister()
        if request.advisor_model not in available_models:
            raise ValueError("The selected calibration advisor model is not available for this key")
        requested_sample_size = request.calibration.sample_size
        calibration = self.store.normalize_calibration_config(project_id, request.calibration)
        if calibration.sample_size != requested_sample_size:
            raise ValueError(
                "The selected question count exceeds the available benchmark questions"
            )
        strategies = _selected_strategies(calibration)
        request = request.model_copy(update={"calibration": calibration})
        self._validate_context_adjustments(calibration, request.use_case_context)
        rows = self._query_rows(project_id, calibration)
        if requested_sample_size > len(rows):
            raise ValueError(
                "The selected question count exceeds the available benchmark questions"
            )
        split = split_queries(rows, request.profile, request.seed, calibration.sample_size)
        policy = ResolvedOptimizationPolicy.model_validate(split.pop("optimization_policy"))
        run_id = self.store.create_run(
            project_id,
            "calibration_experiment",
            request.model_dump(mode="json"),
        )
        strategy_configs = {
            strategy_id: canonicalize_candidate(
                strategy_id, self._baseline_config(calibration, strategy_id)
            )
            for strategy_id in strategies
        }
        spaces = {
            strategy_id: search_space(
                strategy_id, self._baseline_config(calibration, strategy_id)
            )
            for strategy_id in strategies
        }
        budget = self._budget(request, split, policy, strategies)
        plan_data = {
            "experiment_id": run_id,
            "project_id": project_id,
            "profile": request.profile,
            "limits": policy.limits,
            "optimization_policy": policy,
            "use_case_context": request.use_case_context,
            "corpus_revision": project.corpus_revision,
            "corpus_sha256": stable_hash(
                project.manifest_hashes or {"revision": project.corpus_revision}
            ),
            **split,
            "generator_model": self.calibration.answerer.model_name,
            "judge_model": self.calibration.judge.model_name,
            "rubric_version": self.calibration.judge.rubric_version,
            "advisor_model": request.advisor_model,
            "strategies": strategies,
            "strategy_configs": strategy_configs,
            "weights": calibration.weights,
            "seed": request.seed,
            "constraints": {
                "max_p95_ms": calibration.max_p95_ms,
                "allow_external_reranking": calibration.allow_external_reranking,
                "allow_agentic_processing": calibration.allow_agentic_processing,
                "strategy_signatures": {
                    strategy_id: stable_hash(
                        pipeline_snapshot(
                            strategy_id, project.corpus_revision
                        ).model_dump(mode="json")
                    )
                    for strategy_id in strategies
                },
            },
            "search_spaces": spaces,
            "budget": budget,
            "created_at": _now(),
        }
        plan_hash = stable_hash(plan_data)
        plan = ExperimentPlan(plan_hash=plan_hash, **plan_data)
        progress = ExperimentProgress(
            experiment_id=run_id,
            status="awaiting_approval",
            phase="indices",
            total_trials=self._max_trial_count(plan),
            max_query_evaluations=budget.max_query_evaluations,
            strategy_progress=[
                ExperimentStrategyProgress(strategy_id=strategy_id)
                for strategy_id in strategies
            ],
            message="Plan listo para aprobación",
        )
        self.store.update_run(
            run_id,
            "awaiting_approval",
            result={"plan": self._plan_payload(plan), "progress": progress.model_dump(mode="json")},
        )
        self.campaign_store.append_event(
            run_id,
            "plan_created",
            {
                "plan_hash": plan_hash,
                "profile": request.profile,
                "optimization_policy": policy.model_dump(mode="json"),
            },
        )
        return self.get(run_id)

    def list(self, *, project_id: str | None = None) -> list[dict[str, Any]]:
        if project_id is not None:
            self.store.get_project(project_id)
        with self.store.connect() as connection:
            parameters: list[object] = []
            project_clause = ""
            history_clause = ""
            if project_id is not None:
                project_clause = " AND r.project_id = ?"
                history_clause = " AND h.project_id = ?"
                parameters.extend((project_id, project_id))
            rows = connection.execute(
                f"""SELECT r.id, r.updated_at FROM runs r
                    WHERE r.kind = 'calibration_experiment'{project_clause}
                    UNION ALL
                    SELECT h.id, h.updated_at FROM calibration_history h
                    WHERE h.kind = 'calibration_experiment'{history_clause}
                    ORDER BY updated_at DESC""",
                parameters,
            ).fetchall()
        return [self.get(str(row["id"])) for row in rows]

    def get(self, experiment_id: str) -> dict[str, Any]:
        run = self._run_or_history(experiment_id)
        if run["kind"] != "calibration_experiment":
            raise KeyError("Calibration experiment not found")
        result = dict(run.get("result") or {})
        archived = bool(run.get("archived"))
        trials = (
            result.get("trials", []) if archived else self.campaign_store.list_trials(experiment_id)
        )
        events = [] if archived else self.campaign_store.list_events(experiment_id)
        plan = result.get("plan")
        report = result.get("report")
        if (
            not archived
            and isinstance(report, Mapping)
            and isinstance(report.get("by_question_type"), Mapping)
            and any(
                isinstance(summary, Mapping)
                and ("observed_strategy_ids" not in summary or "failure_count" not in summary)
                for summary in report["by_question_type"].values()
            )
        ):
            # ponytail: enrich live legacy reports on read; archived observations no longer exist.
            report = {
                **report,
                "by_question_type": self._recommend_by_question_type(
                    experiment_id,
                    ExperimentRequest.model_validate(run["config"]).calibration,
                ),
            }
        messages: list[dict[str, Any]] = []
        for event in events:
            payload = event.get("payload", {})
            event_type = event.get("event_type")
            if event_type == "advisor_message":
                message = str(payload.get("message", "")).strip()
                if message:
                    messages.append(
                        {
                            "event_id": event.get("event_id"),
                            "role": "user",
                            "message": message,
                            "created_at": event.get("created_at"),
                        }
                    )
            elif event_type in {"advisor_response", "advisor_proposal_decided"}:
                response = payload.get("response", {})
                if isinstance(response, Mapping):
                    messages.append(
                        {
                            **response,
                            "event_id": event.get("event_id"),
                            "role": "assistant",
                            "created_at": event.get("created_at"),
                        }
                    )
        return {
            **run,
            "id": experiment_id,
            "experiment_id": experiment_id,
            "profile": (plan or {}).get("profile"),
            "advisor_model": (plan or {}).get("advisor_model"),
            "plan": plan,
            "progress": result.get("progress"),
            "trials": trials,
            "report": report,
            "advisor_messages": messages,
            "events": events,
        }

    def apply_recommendations(
        self,
        experiment_id: str,
        recommendation_ids: Sequence[str],
    ) -> ApplyRecommendationsResponse:
        experiment = self.get(experiment_id)
        if experiment["status"] not in {"completed", "incomplete"}:
            raise ValueError("Recommendations can only be applied from a finished report")
        requested = list(dict.fromkeys(str(value) for value in recommendation_ids if str(value)))
        if not requested or len(requested) != len(recommendation_ids):
            raise ValueError("Recommendation ids must be non-empty and unique")
        report = experiment.get("report")
        if not isinstance(report, Mapping):
            raise ValueError("Experiment report is not available")
        recommendations = {
            str(item.get("recommendation_id")): ParameterRecommendation.model_validate(item)
            for item in report.get("parameter_recommendations", [])
            if isinstance(item, Mapping)
        }
        unknown = set(requested).difference(recommendations)
        if unknown:
            raise ValueError(f"Recommendations do not belong to this report: {sorted(unknown)}")
        plan = ExperimentPlan.model_validate(experiment["plan"])
        frozen_request = ExperimentRequest.model_validate(experiment["config"])
        current = self.store.get_calibration_config(plan.project_id)
        if not current.strategies:
            current = frozen_request.calibration
        configs = dict(current.strategy_configs)
        for identifier in requested:
            recommendation = recommendations[identifier]
            if recommendation.strategy_id not in plan.strategies:
                raise ValueError("Recommendation strategy is outside the frozen plan")
            baseline = dict(plan.strategy_configs[recommendation.strategy_id])
            allowed = set(plan.search_spaces[recommendation.strategy_id])
            if not recommendation.proposed_parameters or not set(
                recommendation.proposed_parameters
            ).issubset(allowed):
                raise ValueError("Recommendation contains unsupported parameters")
            canonical = canonicalize_candidate(
                recommendation.strategy_id,
                {**baseline, **recommendation.proposed_parameters},
            )
            if any(
                canonical.get(name) != value
                for name, value in recommendation.proposed_parameters.items()
            ):
                raise ValueError("Recommendation contains non-canonical parameters")
            existing = configs.get(recommendation.strategy_id, StrategyRunConfig())
            configs[recommendation.strategy_id] = StrategyRunConfig.model_validate(
                {**existing.model_dump(), **canonical}
            )
        updated = self.store.set_calibration_config(
            plan.project_id,
            current.model_copy(update={"strategy_configs": configs}),
        )
        if not experiment.get("archived"):
            run = self.store.get_run(experiment_id)
            result = dict(run.get("result") or {})
            applied = list(
                dict.fromkeys([*result.get("applied_recommendation_ids", []), *requested])
            )
            self._update_result(
                experiment_id,
                status=str(experiment["status"]),
                applied_recommendation_ids=applied,
            )
            self.campaign_store.append_event(
                experiment_id,
                "recommendations_applied",
                {"recommendation_ids": requested},
            )
        return ApplyRecommendationsResponse(
            experiment_id=experiment_id,
            calibration=updated,
            applied_recommendation_ids=requested,
        )

    def approve(self, experiment_id: str, plan_hash: str | None = None) -> dict[str, Any]:
        experiment = self.get(experiment_id)
        if experiment["status"] in {"pending", "running"}:
            return experiment
        if experiment["status"] != "awaiting_approval":
            raise ValueError("Only a plan awaiting approval can be approved")
        expected = str((experiment.get("plan") or {}).get("plan_hash", ""))
        if not plan_hash:
            raise ValueError("Approval requires the frozen plan hash")
        if plan_hash != expected:
            raise ValueError("The approved plan hash does not match the frozen plan")
        self._update_result(experiment_id, status="pending")
        self.campaign_store.append_event(experiment_id, "approved", {"plan_hash": expected})
        return self.get(experiment_id)

    def pause(self, experiment_id: str) -> dict[str, Any]:
        experiment = self.get(experiment_id)
        if experiment["status"] in {"pause_requested", "paused"}:
            return experiment
        if experiment["status"] not in {"running", "validating", "analyzing"}:
            raise ValueError("Only an active experiment can be paused")
        plan = ExperimentPlan.model_validate(experiment["plan"])
        current = experiment.get("progress") or {}
        progress = self._progress_snapshot(
            experiment_id,
            plan,
            status="pause_requested",
            phase=str(current.get("phase", "baseline")),
            message="Pausa solicitada; cerrando el checkpoint actual",
        )
        self._update_result(
            experiment_id,
            status="pause_requested",
            progress=progress.model_dump(mode="json"),
        )
        self.campaign_store.append_event(experiment_id, "pause_requested", {})
        return self.get(experiment_id)

    def resume(self, experiment_id: str) -> dict[str, Any]:
        experiment = self.get(experiment_id)
        if experiment["status"] in {"pending", "running"}:
            return experiment
        if experiment["status"] != "paused":
            raise ValueError("Only a paused experiment can be resumed")
        plan = ExperimentPlan.model_validate(experiment["plan"])
        current = experiment.get("progress") or {}
        progress = self._progress_snapshot(
            experiment_id,
            plan,
            status="pending",
            phase=str(current.get("phase", "baseline")),
            message="Campaña en cola para reanudar desde el último checkpoint",
        )
        self._update_result(
            experiment_id,
            status="pending",
            progress=progress.model_dump(mode="json"),
        )
        self.campaign_store.append_event(experiment_id, "resumed", {})
        return self.get(experiment_id)

    def cancel(self, experiment_id: str) -> dict[str, Any]:
        experiment = self.get(experiment_id)
        if experiment["status"] in TERMINAL_EXPERIMENT_STATUSES:
            return experiment
        self.store.request_run_cancellation(experiment_id)
        self.campaign_store.append_event(experiment_id, "cancel_requested", {})
        experiment = self.get(experiment_id)
        plan = ExperimentPlan.model_validate(experiment["plan"])
        current_progress = experiment.get("progress") or {}
        status = str(experiment["status"])
        progress = self._progress_snapshot(
            experiment_id,
            plan,
            status=status,
            phase=str(current_progress.get("phase", "indices")),
            message=(
                "Campaña cancelada"
                if status == "cancelled"
                else "Cancelación solicitada; conservando checkpoints"
            ),
        )
        self._update_result(
            experiment_id,
            status=status,
            progress=progress.model_dump(mode="json"),
            **(
                {"trials": self.campaign_store.list_trials(experiment_id)}
                if status == "cancelled"
                else {}
            ),
        )
        return self.get(experiment_id)

    def delete(self, experiment_id: str) -> None:
        experiment = self.get(experiment_id)
        if experiment["status"] == "awaiting_approval" and not experiment.get("archived"):
            self.store.request_run_cancellation(experiment_id)
            experiment = self.get(experiment_id)
        if experiment["status"] not in TERMINAL_EXPERIMENT_STATUSES:
            raise ValueError("Experiment is still active")
        if experiment.get("archived"):
            with self.store.connect() as connection:
                connection.execute(
                    """DELETE FROM calibration_history
                       WHERE id = ? AND kind = 'calibration_experiment'""",
                    (experiment_id,),
                )
            return
        self.campaign_store.delete_campaign_data(experiment_id)
        with self.store.connect() as connection:
            connection.execute(
                "DELETE FROM runs WHERE id = ? AND kind = 'calibration_experiment'",
                (experiment_id,),
            )

    def advise(
        self,
        experiment_id: str,
        message: str,
        *,
        report_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        experiment = self.get(experiment_id)
        plan = ExperimentPlan.model_validate(experiment["plan"])
        trials = experiment.get("trials", [])
        known_trial_ids = {str(trial["trial_id"]) for trial in trials}
        report_evidence = dict(experiment.get("report") or {
            "plan": experiment.get("plan"),
            "trials": trials,
        })
        report_evidence["report_label"] = _report_label(experiment)
        # Keep recent turns before the larger report payload so the advisor's bounded
        # input never drops the memory required to resolve a follow-up question.
        evidence = {
            "conversation_history": self._advisor_history(experiment_id),
            **report_evidence,
        }
        evidence["comparison_reports"] = self._advisor_comparison_reports(
            experiment_id,
            plan,
            report_ids,
        )
        self.campaign_store.append_event(
            experiment_id,
            "advisor_message",
            {"message": message},
            event_id=f"evt_advisor_message_{uuid4().hex}",
        )
        response = _json_object(
            self.advisor_factory(plan.advisor_model).chat(
                experiment_id=experiment_id,
                message=message,
                evidence=evidence,
                known_trial_ids=known_trial_ids,
                search_spaces=plan.search_spaces,
            )
        )
        proposal = response.get("proposal")
        if isinstance(proposal, Mapping):
            proposal = self._validated_chat_proposal(experiment_id, plan, trials, proposal)
            proposal["budget_delta"] = self._proposal_budget_delta(plan, proposal)
            proposal_id = (
                "proposal_"
                + stable_hash({"experiment_id": experiment_id, "proposal": proposal})[:24]
            )
            run = self.store.get_run(experiment_id)
            result = dict(run.get("result") or {})
            proposals = dict(result.get("advisor_proposals") or {})
            proposals.setdefault(
                proposal_id,
                {**proposal, "proposal_id": proposal_id, "status": "pending"},
            )
            self._update_result(
                experiment_id,
                status=str(run["status"]),
                advisor_proposals=proposals,
            )
            response.update(
                proposal=proposals[proposal_id],
                proposal_id=proposal_id,
                requires_approval=proposals[proposal_id]["status"] == "pending",
            )
        else:
            response["requires_approval"] = False
        persisted_response = self.campaign_store.append_event(
            experiment_id,
            "advisor_response",
            {"response": response},
            event_id=f"evt_advisor_response_{uuid4().hex}",
        )
        response.update(
            event_id=persisted_response["event_id"],
            role="assistant",
            created_at=persisted_response["created_at"],
        )
        return response

    def clear_advisor_messages(self, experiment_id: str) -> dict[str, int]:
        experiment = self.get(experiment_id)
        if experiment.get("archived"):
            raise ValueError("Advisor messages cannot be cleared from an archived report")
        return {
            "deleted": self.campaign_store.delete_events(
                experiment_id,
                event_types=("advisor_message", "advisor_response", "advisor_proposal_decided"),
            )
        }

    def _advisor_history(self, experiment_id: str) -> list[dict[str, Any]]:
        history: list[dict[str, Any]] = []
        for event in self.campaign_store.list_events(experiment_id):
            payload = event.get("payload", {})
            if event.get("event_type") == "advisor_message":
                text = str(payload.get("message", "")).strip()
                if text:
                    history.append({"role": "user", "message": text})
            elif event.get("event_type") == "advisor_response":
                response = payload.get("response", {})
                text = str(response.get("message", "")).strip()
                if text:
                    history.append({"role": "assistant", "message": text})
        # ponytail: six recent exchanges and 24k characters fit the bounded advisor
        # request; add conversation pagination if chat becomes a long-running workspace.
        bounded: list[dict[str, Any]] = []
        remaining = 24_000
        for item in reversed(history[-12:]):
            text = str(item["message"])
            if remaining <= 0:
                break
            bounded.append({**item, "message": text[:remaining]})
            remaining -= len(text)
        return list(reversed(bounded))

    def _advisor_comparison_reports(
        self,
        experiment_id: str,
        selected_plan: ExperimentPlan,
        report_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        if report_ids is not None and not report_ids:
            raise ValueError("Advisor report ids must contain at least one report")
        selected_ids = list(report_ids or [experiment_id])
        if len(selected_ids) > 3:
            raise ValueError("Advisor chat accepts at most three report ids")
        if len(selected_ids) != len(set(selected_ids)):
            raise ValueError("Advisor report ids must be unique")
        if selected_ids[0] != experiment_id:
            raise ValueError("The selected report must be the first advisor report id")
        if report_ids is not None:
            selected = self.get(experiment_id)
            if (
                selected["status"] not in TERMINAL_EXPERIMENT_STATUSES
                or not isinstance(selected.get("report"), Mapping)
            ):
                raise ValueError("The selected experiment does not have a finished report")
        reports: list[dict[str, Any]] = []
        for report_id in selected_ids:
            if report_id == experiment_id:
                continue
            experiment = self.get(report_id)
            if (
                experiment["status"] not in TERMINAL_EXPERIMENT_STATUSES
                or not isinstance(experiment.get("report"), Mapping)
                or not isinstance(experiment.get("plan"), Mapping)
            ):
                raise ValueError(f"Selected experiment has no finished report: {report_id}")
            plan = ExperimentPlan.model_validate(experiment["plan"])
            if plan.project_id != selected_plan.project_id:
                raise ValueError("Selected reports must belong to the same project and corpus")
            if selected_plan.corpus_sha256 and plan.corpus_sha256:
                same_corpus = selected_plan.corpus_sha256 == plan.corpus_sha256
                corpus_identity_limited = False
            elif selected_plan.corpus_revision and plan.corpus_revision:
                same_corpus = selected_plan.corpus_revision == plan.corpus_revision
                corpus_identity_limited = False
            else:
                same_corpus = True
                corpus_identity_limited = True
            if not same_corpus:
                raise ValueError("Selected reports must belong to the same project and corpus")
            differences = (["corpus_identity"] if corpus_identity_limited else []) + [
                name
                for name, selected, compared in (
                    ("corpus_revision", selected_plan.corpus_revision, plan.corpus_revision),
                    ("query_ids", sorted(selected_plan.query_ids), sorted(plan.query_ids)),
                    ("generator_model", selected_plan.generator_model, plan.generator_model),
                    ("judge_model", selected_plan.judge_model, plan.judge_model),
                    ("rubric_version", selected_plan.rubric_version, plan.rubric_version),
                    (
                        "decision_weights",
                        selected_plan.weights.model_dump(mode="json"),
                        plan.weights.model_dump(mode="json"),
                    ),
                    ("constraints", selected_plan.constraints, plan.constraints),
                )
                if selected != compared
            ]
            report = experiment["report"]
            reports.append(
                {
                    "experiment_id": experiment["id"],
                    "report_label": _report_label(experiment),
                    "created_at": experiment.get("created_at"),
                    "status": experiment["status"],
                    "comparability": "strict" if not differences else "directional",
                    "comparability_limitations": differences,
                    "corpus_revision": plan.corpus_revision,
                    "query_count": len(plan.query_ids),
                    "generator_model": plan.generator_model,
                    "judge_model": plan.judge_model,
                    "rubric_version": plan.rubric_version,
                    "decision_weights": plan.weights.model_dump(mode="json"),
                    "executive_recommendation": report.get("executive_recommendation"),
                    "confidence": report.get("confidence"),
                    "recommended_candidate_id": report.get("recommended_candidate_id"),
                    "recommended_strategy_id": report.get("recommended_strategy_id"),
                    "alternative_candidate_id": report.get("alternative_candidate_id"),
                    "inconclusive": report.get("inconclusive"),
                    "best_by_strategy": report.get("best_by_strategy", {}),
                    "metrics_by_candidate": report.get("metrics_by_candidate", {}),
                    "scores_by_candidate": report.get("scores_by_candidate", {}),
                    "pareto_front": report.get("pareto_front", []),
                    "limitations": report.get("limitations", []),
                }
            )
        return reports

    def decide_advisor_proposal(
        self, experiment_id: str, proposal_id: str, decision: str
    ) -> dict[str, Any]:
        if decision not in {"approve", "reject"}:
            raise ValueError("Advisor proposal decision must be approve or reject")
        experiment = self.get(experiment_id)
        result = dict(experiment.get("result") or {})
        proposals = dict(result.get("advisor_proposals") or {})
        proposal = dict(proposals.get(proposal_id) or {})
        if not proposal:
            raise KeyError("Advisor proposal not found")
        if proposal.get("status") != "pending":
            raise ValueError("Advisor proposal was already decided")
        if decision == "reject":
            proposal["status"] = "rejected"
            proposals[proposal_id] = proposal
            self._update_result(
                experiment_id,
                status=str(experiment["status"]),
                advisor_proposals=proposals,
            )
            message = "La revisión propuesta fue rechazada y no se ejecutará."
        else:
            if experiment["status"] not in {"completed", "incomplete"}:
                raise ValueError("Wait for the campaign to finish before applying a review")
            plan = ExperimentPlan.model_validate(experiment["plan"])
            frozen_request = ExperimentRequest.model_validate(experiment["config"])
            current = self.store.get_calibration_config(plan.project_id)
            if not current.strategies:
                current = frozen_request.calibration
            strategy_id = str(proposal["strategy_id"])
            configs = dict(current.strategy_configs)
            existing = configs.get(strategy_id, StrategyRunConfig())
            configs[strategy_id] = StrategyRunConfig.model_validate(
                {**existing.model_dump(), **dict(proposal["parameters"])}
            )
            self.store.set_calibration_config(
                plan.project_id,
                current.model_copy(update={"strategy_configs": configs}),
            )
            proposal["status"] = "applied"
            proposals[proposal_id] = proposal
            self._update_result(
                experiment_id,
                status=str(experiment["status"]),
                advisor_proposals=proposals,
            )
            message = (
                "Los parámetros propuestos se guardaron para el siguiente RUN; "
                "el informe terminado no fue modificado."
            )
        response = ExperimentAdvisorResponse(
            experiment_id=experiment_id,
            message=message,
            proposal=proposal,
            proposal_id=proposal_id,
            requires_approval=False,
        ).model_dump(mode="json")
        persisted_response = self.campaign_store.append_event(
            experiment_id,
            "advisor_proposal_decided",
            {"proposal_id": proposal_id, "decision": decision, "response": response},
        )
        response.update(
            event_id=persisted_response["event_id"],
            role="assistant",
            created_at=persisted_response["created_at"],
        )
        return response

    def render_report(self, experiment_id: str, format: str) -> tuple[str, str]:
        report = self.get(experiment_id).get("report")
        if not isinstance(report, Mapping):
            raise ValueError("Experiment report is not available")
        if format == "json":
            return json.dumps(report, indent=2, ensure_ascii=False) + "\n", "application/json"
        return self._report_markdown(report), "text/markdown; charset=utf-8"

    def execute(self, experiment_id: str) -> dict[str, Any]:
        if not self.store.start_run(experiment_id):
            return self.get(experiment_id)
        try:
            return self._execute(experiment_id)
        except _CampaignPaused:
            return self.get(experiment_id)
        except _CampaignCancelled:
            experiment = self.get(experiment_id)
            plan = ExperimentPlan.model_validate(experiment["plan"])
            current_progress = experiment.get("progress") or {}
            progress = self._progress_snapshot(
                experiment_id,
                plan,
                status="cancelled",
                phase=str(current_progress.get("phase", "baseline")),
                message="Campaña cancelada",
            )
            self._update_result(
                experiment_id,
                status="cancelled",
                cancelled=True,
                trials=self.campaign_store.list_trials(experiment_id),
                progress=progress.model_dump(mode="json"),
            )
            return self.get(experiment_id)
        except _CampaignBudgetExceeded as exc:
            experiment = self.get(experiment_id)
            plan = ExperimentPlan.model_validate(experiment["plan"])
            return self._finish_without_winner(experiment_id, plan, str(exc))
        except Exception as exc:
            current = self.store.get_run(experiment_id)
            if current["status"] == "cancel_requested":
                experiment = self.get(experiment_id)
                plan = ExperimentPlan.model_validate(experiment["plan"])
                current_progress = experiment.get("progress") or {}
                progress = self._progress_snapshot(
                    experiment_id,
                    plan,
                    status="cancelled",
                    phase=str(current_progress.get("phase", "baseline")),
                    message="Campaña cancelada",
                )
                self._update_result(
                    experiment_id,
                    status="cancelled",
                    cancelled=True,
                    trials=self.campaign_store.list_trials(experiment_id),
                    progress=progress.model_dump(mode="json"),
                )
            else:
                experiment = self.get(experiment_id)
                plan = ExperimentPlan.model_validate(experiment["plan"])
                report = ExperimentReport(
                    experiment_id=experiment_id,
                    status="failed",
                    executive_recommendation=(
                        "La campaña falló antes de producir una recomendación."
                    ),
                    confidence="descriptive",
                    inconclusive=True,
                    limitations=[str(exc)],
                    provenance={"failure": str(exc)},
                    narrative="El backend conservó los checkpoints completados para diagnóstico.",
                )
                progress = self._progress_snapshot(
                    experiment_id,
                    plan,
                    status="failed",
                    phase=str((experiment.get("progress") or {}).get("phase", "baseline")),
                    message="La campaña falló; se conservaron los checkpoints",
                )
                self._update_result(
                    experiment_id,
                    status="failed",
                    report=report.model_dump(mode="json"),
                    trials=self.campaign_store.list_trials(experiment_id),
                    progress=progress.model_dump(mode="json"),
                    error=str(exc),
                )
            return self.get(experiment_id)

    def _execute(self, experiment_id: str) -> dict[str, Any]:
        experiment = self.get(experiment_id)
        request = ExperimentRequest.model_validate(experiment["config"])
        plan = ExperimentPlan.model_validate(experiment["plan"])
        candidates = self._candidate_groups(experiment_id, plan, request)
        self._set_progress(
            experiment_id,
            "running",
            "baseline",
            "Ejecutando baseline y exploración acotada",
        )
        tuning_metrics = self._search(experiment_id, plan, request, candidates)
        self._check_control(experiment_id)
        best_tuning = self._best_by_strategy(tuning_metrics, request.calibration)
        if not best_tuning:
            return self._finish_without_winner(experiment_id, plan, "No hubo candidatos factibles")
        finalist_selection: dict[str, Any] | None = None
        holdout_metrics: dict[str, list[ExperimentStrategyMetrics]] = {}
        if plan.mode == "statistical":
            finalist_selection = self._freeze_finalist_selection(
                experiment_id, tuning_metrics, request.calibration
            )
            finalist_ids = list(finalist_selection["candidate_ids"])
            if len(finalist_ids) != 2:
                return self._finish_without_winner(
                    experiment_id,
                    plan,
                    "La validación estadística requiere dos finalistas factibles de "
                    "estrategias distintas",
                )
            self._set_progress(
                experiment_id,
                "validating",
                "validation",
                "Validando finalistas en el holdout oculto",
            )
            holdout_metrics = self._validate(
                experiment_id, plan, request, candidates, finalist_ids
            )
            self._check_control(experiment_id)
        self._set_progress(
            experiment_id,
            "analyzing",
            "sensitivity",
            "Calculando Pareto, incertidumbre y sensibilidad",
        )
        report = self._build_report(
            experiment_id,
            plan,
            request,
            tuning_metrics,
            finalist_selection=finalist_selection,
            holdout_metrics_by_strategy=holdout_metrics,
        )
        trials = self.campaign_store.list_trials(experiment_id)
        status = report.status
        progress = self._progress_snapshot(
            experiment_id,
            plan,
            status=status,
            phase="report",
            message="Informe generado",
        )
        self._update_result(
            experiment_id,
            status=status,
            report=report.model_dump(mode="json"),
            trials=trials,
            progress=progress.model_dump(mode="json"),
        )
        self.campaign_store.append_event(
            experiment_id,
            "completed" if status == "completed" else "incomplete",
            {"recommended_candidate_id": report.recommended_candidate_id},
        )
        return self.get(experiment_id)

    @staticmethod
    def _validated_chat_proposal(
        experiment_id: str,
        plan: ExperimentPlan,
        trials: Sequence[Mapping[str, Any]],
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        strategy_id = str(proposal.get("strategy_id", ""))
        if strategy_id not in plan.strategies:
            raise ValueError("Advisor proposed a strategy outside the frozen plan")
        raw_parameters = proposal.get("parameters")
        if not isinstance(raw_parameters, Mapping):
            raise ValueError("Advisor proposal parameters must be an object")
        allowed = plan.search_spaces[strategy_id]
        for name, value in raw_parameters.items():
            if (
                name not in allowed
                or isinstance(value, bool)
                or not isinstance(value, int)
                or value not in allowed[name]
            ):
                raise ValueError("Advisor proposal is outside the frozen search space")
        parameters = canonicalize_candidate(
            strategy_id,
            {**plan.strategy_configs[strategy_id], **dict(raw_parameters)},
        )
        identifier = candidate_id(strategy_id, parameters)
        if identifier in {str(trial.get("candidate_id")) for trial in trials}:
            raise ValueError("Advisor proposed a candidate already measured")
        known_trials = {str(trial.get("trial_id")) for trial in trials}
        references = [str(value) for value in proposal.get("referenced_trial_ids", [])]
        if not set(references).issubset(known_trials):
            raise ValueError("Advisor proposal references unknown trial IDs")
        hypothesis = str(proposal.get("hypothesis", "")).strip()
        if not hypothesis:
            raise ValueError("Advisor proposal requires a hypothesis")
        return {
            "experiment_id": experiment_id,
            "candidate_id": identifier,
            "strategy_id": strategy_id,
            "parameters": parameters,
            "hypothesis": hypothesis,
            "referenced_trial_ids": references,
        }

    def _search(
        self,
        experiment_id: str,
        plan: ExperimentPlan,
        request: ExperimentRequest,
        candidates: dict[str, list[ExperimentCandidate]],
    ) -> dict[str, list[ExperimentStrategyMetrics]]:
        metrics_by_strategy: dict[str, list[ExperimentStrategyMetrics]] = defaultdict(list)
        if plan.mode == "baseline":
            for strategy_id, items in candidates.items():
                metric = self._run_candidate(
                    experiment_id,
                    plan,
                    request,
                    items[0],
                    plan.tuning_query_ids,
                    phase="baseline",
                    rung_percent=100,
                    repetition=0,
                    split="tuning",
                )
                if metric is not None:
                    metrics_by_strategy[strategy_id] = [metric]
                self._check_control(experiment_id)
            self._record_search_stop(experiment_id, "baseline_policy")
            return metrics_by_strategy

        rungs = successive_halving_rungs(plan.tuning_query_ids)
        active = {strategy: list(items) for strategy, items in candidates.items()}
        unchanged_fronts = {strategy: 0 for strategy in active}
        previous_fronts: dict[str, tuple[str, ...]] = {}
        stop_reason: str | None = None
        for rung_percent, query_ids in zip((25, 50, 100), rungs, strict=True):
            for strategy_id in list(active):
                current_metrics: list[ExperimentStrategyMetrics] = []
                for item in active[strategy_id]:
                    retrieval_only = (
                        rung_percent == 25
                        and item.source != "baseline"
                        and not STRATEGIES[strategy_id].agentic
                    )
                    metric = self._run_candidate(
                        experiment_id,
                        plan,
                        request,
                        item,
                        query_ids,
                        phase="baseline" if item.source == "baseline" else "exploration",
                        rung_percent=rung_percent,
                        repetition=0,
                        split="tuning",
                        retrieval_only=retrieval_only,
                    )
                    if metric is not None:
                        current_metrics.append(metric)
                    self._check_control(experiment_id)
                metrics_by_strategy[strategy_id] = current_metrics
                if rung_percent < 100:
                    self._add_refined_candidate(
                        experiment_id,
                        plan,
                        request,
                        strategy_id,
                        active[strategy_id],
                        current_metrics,
                    )
                front = tuple(pareto_candidate_ids(current_metrics)) if current_metrics else ()
                unchanged_fronts[strategy_id] = (
                    unchanged_fronts[strategy_id] + 1
                    if previous_fronts.get(strategy_id) == front
                    else 0
                )
                previous_fronts[strategy_id] = front
                if rung_percent < 100 and unchanged_fronts[strategy_id] < 2:
                    active[strategy_id] = self._survivors(
                        active[strategy_id], current_metrics, request.calibration
                    )
            if all(value >= 2 for value in unchanged_fronts.values()):
                stop_reason = "pareto_stable_two_rungs"
                break
        if stop_reason is None:
            limit = plan.limits.max_candidates_per_strategy
            budget = (self.store.get_run(experiment_id).get("result") or {}).get(
                "candidate_budget"
            ) or {"strategies": {}}
            stop_reason = (
                "approved_candidate_budget_exhausted"
                if all(
                    len(
                        ((budget.get("strategies") or {}).get(strategy_id) or {}).get(
                            "eligible", []
                        )
                    )
                    >= limit
                    for strategy_id in plan.strategies
                )
                else "valid_search_space_exhausted"
            )
        self._record_search_stop(experiment_id, stop_reason)
        return metrics_by_strategy

    def _record_search_stop(self, experiment_id: str, reason: str) -> None:
        run = self.store.get_run(experiment_id)
        self._update_result(
            experiment_id,
            status=str(run["status"]),
            search_stop_reason=reason,
        )
        self.campaign_store.append_event(
            experiment_id, "search_stopped", {"reason": reason}
        )

    def _validate(
        self,
        experiment_id: str,
        plan: ExperimentPlan,
        request: ExperimentRequest,
        candidates: dict[str, list[ExperimentCandidate]],
        finalist_candidate_ids: Sequence[str],
    ) -> dict[str, list[ExperimentStrategyMetrics]]:
        output: dict[str, list[ExperimentStrategyMetrics]] = defaultdict(list)
        by_id = {item.candidate_id: item for items in candidates.values() for item in items}
        trials = self.campaign_store.list_trials(experiment_id)
        trial_by_candidate = {
            str(trial["candidate_id"]): trial for trial in trials if trial.get("candidate_id")
        }
        for identifier in finalist_candidate_ids:
            item = by_id.get(identifier)
            if item is None:
                trial = trial_by_candidate.get(identifier)
                if trial is None:
                    continue
                item = ExperimentCandidate(
                    candidate_id=identifier,
                    strategy_id=str(trial["strategy_id"]),
                    parameters=trial["parameters"],
                    source="advisor",
                )
            strategy_id = item.strategy_id
            for repetition in range(plan.limits.final_repetitions):
                self._run_candidate(
                    experiment_id,
                    plan,
                    request,
                    item,
                    plan.holdout_query_ids,
                    phase="validation",
                    rung_percent=100,
                    repetition=repetition,
                    split="holdout",
                )
                self._check_control(experiment_id)
            observations = self.campaign_store.list_observations(
                experiment_id, candidate_id=identifier, split="holdout"
            )
            if observations:
                output[strategy_id].append(
                    aggregate_observations(strategy_id, observations, identifier)
                )
        return output

    def _run_candidate(
        self,
        experiment_id: str,
        plan: ExperimentPlan,
        request: ExperimentRequest,
        candidate: ExperimentCandidate,
        query_ids: Sequence[str],
        *,
        phase: str,
        rung_percent: int,
        repetition: int,
        split: str,
        retrieval_only: bool = False,
    ) -> ExperimentStrategyMetrics | None:
        full_ids = plan.holdout_query_ids if phase == "validation" else plan.tuning_query_ids
        trial_phase = "retrieval" if retrieval_only else phase
        identifier = trial_id(candidate.candidate_id, trial_phase, repetition, full_ids)
        existing = self.campaign_store.list_observations(experiment_id, trial_id=identifier)
        completed_ids = {
            str(item["query_id"])
            for item in existing
            if "insufficient_quota" not in str(item.get("error") or "").casefold()
        }
        pending_ids = [query_id for query_id in query_ids if query_id not in completed_ids]
        trial = ExperimentTrial(
            experiment_id=experiment_id,
            trial_id=identifier,
            candidate_id=candidate.candidate_id,
            strategy_id=candidate.strategy_id,
            parameters=candidate.parameters,
            phase=trial_phase,  # type: ignore[arg-type]
            rung_percent=rung_percent,  # type: ignore[arg-type]
            repetition=repetition,
            query_ids=list(query_ids),
            status="running",
            hypothesis=self._hypothesis(candidate),
            started_at=_now(),
        )
        self.campaign_store.upsert_trial(experiment_id, trial)
        self._refresh_trial_progress(experiment_id, plan)
        if pending_ids:
            config = StrategyRunConfig.model_validate(candidate.parameters)
            calibration_request = request.calibration.model_copy(
                update={
                    "strategies": [candidate.strategy_id],
                    "strategy_configs": {candidate.strategy_id: config},
                    "sample_size": len(pending_ids),
                }
            )

            def checkpoint(value: dict[str, object]) -> None:
                observation = QueryObservation.model_validate(
                    {
                        **value,
                        "experiment_id": experiment_id,
                        "trial_id": identifier,
                        "candidate_id": candidate.candidate_id,
                        "strategy_id": candidate.strategy_id,
                        "repetition": repetition,
                        "remote_calls": int(float(value.get("remote_calls", 0))),
                        "external_context_chars": int(
                            float(value.get("external_context_chars", 0))
                        ),
                    }
                )
                self.campaign_store.put_observation(
                    experiment_id,
                    {**observation.model_dump(mode="json"), "split": split},
                )
                self._refresh_trial_progress(experiment_id, plan)
                self._enforce_resource_budget(experiment_id, plan)

            try:
                result = self.calibration.run(
                    plan.project_id,
                    calibration_request,
                    should_cancel=lambda: (
                        self.store.get_run(experiment_id)["status"]
                        in {"cancel_requested", "pause_requested"}
                    ),
                    query_ids=pending_ids,
                    on_observation=checkpoint,
                    retrieval_only=retrieval_only,
                )
                if result.get("cancelled"):
                    status = str(self.store.get_run(experiment_id)["status"])
                    if status == "pause_requested":
                        self.campaign_store.update_trial(
                            experiment_id, identifier, status="pending"
                        )
                        self._refresh_trial_progress(experiment_id, plan)
                        self._check_control(experiment_id)
                    self.campaign_store.update_trial(experiment_id, identifier, status="cancelled")
                    self._refresh_trial_progress(experiment_id, plan)
                    raise _CampaignCancelled
            except _CampaignBudgetExceeded as exc:
                self.campaign_store.update_trial(
                    experiment_id, identifier, status="failed", error=str(exc)
                )
                self._refresh_trial_progress(experiment_id, plan)
                raise
            except (_CampaignCancelled, _CampaignPaused):
                raise
            except Exception as exc:
                self.campaign_store.update_trial(
                    experiment_id, identifier, status="failed", error=str(exc)
                )
                self._refresh_trial_progress(experiment_id, plan)
                return None
        observations = self.campaign_store.list_observations(experiment_id, trial_id=identifier)
        if not observations:
            self.campaign_store.update_trial(
                experiment_id,
                identifier,
                status="failed",
                error="Trial produced no query observations",
            )
            self._refresh_trial_progress(experiment_id, plan)
            return None
        metrics = aggregate_observations(
            candidate.strategy_id, observations, candidate.candidate_id
        )
        self.campaign_store.update_trial(
            experiment_id,
            identifier,
            status="completed",
            metrics=metrics.model_dump(mode="json"),
            query_ids=list(query_ids),
            rung_percent=rung_percent,
            completed_at=_now().isoformat(),
        )
        self._refresh_trial_progress(experiment_id, plan)
        return metrics

    def _add_refined_candidate(
        self,
        experiment_id: str,
        plan: ExperimentPlan,
        request: ExperimentRequest,
        strategy_id: str,
        candidates: list[ExperimentCandidate],
        metrics: list[ExperimentStrategyMetrics],
    ) -> None:
        result = self.store.get_run(experiment_id).get("result") or {}
        budget = result.get("candidate_budget") or {}
        strategy_budget = (budget.get("strategies") or {}).get(strategy_id) or {}
        eligible_entries = [
            dict(entry) for entry in strategy_budget.get("eligible", [])
        ]
        excluded_entries = [
            dict(entry) for entry in strategy_budget.get("excluded", [])
        ]
        known_candidate_ids = {
            str(entry.get("candidate_id"))
            for entry in [*eligible_entries, *excluded_entries]
        }
        if len(eligible_entries) >= plan.limits.max_candidates_per_strategy:
            return
        known_trials = self.campaign_store.list_trials(experiment_id)
        known_ids = {str(item["trial_id"]) for item in known_trials}
        proposal = self.advisor_factory(plan.advisor_model).propose_candidate(
            experiment_id=experiment_id,
            strategy_id=strategy_id,
            evidence={
                "candidates": self._advisor_candidate_evidence(
                    experiment_id, candidates, metrics
                ),
                "weights": request.calibration.weights.model_dump(mode="json"),
                "use_case_context": (
                    plan.use_case_context.model_dump(mode="json")
                    if plan.use_case_context is not None
                    else None
                ),
            },
            search_space=plan.search_spaces[strategy_id],
            known_trial_ids=known_ids,
            known_candidates=[
                {
                    "candidate_id": entry["candidate_id"],
                    "strategy_id": strategy_id,
                    "parameters": entry["parameters"],
                    "source": entry["source"],
                }
                for entry in eligible_entries
            ],
        )
        baseline = dict(plan.strategy_configs[strategy_id])
        source = "advisor"
        proposed: ExperimentCandidate | None = None
        if proposal is not None:
            try:
                raw_parameters = proposal["parameters"]
                allowed = plan.search_spaces[strategy_id]
                if not isinstance(raw_parameters, Mapping) or any(
                    name not in allowed or value not in allowed[name]
                    for name, value in raw_parameters.items()
                ):
                    raise ValueError("Advisor proposal is outside the frozen search space")
                parameters = canonicalize_candidate(
                    strategy_id, {**baseline, **dict(raw_parameters)}
                )
                identifier = candidate_id(strategy_id, parameters)
                if identifier in known_candidate_ids:
                    raise ValueError("Advisor proposed an already budgeted candidate")
                proposed = ExperimentCandidate(
                    candidate_id=identifier,
                    strategy_id=strategy_id,
                    parameters=parameters,
                    source="advisor",
                )
            except (KeyError, TypeError, ValueError):
                proposal = None
        if proposed is None:
            source = "grid"
            fallback = generate_candidates(
                strategy_id,
                self._baseline_config(request.calibration, strategy_id),
                plan.limits.max_candidates_per_strategy,
                plan.seed,
            )
            proposed = next(
                (
                    item
                    for item in fallback
                    if item.candidate_id not in known_candidate_ids
                ),
                None,
            )
            if proposed is None:
                return
        if not self._reserve_candidate(experiment_id, plan, proposed):
            return
        candidates.append(proposed)
        if source == "advisor":
            self.campaign_store.append_event(
                experiment_id,
                "candidate_proposed",
                {
                    "candidate_id": proposed.candidate_id,
                    "strategy_id": strategy_id,
                    "source": source,
                },
            )

    def _advisor_candidate_evidence(
        self,
        experiment_id: str,
        candidates: Sequence[ExperimentCandidate],
        metrics: Sequence[ExperimentStrategyMetrics],
    ) -> list[dict[str, Any]]:
        by_id = {item.candidate_id: item for item in candidates}
        baseline_id = next(
            (item.candidate_id for item in candidates if item.source == "baseline"), None
        )
        baseline = next(
            (item for item in metrics if item.candidate_id == baseline_id), None
        )
        trials = self.campaign_store.list_trials(experiment_id)
        output: list[dict[str, Any]] = []
        for metric in metrics:
            candidate = by_id.get(metric.candidate_id)
            rows = self.campaign_store.list_observations(
                experiment_id, candidate_id=metric.candidate_id, split="tuning"
            )
            question_types: dict[str, dict[str, int]] = defaultdict(
                lambda: {"observations": 0, "errors": 0}
            )
            errors: list[str] = []
            for row in rows:
                key = str(row.get("question_type") or "unknown")
                question_types[key]["observations"] += 1
                if row.get("error"):
                    question_types[key]["errors"] += 1
                    error = str(row["error"])
                    if error not in errors and len(errors) < 5:
                        errors.append(error)
            delta: dict[str, float] = {}
            if baseline is not None:
                current_quality = quality_score(metric)
                baseline_quality = quality_score(baseline)
                if current_quality is not None and baseline_quality is not None:
                    delta["quality"] = current_quality - baseline_quality
                delta.update(
                    latency_p95_ms=metric.latency_p95_ms - baseline.latency_p95_ms,
                    cost_proxy=metric.cost_proxy - baseline.cost_proxy,
                    failure_rate=metric.failure_rate - baseline.failure_rate,
                )
            output.append(
                {
                    "candidate_id": metric.candidate_id,
                    "parameters": candidate.parameters if candidate is not None else {},
                    "source": candidate.source if candidate is not None else "measured",
                    "metrics": metric.model_dump(mode="json"),
                    "delta_vs_baseline": delta,
                    "question_types": dict(question_types),
                    "errors": errors,
                    "trial_ids": [
                        str(trial["trial_id"])
                        for trial in trials
                        if trial.get("candidate_id") == metric.candidate_id
                    ],
                }
            )
        return output

    @staticmethod
    def _survivors(
        candidates: list[ExperimentCandidate],
        metrics: list[ExperimentStrategyMetrics],
        calibration: CalibrationRequest,
    ) -> list[ExperimentCandidate]:
        if len(candidates) <= 1 or not metrics:
            return candidates
        decision = select_candidate(metrics, calibration.weights, calibration.max_p95_ms)
        scores = decision.get("scores", {})
        measured_ids = {metric.candidate_id for metric in metrics}
        unmeasured = [item for item in candidates if item.candidate_id not in measured_ids]
        feasible = [item for item in candidates if item.candidate_id in scores]
        feasible.sort(key=lambda item: (-float(scores[item.candidate_id]), item.candidate_id))
        keep = max(1, math.ceil(len(feasible) / 2))
        baseline = next((item for item in candidates if item.source == "baseline"), None)
        survivors = list(unmeasured)
        if baseline is not None and baseline not in survivors:
            survivors.append(baseline)
        for item in feasible:
            kept_nonbaseline = len(
                [value for value in survivors if value in feasible and value.source != "baseline"]
            )
            if item not in survivors and kept_nonbaseline < keep:
                survivors.append(item)
        # Unmeasured refinements and the user baseline survive every rung; the rest
        # are halved by the backend score.
        return survivors or candidates[:1]

    @staticmethod
    def _best_by_strategy(
        metrics: Mapping[str, Sequence[ExperimentStrategyMetrics]],
        calibration: CalibrationRequest,
    ) -> dict[str, str]:
        output: dict[str, str] = {}
        for strategy_id, values in metrics.items():
            decision = select_candidate(values, calibration.weights, calibration.max_p95_ms)
            if decision.get("candidate_id"):
                output[strategy_id] = str(decision["candidate_id"])
        return output

    @classmethod
    def _tuning_finalist_selection(
        cls,
        metrics: Mapping[str, Sequence[ExperimentStrategyMetrics]],
        calibration: CalibrationRequest,
    ) -> dict[str, Any]:
        best_by_strategy = cls._best_by_strategy(metrics, calibration)
        by_id = {
            metric.candidate_id: metric
            for values in metrics.values()
            for metric in values
        }
        contenders = [
            by_id[identifier]
            for identifier in best_by_strategy.values()
            if identifier in by_id
        ]
        decision = select_candidate(
            contenders, calibration.weights, calibration.max_p95_ms
        )
        candidate_ids = [
            str(identifier)
            for identifier in (
                decision.get("candidate_id"),
                decision.get("alternative_candidate_id"),
            )
            if identifier
        ]
        return {
            "candidate_ids": candidate_ids,
            "strategy_ids": [by_id[identifier].strategy_id for identifier in candidate_ids],
            "best_by_strategy": best_by_strategy,
            "tuning_scores": {
                str(identifier): float(score)
                for identifier, score in decision.get("scores", {}).items()
            },
            "orientation": "s1_minus_s2",
            "source": "tuning",
        }

    def _freeze_finalist_selection(
        self,
        experiment_id: str,
        metrics: Mapping[str, Sequence[ExperimentStrategyMetrics]],
        calibration: CalibrationRequest,
    ) -> dict[str, Any]:
        run = self.store.get_run(experiment_id)
        result = dict(run.get("result") or {})
        existing = result.get("finalist_selection")
        if isinstance(existing, Mapping):
            selection = dict(existing)
            candidate_ids = [str(value) for value in selection.get("candidate_ids", [])]
            strategy_ids = [str(value) for value in selection.get("strategy_ids", [])]
            eligible_candidate_ids = self._eligible_candidate_ids(experiment_id)
            if (
                len(candidate_ids) != 2
                or len(set(candidate_ids)) != 2
                or len(strategy_ids) != 2
                or len(set(strategy_ids)) != 2
                or selection.get("orientation") != "s1_minus_s2"
                or selection.get("source") != "tuning"
                or result.get("finalist_candidate_ids") != candidate_ids
                or (
                    eligible_candidate_ids is not None
                    and not set(candidate_ids).issubset(eligible_candidate_ids)
                )
            ):
                raise ValueError("Persisted finalist selection is invalid")
            return selection

        selection = self._tuning_finalist_selection(metrics, calibration)
        candidate_ids = list(selection["candidate_ids"])
        self._update_result(
            experiment_id,
            status=str(run["status"]),
            finalist_candidate_ids=candidate_ids,
            finalist_selection=selection,
        )
        self.campaign_store.append_event(
            experiment_id,
            "finalists_frozen",
            {
                "candidate_ids": candidate_ids,
                "strategy_ids": selection["strategy_ids"],
                "orientation": selection["orientation"],
                "source": selection["source"],
            },
        )
        return selection

    def _resolved_report_context(
        self, experiment_id: str, plan: ExperimentPlan
    ) -> UseCaseContext:
        if plan.use_case_context is not None:
            return plan.use_case_context
        counts: dict[str, set[str]] = defaultdict(set)
        for row in self.campaign_store.list_observations(experiment_id):
            counts[str(row.get("question_type") or "unknown")].add(str(row["query_id"]))
        priority = [
            name
            for name, _values in sorted(
                counts.items(), key=lambda item: (-len(item[1]), item[0])
            )[:5]
        ] or ["unknown"]
        priority_text = ", ".join(priority)
        return UseCaseContext(
            normalized_summary=(
                "Caso ilustrativo inferido; no representa un requisito declarado por el "
                f"usuario. Prioriza consultas de tipo: {priority_text}."
            ),
            objectives=[
                "Elegir una estrategia RAG y parámetros coherentes con la evidencia medida "
                f"para consultas de tipo: {priority_text}."
            ],
            priority_question_types=priority,
            origin="inferred",
        )

    def _complete_tuning_metrics(
        self, experiment_id: str, plan: ExperimentPlan
    ) -> dict[str, list[ExperimentStrategyMetrics]]:
        required = set(plan.tuning_query_ids)
        rows = self._full_tuning_observations(experiment_id)
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row["candidate_id"])].append(row)
        output: dict[str, list[ExperimentStrategyMetrics]] = defaultdict(list)
        for identifier, values in grouped.items():
            if not required.issubset({str(row["query_id"]) for row in values}):
                continue
            strategy_id = str(values[0]["strategy_id"])
            output[strategy_id].append(
                aggregate_observations(strategy_id, values, identifier)
            )
        return output

    def _full_tuning_observations(self, experiment_id: str) -> list[dict[str, Any]]:
        eligible_candidate_ids = self._eligible_candidate_ids(experiment_id)
        full_trial_ids = {
            str(trial["trial_id"])
            for trial in self.campaign_store.list_trials(experiment_id)
            if trial.get("phase") != "retrieval"
            and int(trial.get("rung_percent", 0)) == 100
            and trial.get("status") == "completed"
            and (
                eligible_candidate_ids is None
                or str(trial.get("candidate_id")) in eligible_candidate_ids
            )
        }
        return [
            row
            for row in self.campaign_store.list_observations(
                experiment_id, split="tuning"
            )
            if str(row.get("trial_id")) in full_trial_ids
            and (
                eligible_candidate_ids is None
                or str(row.get("candidate_id")) in eligible_candidate_ids
            )
        ]

    def _parameter_recommendations(
        self,
        experiment_id: str,
        plan: ExperimentPlan,
        best_by_strategy: Mapping[str, str],
        context: UseCaseContext,
    ) -> list[ParameterRecommendation]:
        trials = self.campaign_store.list_trials(experiment_id)
        trial_by_candidate = {
            str(trial["candidate_id"]): trial for trial in trials if trial.get("candidate_id")
        }
        tuning = self._complete_tuning_metrics(experiment_id, plan)
        tuning_observations = self._full_tuning_observations(experiment_id)
        recommendations: list[ParameterRecommendation] = []
        for strategy_id, best_id in sorted(best_by_strategy.items()):
            current_full = dict(plan.strategy_configs[strategy_id])
            proposed_full = dict(trial_by_candidate.get(best_id, {}).get("parameters", {}))
            names = list(plan.search_spaces[strategy_id])
            current = {name: current_full[name] for name in names if name in current_full}
            proposed = {name: proposed_full[name] for name in names if name in proposed_full}
            if not proposed or proposed == current:
                continue
            values = tuning.get(strategy_id, [])
            by_id = {item.candidate_id: item for item in values}
            baseline_id = candidate_id(strategy_id, current_full)
            baseline = by_id.get(baseline_id)
            selected = by_id.get(best_id)
            deltas: dict[str, float] = {}
            bootstrap: dict[str, Any] | None = None
            if baseline is not None and selected is not None:
                baseline_quality = quality_score(baseline)
                selected_quality = quality_score(selected)
                if baseline_quality is not None and selected_quality is not None:
                    deltas["quality"] = selected_quality - baseline_quality
                deltas["latency_p95_ms"] = (
                    selected.latency_p95_ms - baseline.latency_p95_ms
                )
                deltas["cost_proxy"] = selected.cost_proxy - baseline.cost_proxy
                bootstrap = paired_bootstrap(
                    [
                        row
                        for row in tuning_observations
                        if row.get("candidate_id") == best_id
                    ],
                    [
                        row
                        for row in tuning_observations
                        if row.get("candidate_id") == baseline_id
                    ],
                    samples=1_000,
                    seed=plan.seed,
                )
            pareto = set(pareto_candidate_ids(values)) if values else {best_id}
            range_parameters = [
                dict(trial_by_candidate[item.candidate_id].get("parameters", {}))
                for item in values
                if item.candidate_id in pareto and item.candidate_id in trial_by_candidate
            ] or [proposed_full]
            ranges = {
                name: [
                    min(int(item[name]) for item in range_parameters if name in item),
                    max(int(item[name]) for item in range_parameters if name in item),
                ]
                for name in names
                if any(name in item for item in range_parameters)
            }
            ci = bootstrap.get("ci95") if bootstrap else None
            confidence = self._confidence(plan.mode, bootstrap, baseline_id)
            source = "user_context" if context.origin == "user" else "measured_evidence"
            reason = (
                f"Contexto declarado: {context.normalized_summary}"
                if context.origin == "user"
                else (
                    "La recomendación se deriva de la evidencia medida; "
                    "el caso de uso es inferido."
                )
            )
            evidence_ids = sorted(
                {
                    str(trial["trial_id"])
                    for trial in trials
                    if trial.get("candidate_id") in {best_id, baseline_id}
                }
            )
            recommendation_id = "rec_" + stable_hash(
                {
                    "experiment_id": experiment_id,
                    "strategy_id": strategy_id,
                    "parameters": proposed,
                    "trials": evidence_ids,
                }
            )[:24]
            recommendations.append(
                ParameterRecommendation(
                    recommendation_id=recommendation_id,
                    strategy_id=strategy_id,
                    kind="tested_finalist",
                    current_parameters=current,
                    proposed_parameters=proposed,
                    parameter_ranges=ranges,
                    hypothesis="Adoptar el finalista medido como nueva configuración inicial.",
                    reason=reason,
                    reason_source=source,
                    expected_delta=deltas,
                    ci95=(
                        {"low": float(ci[0]), "high": float(ci[1])}
                        if isinstance(ci, list) and len(ci) == 2
                        else None
                    ),
                    evidence_trial_ids=evidence_ids,
                    confidence=confidence,
                )
            )
        return recommendations

    def _comparable_plateau_reason(
        self,
        plan: ExperimentPlan,
        best_configurations: Mapping[str, Mapping[str, Any]],
    ) -> str | None:
        current_signature = {
            strategy_id: value.get("parameters", {})
            for strategy_id, value in best_configurations.items()
        }
        if not current_signature:
            return None
        for previous in self.list(project_id=plan.project_id):
            if previous["id"] == plan.experiment_id or previous.get("status") not in {
                "completed",
                "incomplete",
            }:
                continue
            previous_plan = previous.get("plan") or {}
            if any(
                previous_plan.get(name) != getattr(plan, name)
                for name in (
                    "corpus_sha256",
                    "query_ids",
                    "generator_model",
                    "judge_model",
                    "rubric_version",
                )
            ):
                continue
            if (previous_plan.get("constraints") or {}).get(
                "strategy_signatures"
            ) != plan.constraints.get("strategy_signatures"):
                continue
            report = previous.get("report") or {}
            previous_signature = {
                strategy_id: value.get("parameters", {})
                for strategy_id, value in report.get("best_configurations", {}).items()
            }
            if previous_signature == current_signature:
                return (
                    "Dos ejecuciones comparables convergieron en los mismos parámetros; "
                    "no se recomienda ampliar la búsqueda sin nueva evidencia."
                )
        return None

    def _build_report(
        self,
        experiment_id: str,
        plan: ExperimentPlan,
        request: ExperimentRequest,
        tuning_metrics_by_strategy: Mapping[str, Sequence[ExperimentStrategyMetrics]],
        *,
        finalist_selection: Mapping[str, Any] | None = None,
        holdout_metrics_by_strategy: Mapping[
            str, Sequence[ExperimentStrategyMetrics]
        ] | None = None,
    ) -> ExperimentReport:
        use_case_context = self._resolved_report_context(experiment_id, plan)
        candidate_budget = dict(
            (self.store.get_run(experiment_id).get("result") or {}).get(
                "candidate_budget"
            )
            or {}
        )
        tuning_by_id = {
            metric.candidate_id: metric
            for values in tuning_metrics_by_strategy.values()
            for metric in values
        }
        holdout_by_id = {
            metric.candidate_id: metric
            for values in (holdout_metrics_by_strategy or {}).values()
            for metric in values
        }
        if not tuning_by_id:
            return ExperimentReport(
                experiment_id=experiment_id,
                status="incomplete",
                executive_recommendation="No hubo finalistas evaluables.",
                confidence="descriptive",
                inconclusive=True,
                limitations=["Todos los candidatos fallaron o fueron excluidos."],
                provenance={"candidate_budget": candidate_budget},
                evidence_packet={"candidate_budget": candidate_budget},
                use_case_context=use_case_context,
                stop_reason="No hubo candidatos evaluables.",
            )
        if plan.mode == "statistical":
            selection = dict(finalist_selection or {})
            finalist_ids = [str(value) for value in selection.get("candidate_ids", [])]
            best_by_strategy = {
                str(strategy_id): str(identifier)
                for strategy_id, identifier in dict(
                    selection.get("best_by_strategy") or {}
                ).items()
                if str(identifier) in tuning_by_id
            }
            all_metrics = [tuning_by_id[identifier] for identifier in best_by_strategy.values()]
            selected = finalist_ids[0] if len(finalist_ids) == 2 else None
            alternative = finalist_ids[1] if len(finalist_ids) == 2 else None
            scores = {
                str(identifier): float(score)
                for identifier, score in dict(
                    selection.get("tuning_scores") or {}
                ).items()
                if str(identifier) in tuning_by_id
            }
        else:
            all_metrics = list(tuning_by_id.values())
            decision = select_candidate(
                all_metrics,
                request.calibration.weights,
                request.calibration.max_p95_ms,
            )
            selected = decision.get("candidate_id")
            alternative = decision.get("alternative_candidate_id")
            finalist_ids = [
                str(value) for value in (selected, alternative) if value is not None
            ]
            best_by_strategy = self._best_by_strategy(
                tuning_metrics_by_strategy, request.calibration
            )
            scores = {
                str(identifier): float(score)
                for identifier, score in decision.get("scores", {}).items()
            }
        bootstrap = self._bootstrap_for(
            experiment_id,
            selected,
            alternative,
            plan.mode == "statistical",
            seed=plan.seed,
        )
        validated_pair = (
            plan.mode != "statistical"
            or (len(finalist_ids) == 2 and set(finalist_ids).issubset(holdout_by_id))
        )
        ci95 = bootstrap.get("ci95") if bootstrap else None
        supports_primary = bool(
            plan.mode == "statistical"
            and validated_pair
            and isinstance(ci95, list)
            and len(ci95) == 2
            and float(ci95[0]) > 0
        )
        inconclusive = plan.mode != "statistical" or not supports_primary
        declared = selected if supports_primary else None
        by_id = {metric.candidate_id: metric for metric in all_metrics}
        sensitivity = weight_sensitivity(all_metrics, max_p95_ms=request.calibration.max_p95_ms)
        confidence = (
            self._confidence(plan.mode, bootstrap, alternative)
            if supports_primary or plan.mode != "statistical"
            else "low"
        )
        if plan.mode != "statistical":
            recommendation = (
                "Resultado descriptivo: la muestra no permite declarar un ganador fuerte."
            )
        elif not validated_pair or bootstrap is None:
            recommendation = (
                "Resultado inconcluso: no existe evidencia holdout pareada completa para "
                "los dos finalistas congelados."
            )
        elif isinstance(ci95, list) and len(ci95) == 2 and float(ci95[1]) < 0:
            recommendation = (
                "Resultado inconcluso: el holdout contradice la superioridad prerregistrada "
                "de s1; no se invierte la selección hacia s2."
            )
        elif bootstrap.get("inconclusive"):
            recommendation = "Resultado inconcluso: el IC95% de s1 menos s2 incluye cero."
        elif selected:
            recommendation = (
                f"La evidencia holdout confirma al finalista s1, "
                f"{by_id[selected].strategy_id}."
            )
        else:
            recommendation = "Ninguna configuración cumple las restricciones aprobadas."
        trials = self.campaign_store.list_trials(experiment_id)
        trial_by_candidate = {
            str(trial["candidate_id"]): trial for trial in trials if trial.get("candidate_id")
        }
        best_configurations = {
            strategy_id: {
                "candidate_id": identifier,
                "strategy_id": strategy_id,
                "parameters": trial_by_candidate.get(identifier, {}).get("parameters", {}),
                "metrics": by_id[identifier].model_dump(mode="json"),
                "tuning_metrics": by_id[identifier].model_dump(mode="json"),
                "holdout_metrics": (
                    holdout_by_id[identifier].model_dump(mode="json")
                    if identifier in holdout_by_id
                    else None
                ),
                "selection_split": "tuning",
                "validated_finalist": identifier in finalist_ids,
            }
            for strategy_id, identifier in best_by_strategy.items()
            if identifier in by_id
        }
        recommendation_targets = {
            strategy_id: identifier
            for strategy_id, identifier in best_by_strategy.items()
            if plan.mode != "statistical" or identifier in finalist_ids
        }
        parameter_recommendations = self._parameter_recommendations(
            experiment_id, plan, recommendation_targets, use_case_context
        )
        recommendation_by_strategy = {
            item.strategy_id: item for item in parameter_recommendations
        }
        tuning_metrics = self._complete_tuning_metrics(experiment_id, plan)
        for strategy_id, summary in best_configurations.items():
            baseline_parameters = dict(plan.strategy_configs[strategy_id])
            baseline_identifier = candidate_id(strategy_id, baseline_parameters)
            baseline_metric = next(
                (
                    item
                    for item in tuning_metrics.get(strategy_id, [])
                    if item.candidate_id == baseline_identifier
                ),
                None,
            )
            recommendation_item = recommendation_by_strategy.get(strategy_id)
            parameters = dict(summary.get("parameters", {}))
            summary.update(
                baseline={
                    "candidate_id": baseline_identifier,
                    "parameters": baseline_parameters,
                    "metrics": (
                        baseline_metric.model_dump(mode="json")
                        if baseline_metric is not None
                        else None
                    ),
                },
                finalist={
                    "candidate_id": summary["candidate_id"],
                    "parameters": parameters,
                    "metrics": summary["metrics"],
                    "holdout_metrics": summary["holdout_metrics"],
                },
                robust_range=(
                    recommendation_item.parameter_ranges
                    if recommendation_item is not None
                    else {
                        name: [int(parameters[name]), int(parameters[name])]
                        for name in plan.search_spaces[strategy_id]
                        if name in parameters
                    }
                ),
                deltas=(
                    recommendation_item.expected_delta
                    if recommendation_item is not None
                    else {}
                ),
                ci95=(
                    recommendation_item.ci95
                    if recommendation_item is not None
                    else None
                ),
                latency_p95_ms=float(summary["metrics"]["latency_p95_ms"]),
                cost_proxy=float(by_id[str(summary["candidate_id"])].cost_proxy),
            )
        plateau_reason = self._comparable_plateau_reason(plan, best_configurations)
        search_stop_reason = str(
            (self.store.get_run(experiment_id).get("result") or {}).get(
                "search_stop_reason", "approved_candidate_budget_exhausted"
            )
        )
        if plateau_reason:
            stop_reason = plateau_reason
        elif plan.mode == "baseline":
            stop_reason = (
                "La muestra tiene menos de 15 preguntas; solo permite una baseline "
                "descriptiva y no demuestra convergencia."
            )
        elif plan.mode == "exploratory":
            stop_reason = (
                "La muestra tiene entre 15 y 29 preguntas; terminó la exploración, "
                "pero no existe evidencia independiente para declarar convergencia."
            )
        elif bootstrap is None:
            stop_reason = (
                "No existe evidencia independiente pareada suficiente entre finalistas."
            )
        elif isinstance(ci95, list) and len(ci95) == 2 and float(ci95[1]) < 0:
            stop_reason = (
                "El holdout contradijo la orientación s1 menos s2; se mantuvo la "
                "abstención sin reseleccionar."
            )
        elif inconclusive:
            stop_reason = (
                "El IC95% incluye cero; la comparación no demuestra una diferencia "
                "entre finalistas."
            )
        elif search_stop_reason == "pareto_stable_two_rungs":
            stop_reason = "El frente Pareto permaneció estable durante dos rondas."
        elif search_stop_reason == "valid_search_space_exhausted":
            stop_reason = "Se agotó el espacio válido de parámetros."
        elif parameter_recommendations:
            stop_reason = (
                "Se agotó el presupuesto aprobado; aplique el finalista antes de otro RUN."
            )
        else:
            stop_reason = (
                "La búsqueda no encontró parámetros mejores que la configuración inicial."
            )
        comparison = {
            "candidate_id": selected,
            "alternative_candidate_id": alternative,
            "ordered_finalist_candidate_ids": finalist_ids,
            "selection_split": "tuning",
            "validation_split": "holdout" if plan.mode == "statistical" else None,
            "orientation": "s1_minus_s2" if plan.mode == "statistical" else None,
            "score_delta": (
                float(scores[selected]) - float(scores[alternative])
                if selected in scores and alternative in scores
                else None
            ),
            "paired_quality_delta": bootstrap.get("delta") if bootstrap else None,
            "ci95": bootstrap.get("ci95") if bootstrap else None,
            "paired_queries": bootstrap.get("paired_queries") if bootstrap else 0,
            "inconclusive": inconclusive,
            "holdout_metrics_by_candidate": {
                identifier: metric.model_dump(mode="json")
                for identifier, metric in holdout_by_id.items()
            },
        }
        evidence_packet = {
            "plan_hash": plan.plan_hash,
            "corpus_revision": plan.corpus_revision,
            "corpus_sha256": plan.corpus_sha256,
            "models": {
                "generator": plan.generator_model,
                "judge": plan.judge_model,
                "advisor": plan.advisor_model,
            },
            "rubric_version": plan.rubric_version,
            "seed": plan.seed,
            "weights": plan.weights.model_dump(mode="json"),
            "strategy_signatures": plan.constraints.get("strategy_signatures", {}),
            "candidate_budget": candidate_budget,
            "trials": trials,
            "finalist_selection": dict(finalist_selection or {}),
            "tuning_metrics_by_candidate": {
                identifier: metric.model_dump(mode="json")
                for identifier, metric in by_id.items()
            },
            "holdout_metrics_by_candidate": {
                identifier: metric.model_dump(mode="json")
                for identifier, metric in holdout_by_id.items()
            },
            "bootstrap": bootstrap,
            "sensitivity": sensitivity,
            "use_case_context": use_case_context.model_dump(mode="json"),
            "parameter_recommendations": [
                item.model_dump(mode="json") for item in parameter_recommendations
            ],
            "stop_reason": stop_reason,
        }
        narrative_response = _json_object(
            self.advisor_factory(plan.advisor_model).narrate_report(
                experiment_id=experiment_id,
                evidence={
                    "executive_recommendation": recommendation,
                    "metrics": {key: value.model_dump(mode="json") for key, value in by_id.items()},
                    "best_by_strategy": best_by_strategy,
                    "pareto_front": pareto_candidate_ids(all_metrics),
                    "finalist_selection": dict(finalist_selection or {}),
                    "holdout_metrics_by_candidate": comparison[
                        "holdout_metrics_by_candidate"
                    ],
                    "bootstrap": bootstrap,
                    "limitations": self._limitations(plan.mode, all_metrics),
                    "use_case_context": use_case_context.model_dump(mode="json"),
                    "parameter_recommendations": [
                        item.model_dump(mode="json") for item in parameter_recommendations
                    ],
                    "best_configurations": best_configurations,
                    "candidate_budget": candidate_budget,
                },
                known_trial_ids={str(trial["trial_id"]) for trial in trials},
            )
        )
        selected_strategy = by_id[declared].strategy_id if declared else None
        return ExperimentReport(
            experiment_id=experiment_id,
            status="completed" if selected and validated_pair else "incomplete",
            executive_recommendation=recommendation,
            confidence=confidence,
            recommended_candidate_id=declared,
            recommended_strategy_id=selected_strategy,
            alternative_candidate_id=alternative,
            inconclusive=inconclusive,
            best_by_strategy=best_by_strategy,
            best_configurations=best_configurations,
            metrics_by_candidate=by_id,
            scores_by_candidate={
                str(identifier): float(score)
                for identifier, score in scores.items()
            },
            pareto_front=pareto_candidate_ids(all_metrics),
            comparison=comparison,
            sensitivity=sensitivity,
            by_question_type=self._recommend_by_question_type(experiment_id, request.calibration),
            when_to_use=self._when_to_use(all_metrics, use_case_context),
            when_to_avoid=self._when_to_avoid(all_metrics, use_case_context),
            limitations=self._limitations(plan.mode, all_metrics),
            provenance={
                "plan_hash": plan.plan_hash,
                "trial_ids": [str(trial["trial_id"]) for trial in trials],
                "finalist_selection": dict(finalist_selection or {}),
                "bootstrap": bootstrap,
                "strategy_signatures": plan.constraints.get("strategy_signatures", {}),
                "candidate_budget": candidate_budget,
            },
            narrative=str(narrative_response.get("message", "")),
            evidence_packet=evidence_packet,
            use_case_context=use_case_context,
            parameter_recommendations=parameter_recommendations,
            next_recommendation=None,
            stop_reason=stop_reason,
        )

    def _query_rows(self, project_id: str, calibration: CalibrationRequest) -> list[dict[str, Any]]:
        if calibration.evaluation_file:
            path = self.store.resolve_calibration_sample(project_id, calibration.evaluation_file)
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            project = self.store.get_project(project_id)
            rows = read_rows(Path(project.corpus_path), "queries")
        if not rows:
            raise ValueError("Calibration experiments require at least one query")
        if any(not str(row.get("query_id", "")).strip() for row in rows):
            raise ValueError("Every experiment query requires query_id")
        return rows

    @staticmethod
    def _baseline_config(calibration: CalibrationRequest, strategy_id: str) -> StrategyRunConfig:
        configured = calibration.strategy_configs.get(strategy_id, StrategyRunConfig())
        if not STRATEGIES[strategy_id].agentic:
            return configured
        return configured.model_copy(
            update={
                "agentic_max_tool_calls": configured.agentic_max_tool_calls
                or calibration.agentic_max_tool_calls,
                "agentic_timeout_seconds": configured.agentic_timeout_seconds
                or calibration.agentic_timeout_seconds,
                "agentic_token_budget": configured.agentic_token_budget
                or calibration.agentic_token_budget,
            }
        )

    def _budget(
        self,
        request: ExperimentRequest,
        split: Mapping[str, Any],
        policy: ResolvedOptimizationPolicy,
        strategies: Sequence[str],
    ) -> ExperimentBudget:
        tuning_count = len(split["tuning_query_ids"])
        holdout_count = len(split["holdout_query_ids"])
        candidate_count = (
            1 if split["mode"] == "baseline" else policy.max_candidates_per_strategy
        )
        validation_repetitions = (
            policy.final_repetitions if split["mode"] == "statistical" else 0
        )
        max_tokens = 0
        max_remote_calls = 0
        max_query_evaluations = 0
        duration_seconds = 0.0
        for strategy_id in strategies:
            evaluations = candidate_count * tuning_count + (holdout_count * validation_repetitions)
            baseline = self._baseline_config(request.calibration, strategy_id)
            profile = STRATEGIES[strategy_id]
            if not profile.agentic and candidate_count > 1:
                # Retrieval-only preselection is a distinct pass: it cannot be reused as an
                # answer/judge observation, so its query cost is budgeted explicitly.
                evaluations += (candidate_count - 1) * max(
                    1, math.ceil(tuning_count * 0.25)
                )
            if profile.agentic:
                token_cap = (
                    max(
                        baseline.agentic_token_budget or 0,
                        max(
                            search_space(strategy_id, baseline)["agentic_token_budget"]
                        ),
                    )
                    + 3_000
                )
                # Each generation, including the final answer, has a token count request.
                call_cap = 2 * (
                    max(
                        baseline.agentic_max_tool_calls or 0,
                        max(
                            search_space(strategy_id, baseline)["agentic_max_tool_calls"]
                        ),
                    )
                    + 1
                )
                seconds_per_query = float(
                    baseline.agentic_timeout_seconds or request.calibration.agentic_timeout_seconds
                )
            else:
                # ponytail: classic calls have no provider-side token cap. This bounded
                # planning envelope covers 20 x 12k-character documents plus answer/judge;
                # expose per-model caps before raising it.
                token_cap = 128_000
                call_cap = 3 if profile.remote_context else 2
                seconds_per_query = max(
                    30.0,
                    (request.calibration.max_p95_ms or 0.0) / 1_000,
                )
            max_query_evaluations += evaluations
            max_tokens += evaluations * token_cap
            max_remote_calls += evaluations * call_cap
            duration_seconds += evaluations * seconds_per_query
        # One bounded proposal per strategy and one final narrative.
        max_remote_calls += len(strategies) + 1
        duration_seconds += 60.0 * (len(strategies) + 1)
        return ExperimentBudget(
            max_questions=len(split["query_ids"]),
            max_query_evaluations=max_query_evaluations,
            max_tokens=max_tokens,
            max_remote_calls=max_remote_calls,
            estimated_duration_seconds=duration_seconds,
        )

    @staticmethod
    def _plan_payload(plan: ExperimentPlan) -> dict[str, Any]:
        payload = plan.model_dump(mode="json")
        payload.update(
            question_ids=list(plan.query_ids),
            generation_model=plan.generator_model,
            evaluation_model=plan.judge_model,
        )
        return payload

    def _run_or_history(self, experiment_id: str) -> dict[str, Any]:
        try:
            return dict(self.store.get_run(experiment_id))
        except KeyError:
            pass
        with self.store.connect() as connection:
            row = connection.execute(
                """SELECT id, project_id, kind, corpus_name, status, config_json,
                          result_json, progress_json, pipeline_json, error,
                          created_at, updated_at, archived_at
                   FROM calibration_history WHERE id = ?""",
                (experiment_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown run: {experiment_id}")
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "kind": row["kind"],
            "corpus_name": row["corpus_name"],
            "status": row["status"],
            "config": json.loads(row["config_json"]),
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "progress": (json.loads(row["progress_json"]) if row["progress_json"] else None),
            "pipeline_snapshot": (
                json.loads(row["pipeline_json"]) if row["pipeline_json"] else None
            ),
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "archived_at": row["archived_at"],
            "archived": True,
        }

    def _update_result(
        self,
        experiment_id: str,
        *,
        status: str,
        error: str | None = None,
        **changes: Any,
    ) -> None:
        requested_status = status
        while True:
            run = self.store.get_run(experiment_id)
            current_status = str(run["status"])
            if (
                current_status in TERMINAL_EXPERIMENT_STATUSES
                and requested_status != current_status
            ):
                return
            target_status = requested_status
            if current_status in {"pause_requested", "cancel_requested"} and target_status not in {
                "paused",
                "cancelled",
                "failed",
            }:
                target_status = current_status
            result = dict(run.get("result") or {})
            result.update(changes)
            progress = result.get("progress")
            if isinstance(progress, Mapping):
                progress = dict(progress)
                progress["status"] = target_status
                if target_status == "pause_requested" and requested_status != target_status:
                    progress["message"] = "Pausa solicitada; cerrando el checkpoint actual"
                elif target_status == "cancel_requested" and requested_status != target_status:
                    progress["message"] = "Cancelación solicitada; conservando checkpoints"
                result["progress"] = progress
            if self.store.update_run(
                experiment_id,
                target_status,
                result=result,
                error=error,
                expected_status=current_status,
            ):
                return

    def _set_progress(
        self,
        experiment_id: str,
        status: str,
        phase: str,
        message: str,
    ) -> None:
        experiment = self.get(experiment_id)
        plan = ExperimentPlan.model_validate(experiment["plan"])
        progress = self._progress_snapshot(
            experiment_id,
            plan,
            status=status,
            phase=phase,
            message=message,
        )
        self._update_result(
            experiment_id,
            status=status,
            progress=progress.model_dump(mode="json"),
        )
        self.campaign_store.append_event(
            experiment_id, "phase_changed", {"status": status, "phase": phase}
        )

    def _check_control(self, experiment_id: str) -> None:
        run = self.store.get_run(experiment_id)
        status = str(run["status"])
        if status == "cancel_requested":
            raise _CampaignCancelled
        if status in {"pause_requested", "paused"}:
            if status == "pause_requested":
                result = dict(run.get("result") or {})
                current = result.get("progress") or {}
                plan = ExperimentPlan.model_validate(result["plan"])
                progress = self._progress_snapshot(
                    experiment_id,
                    plan,
                    status="paused",
                    phase=str(current.get("phase", "baseline")),
                    message="Campaña pausada; los checkpoints están listos para reanudar",
                )
                self._update_result(
                    experiment_id,
                    status="paused",
                    progress=progress.model_dump(mode="json"),
                )
                self.campaign_store.append_event(experiment_id, "paused", {})
            raise _CampaignPaused

    def _reconcile_candidate_budget(
        self,
        experiment_id: str,
        plan: ExperimentPlan,
        request: ExperimentRequest,
    ) -> dict[str, Any]:
        run = self.store.get_run(experiment_id)
        result = dict(run.get("result") or {})
        previous = result.get("candidate_budget")
        previous_strategies = (
            dict(previous.get("strategies") or {})
            if isinstance(previous, Mapping)
            and previous.get("version") == CANDIDATE_BUDGET_VERSION
            else {}
        )
        first_trials = self.campaign_store.list_candidate_trials(experiment_id)
        trials_by_strategy: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for trial in first_trials:
            trials_by_strategy[str(trial.get("strategy_id"))].append(trial)
        proposed_sources = {
            str(event.get("payload", {}).get("candidate_id")): str(
                event.get("payload", {}).get("source") or "advisor"
            )
            for event in self.campaign_store.list_events(experiment_id)
            if event.get("event_type") in {"candidate_proposed", "candidate_reserved"}
            and event.get("payload", {}).get("candidate_id")
        }
        initial_limit = (
            1
            if plan.mode == "baseline"
            else max(1, math.ceil(plan.limits.max_candidates_per_strategy / 2))
        )
        strategy_budgets: dict[str, Any] = {}
        all_excluded: list[dict[str, Any]] = []
        for strategy_id in plan.strategies:
            generated = generate_candidates(
                strategy_id,
                self._baseline_config(request.calibration, strategy_id),
                initial_limit,
                plan.seed,
            )
            baseline = generated[0]
            first_by_id = {
                str(trial["candidate_id"]): trial
                for trial in trials_by_strategy.get(strategy_id, [])
            }
            existing = previous_strategies.get(strategy_id)
            existing_eligible = (
                list(existing.get("eligible") or [])
                if isinstance(existing, Mapping)
                else []
            )
            existing_excluded = (
                list(existing.get("excluded") or [])
                if isinstance(existing, Mapping)
                else []
            )
            existing_excluded_ids = {
                str(entry.get("candidate_id"))
                for entry in existing_excluded
                if isinstance(entry, Mapping) and entry.get("candidate_id")
            }
            eligible: list[dict[str, Any]] = [
                {
                    "slot": 1,
                    "candidate_id": baseline.candidate_id,
                    "parameters": baseline.parameters,
                    "source": "baseline",
                    "first_trial_sequence": (
                        first_by_id.get(baseline.candidate_id) or {}
                    ).get("first_trial_sequence"),
                }
            ]
            seen = {baseline.candidate_id}

            for entry in sorted(
                (value for value in existing_eligible if isinstance(value, Mapping)),
                key=lambda value: int(value.get("slot", 2**31 - 1)),
            ):
                identifier = str(entry.get("candidate_id", ""))
                trial = first_by_id.get(identifier) or {}
                self._append_candidate_budget_entry(
                    strategy_id,
                    identifier,
                    entry.get("parameters") or trial.get("parameters") or {},
                    str(entry.get("source") or proposed_sources.get(identifier) or "grid"),
                    trial.get("first_trial_sequence", entry.get("first_trial_sequence")),
                    eligible,
                    seen,
                    plan.limits.max_candidates_per_strategy,
                )
            for trial in trials_by_strategy.get(strategy_id, []):
                identifier = str(trial["candidate_id"])
                if identifier in existing_excluded_ids:
                    continue
                self._append_candidate_budget_entry(
                    strategy_id,
                    identifier,
                    trial.get("parameters") or {},
                    proposed_sources.get(identifier, "grid"),
                    trial.get("first_trial_sequence"),
                    eligible,
                    seen,
                    plan.limits.max_candidates_per_strategy,
                )
            known = {
                *first_by_id,
                *seen,
                *(
                    str(entry.get("candidate_id"))
                    for entry in existing_excluded
                    if isinstance(entry, Mapping)
                ),
            }
            for candidate in generated[1:]:
                if len(eligible) >= initial_limit or candidate.candidate_id in known:
                    continue
                self._append_candidate_budget_entry(
                    strategy_id,
                    candidate.candidate_id,
                    candidate.parameters,
                    candidate.source,
                    None,
                    eligible,
                    seen,
                    plan.limits.max_candidates_per_strategy,
                )
                known.add(candidate.candidate_id)

            excluded_by_id: dict[str, dict[str, Any]] = {
                str(entry.get("candidate_id")): dict(entry)
                for entry in existing_excluded
                if isinstance(entry, Mapping) and entry.get("candidate_id")
            }
            for trial in trials_by_strategy.get(strategy_id, []):
                identifier = str(trial["candidate_id"])
                if identifier in seen:
                    continue
                excluded_by_id[identifier] = {
                    "candidate_id": identifier,
                    "parameters": trial.get("parameters") or {},
                    "source": proposed_sources.get(identifier, "grid"),
                    "first_trial_sequence": trial.get("first_trial_sequence"),
                    "reason": CANDIDATE_EXCLUSION_REASON,
                }
            excluded = sorted(
                excluded_by_id.values(),
                key=lambda value: (
                    int(value.get("first_trial_sequence") or 2**63 - 1),
                    str(value.get("candidate_id")),
                ),
            )
            all_excluded.extend(
                {**entry, "strategy_id": strategy_id} for entry in excluded
            )
            strategy_budgets[strategy_id] = {
                "baseline_candidate_id": baseline.candidate_id,
                "eligible": eligible,
                "excluded": excluded,
            }
        budget = {
            "version": CANDIDATE_BUDGET_VERSION,
            "max_candidates_per_strategy": plan.limits.max_candidates_per_strategy,
            "order_basis": (
                "baseline_slot_1_then_persisted_slots_or_campaign_trials_rowid_first_seen"
            ),
            "strategies": strategy_budgets,
            "excluded_candidates": all_excluded,
        }
        if previous != budget:
            self._update_result(
                experiment_id,
                status=str(run["status"]),
                candidate_budget=budget,
            )
            self.campaign_store.append_event(
                experiment_id,
                "candidate_budget_reconciled",
                {
                    "max_candidates_per_strategy": plan.limits.max_candidates_per_strategy,
                    "eligible_candidate_ids": {
                        strategy_id: [
                            entry["candidate_id"] for entry in value["eligible"]
                        ]
                        for strategy_id, value in strategy_budgets.items()
                    },
                    "excluded_candidates": all_excluded,
                    "reason": CANDIDATE_EXCLUSION_REASON if all_excluded else None,
                },
            )
        return budget

    @staticmethod
    def _append_candidate_budget_entry(
        strategy_id: str,
        identifier: str,
        parameters: Mapping[str, Any],
        source: str,
        first_sequence: object,
        eligible: list[dict[str, Any]],
        seen: set[str],
        limit: int,
    ) -> bool:
        if identifier in seen or len(eligible) >= limit:
            return False
        canonical = canonicalize_candidate(strategy_id, parameters)
        if candidate_id(strategy_id, canonical) != identifier:
            return False
        eligible.append(
            {
                "slot": len(eligible) + 1,
                "candidate_id": identifier,
                "parameters": canonical,
                "source": source if source in {"grid", "advisor"} else "grid",
                "first_trial_sequence": first_sequence,
            }
        )
        seen.add(identifier)
        return True

    def _candidate_groups(
        self,
        experiment_id: str,
        plan: ExperimentPlan,
        request: ExperimentRequest,
    ) -> dict[str, list[ExperimentCandidate]]:
        budget = self._reconcile_candidate_budget(experiment_id, plan, request)
        return {
            strategy_id: [
                ExperimentCandidate(
                    candidate_id=str(entry["candidate_id"]),
                    strategy_id=strategy_id,
                    parameters=dict(entry["parameters"]),
                    source=str(entry["source"]),  # type: ignore[arg-type]
                )
                for entry in budget["strategies"][strategy_id]["eligible"]
            ]
            for strategy_id in plan.strategies
        }

    def _eligible_candidate_ids(self, experiment_id: str) -> set[str] | None:
        result = self.store.get_run(experiment_id).get("result") or {}
        budget = result.get("candidate_budget")
        if not isinstance(budget, Mapping):
            return None
        return {
            str(entry["candidate_id"])
            for strategy in dict(budget.get("strategies") or {}).values()
            if isinstance(strategy, Mapping)
            for entry in strategy.get("eligible", [])
            if isinstance(entry, Mapping) and entry.get("candidate_id")
        }

    def _reserve_candidate(
        self,
        experiment_id: str,
        plan: ExperimentPlan,
        candidate: ExperimentCandidate,
    ) -> bool:
        run = self.store.get_run(experiment_id)
        result = dict(run.get("result") or {})
        budget = dict(result.get("candidate_budget") or {})
        strategies = dict(budget.get("strategies") or {})
        strategy = dict(strategies.get(candidate.strategy_id) or {})
        eligible = [dict(entry) for entry in strategy.get("eligible", [])]
        excluded = [dict(entry) for entry in strategy.get("excluded", [])]
        known_ids = {
            str(entry.get("candidate_id")) for entry in [*eligible, *excluded]
        }
        if (
            candidate.candidate_id in known_ids
            or len(eligible) >= plan.limits.max_candidates_per_strategy
        ):
            return False
        slot = len(eligible) + 1
        eligible.append(
            {
                "slot": slot,
                "candidate_id": candidate.candidate_id,
                "parameters": candidate.parameters,
                "source": candidate.source,
                "first_trial_sequence": None,
            }
        )
        strategy["eligible"] = eligible
        strategy.setdefault("excluded", excluded)
        strategies[candidate.strategy_id] = strategy
        budget["strategies"] = strategies
        self._update_result(
            experiment_id,
            status=str(run["status"]),
            candidate_budget=budget,
        )
        self.campaign_store.append_event(
            experiment_id,
            "candidate_reserved",
            {
                "candidate_id": candidate.candidate_id,
                "strategy_id": candidate.strategy_id,
                "source": candidate.source,
                "slot": slot,
            },
        )
        return True

    @staticmethod
    def _max_trial_count(plan: ExperimentPlan) -> int:
        if plan.mode == "baseline":
            return len(plan.strategies)
        total = len(plan.strategies) * 2 * plan.limits.max_candidates_per_strategy
        if plan.mode == "statistical":
            total += 2 * plan.limits.final_repetitions
        return total

    @staticmethod
    def _hypothesis(candidate: ExperimentCandidate) -> str:
        if candidate.source == "baseline":
            return "Medir la configuración inicial congelada como línea base."
        if candidate.source == "advisor":
            return "Evaluar el único refinamiento acotado propuesto por el asesor."
        return "Explorar una configuración válida del espacio de búsqueda congelado."

    def _progress_snapshot(
        self,
        experiment_id: str,
        plan: ExperimentPlan,
        *,
        status: str,
        phase: str,
        message: str,
    ) -> ExperimentProgress:
        current = self.get(experiment_id).get("progress") or {}
        trials = self.campaign_store.list_trials(experiment_id)
        activity_trials = self.campaign_store.list_trials(
            experiment_id, order_by_activity=True
        )
        observations_by_trial = self.campaign_store.observation_counts_by_trial(
            experiment_id
        )
        trial_ordinals = {
            str(trial["trial_id"]): ordinal
            for ordinal, trial in enumerate(trials, start=1)
        }
        trials_by_strategy: dict[str, list[dict[str, Any]]] = defaultdict(list)
        activity_by_strategy: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for trial in trials:
            trials_by_strategy[str(trial["strategy_id"])].append(trial)
        for trial in activity_trials:
            activity_by_strategy[str(trial["strategy_id"])].append(trial)

        running_trial = next(
            (
                trial
                for trial in reversed(activity_trials)
                if trial.get("status") == "running"
            ),
            None,
        )
        latest_campaign_trial = running_trial or (
            activity_trials[-1] if activity_trials else None
        )
        campaign_is_final = status in TERMINAL_EXPERIMENT_STATUSES
        strategy_progress: list[ExperimentStrategyProgress] = []
        for strategy_id in plan.strategies:
            strategy_trials = trials_by_strategy.get(strategy_id, [])
            strategy_activity = activity_by_strategy.get(strategy_id, [])
            strategy_running = next(
                (
                    trial
                    for trial in reversed(strategy_activity)
                    if trial.get("status") == "running"
                ),
                None,
            )
            latest = strategy_running or (
                strategy_activity[-1] if strategy_activity else None
            )
            statuses = {str(trial.get("status", "pending")) for trial in strategy_trials}
            latest_status = str(latest.get("status", "pending")) if latest else None
            completed_trials = sum(
                1 for trial in strategy_trials if trial.get("status") == "completed"
            )
            if "running" in statuses:
                strategy_status = "running"
            elif latest_status == "failed":
                strategy_status = "failed"
            elif status == "cancelled":
                strategy_status = (
                    "completed" if latest_status == "completed" else "cancelled"
                )
            elif status == "failed":
                strategy_status = (
                    "completed" if latest_status == "completed" else "failed"
                )
            elif latest_status == "cancelled":
                strategy_status = "cancelled"
            elif completed_trials:
                strategy_status = "completed"
            elif campaign_is_final:
                strategy_status = "cancelled"
            else:
                strategy_status = "pending"

            latest_progress = None
            if latest is not None:
                latest_id = str(latest["trial_id"])
                latest_progress = ExperimentTrialProgress(
                    trial_id=latest_id,
                    candidate_id=str(latest["candidate_id"]),
                    phase=str(latest.get("phase", "exploration")),  # type: ignore[arg-type]
                    ordinal=trial_ordinals[latest_id],
                    status=str(latest.get("status", "pending")),  # type: ignore[arg-type]
                    completed_queries=observations_by_trial.get(latest_id, 0),
                    total_queries=len(latest.get("query_ids") or []),
                    error=latest.get("error"),
                )
            strategy_progress.append(
                ExperimentStrategyProgress(
                    strategy_id=strategy_id,
                    status=strategy_status,  # type: ignore[arg-type]
                    is_final=(
                        campaign_is_final
                        or phase in {"sensitivity", "report"}
                        or (
                            plan.mode == "baseline"
                            and strategy_status
                            in {"completed", "failed", "cancelled"}
                        )
                    ),
                    completed_trials=completed_trials,
                    total_trials=len(strategy_trials),
                    completed_queries=sum(
                        observations_by_trial.get(str(trial["trial_id"]), 0)
                        for trial in strategy_trials
                    ),
                    total_queries=sum(
                        len(trial.get("query_ids") or []) for trial in strategy_trials
                    ),
                    latest_trial=latest_progress,
                )
            )

        legacy_completed_queries = 0
        legacy_total_queries = 0
        if latest_campaign_trial is not None:
            latest_campaign_trial_id = str(latest_campaign_trial["trial_id"])
            legacy_completed_queries = observations_by_trial.get(
                latest_campaign_trial_id, 0
            )
            legacy_total_queries = len(latest_campaign_trial.get("query_ids") or [])
        completed_query_evaluations = sum(observations_by_trial.values())
        return ExperimentProgress(
            experiment_id=experiment_id,
            status=status,  # type: ignore[arg-type]
            phase=phase,  # type: ignore[arg-type]
            completed_trials=sum(
                1 for trial in trials if trial.get("status") == "completed"
            ),
            total_trials=self._max_trial_count(plan),
            completed_queries=legacy_completed_queries,
            total_queries=legacy_total_queries,
            active_strategy_id=(
                str(running_trial["strategy_id"]) if running_trial is not None else None
            ),
            active_trial_id=(
                str(running_trial["trial_id"]) if running_trial is not None else None
            ),
            completed_query_evaluations=completed_query_evaluations,
            max_query_evaluations=max(
                completed_query_evaluations,
                plan.budget.max_query_evaluations,
                int(current.get("max_query_evaluations", 0)),
            ),
            strategy_progress=strategy_progress,
            message=message,
        )

    def _refresh_trial_progress(self, experiment_id: str, plan: ExperimentPlan) -> None:
        experiment = self.get(experiment_id)
        current = experiment.get("progress") or {}
        progress = self._progress_snapshot(
            experiment_id,
            plan,
            status=str(experiment["status"]),
            phase=str(current.get("phase", "baseline")),
            message=str(current.get("message", "Ejecutando campaña")),
        )
        self._update_result(
            experiment_id,
            status=str(experiment["status"]),
            progress=progress.model_dump(mode="json"),
        )

    def _enforce_resource_budget(self, experiment_id: str, plan: ExperimentPlan) -> None:
        # ponytail: campaigns are bounded to 100 questions and eight candidates per
        # strategy, so a checkpoint scan keeps idempotent accounting simple. Replace
        # with persisted counters if campaign limits grow by an order of magnitude.
        observations = self.campaign_store.list_observations(experiment_id)
        tokens = sum(
            int(row.get("input_tokens", 0)) + int(row.get("output_tokens", 0))
            for row in observations
        )
        remote_calls = sum(int(float(row.get("remote_calls", 0))) for row in observations)
        run = self.store.get_run(experiment_id)
        proposals = (run.get("result") or {}).get("advisor_proposals", {})
        approved = [
            value for value in proposals.values() if value.get("status") in {"approved", "applied"}
        ]
        token_limit = plan.budget.max_tokens + sum(
            int(value.get("budget_delta", {}).get("max_tokens", 0)) for value in approved
        )
        call_limit = plan.budget.max_remote_calls + sum(
            int(value.get("budget_delta", {}).get("max_remote_calls", 0)) for value in approved
        )
        if tokens > token_limit:
            raise _CampaignBudgetExceeded(
                f"La campaña alcanzó el límite aprobado de {token_limit} tokens"
            )
        if remote_calls > call_limit:
            raise _CampaignBudgetExceeded(
                f"La campaña alcanzó el límite aprobado de {call_limit} llamadas remotas"
            )

    @staticmethod
    def _proposal_budget_delta(
        plan: ExperimentPlan, proposal: Mapping[str, Any]
    ) -> dict[str, int | float]:
        strategy_id = str(proposal["strategy_id"])
        parameters = proposal["parameters"]
        evaluations = len(plan.tuning_query_ids) + (
            len(plan.holdout_query_ids) * plan.limits.final_repetitions
            if plan.mode == "statistical"
            else 0
        )
        profile = STRATEGIES[strategy_id]
        if profile.agentic:
            token_cap = int(parameters["agentic_token_budget"]) + 3_000
            call_cap = 2 * (int(parameters["agentic_max_tool_calls"]) + 1)
            seconds_per_query = float(parameters["agentic_timeout_seconds"])
        else:
            token_cap = 128_000
            call_cap = 3 if profile.remote_context else 2
            seconds_per_query = 30.0
        return {
            "query_evaluations": evaluations,
            "max_tokens": evaluations * token_cap,
            "max_remote_calls": evaluations * call_cap,
            "estimated_duration_seconds": evaluations * seconds_per_query,
        }

    def _finish_without_winner(
        self, experiment_id: str, plan: ExperimentPlan, reason: str
    ) -> dict[str, Any]:
        trials = self.campaign_store.list_trials(experiment_id)
        use_case_context = self._resolved_report_context(experiment_id, plan)
        report = ExperimentReport(
            experiment_id=experiment_id,
            status="incomplete",
            executive_recommendation="No se pudo declarar una configuración ganadora.",
            confidence="descriptive",
            inconclusive=True,
            limitations=[reason],
            use_case_context=use_case_context,
            stop_reason=reason,
            provenance={"plan_hash": plan.plan_hash},
            narrative=(
                "El resultado determinista conserva la evidencia disponible sin inventar "
                "un ganador."
            ),
            evidence_packet={
                "plan": self._plan_payload(plan),
                "trials": trials,
                "reason": reason,
                "use_case_context": use_case_context.model_dump(mode="json"),
            },
        )
        progress = self._progress_snapshot(
            experiment_id,
            plan,
            status="incomplete",
            phase="report",
            message="Campaña finalizada sin ganador factible",
        )
        self._update_result(
            experiment_id,
            status="incomplete",
            report=report.model_dump(mode="json"),
            trials=trials,
            progress=progress.model_dump(mode="json"),
        )
        self.campaign_store.append_event(experiment_id, "incomplete", {"reason": reason})
        return self.get(experiment_id)

    def _bootstrap_for(
        self,
        experiment_id: str,
        selected: object,
        alternative: object,
        statistical: bool,
        *,
        seed: int,
    ) -> dict[str, Any] | None:
        if not statistical or not selected or not alternative:
            return None
        left = self.campaign_store.list_observations(
            experiment_id, candidate_id=str(selected), split="holdout"
        )
        right = self.campaign_store.list_observations(
            experiment_id, candidate_id=str(alternative), split="holdout"
        )
        return paired_bootstrap(left, right, samples=1_000, seed=seed)

    @staticmethod
    def _confidence(mode: str, bootstrap: Mapping[str, Any] | None, alternative: object) -> str:
        if mode != "statistical":
            return "descriptive"
        if alternative is None or bootstrap is None:
            return "low"
        if bootstrap.get("inconclusive"):
            return "low"
        paired = int(bootstrap.get("paired_queries", 0))
        return "high" if paired >= 30 else "medium" if paired >= 15 else "low"

    @staticmethod
    def _limitations(mode: str, metrics: Sequence[ExperimentStrategyMetrics]) -> list[str]:
        limitations: list[str] = []
        if mode == "baseline":
            limitations.append("Menos de 15 preguntas: solo se informa una línea base descriptiva.")
        elif mode == "exploratory":
            limitations.append(
                "Entre 15 y 29 preguntas: la optimización es exploratoria y no permite "
                "declarar un ganador fuerte."
            )
        if any(metric.correctness is None for metric in metrics):
            limitations.append("Algunas respuestas no tienen puntuación de correctness del juez.")
        if any(metric.failure_rate > 0 for metric in metrics):
            limitations.append("Hubo fallos parciales; se reflejan en estabilidad y ranking.")
        if all(metric.repeatability is None for metric in metrics):
            limitations.append("No hubo repeticiones suficientes para estimar repetibilidad.")
        return limitations

    def _recommend_by_question_type(
        self, experiment_id: str, calibration: CalibrationRequest
    ) -> dict[str, Any]:
        observations = self._full_tuning_observations(experiment_id)
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for observation in observations:
            grouped[str(observation.get("question_type") or "unknown")].append(observation)
        recommendations: dict[str, Any] = {}
        for question_type, rows in sorted(grouped.items()):
            unique_queries = {str(row["query_id"]) for row in rows}
            failure_count = sum(1 for row in rows if row.get("error"))
            execution_summary = {
                "selection_split": "tuning",
                "observation_count": len(rows),
                "successful_observation_count": len(rows) - failure_count,
                "failure_count": failure_count,
                "failure_rate": failure_count / len(rows),
            }
            by_candidate: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                by_candidate[str(row["candidate_id"])].append(row)
            metrics = [
                aggregate_observations(
                    str(candidate_rows[0]["strategy_id"]),
                    candidate_rows,
                    identifier,
                )
                for identifier, candidate_rows in sorted(by_candidate.items())
            ]
            decision = select_candidate(
                [metric for metric in metrics if metric.failure_rate < 1],
                calibration.weights,
                calibration.max_p95_ms,
            )
            selected = decision.get("candidate_id")
            alternative = decision.get("alternative_candidate_id")
            scores = decision["scores"]
            observed_strategies = sorted({
                metric.strategy_id for metric in metrics
                if selected and scores.get(metric.candidate_id) == scores[selected]
            })
            bootstrap = (
                paired_bootstrap(
                    by_candidate[str(selected)],
                    by_candidate[str(alternative)],
                    samples=1_000,
                    seed=0,
                )
                if len(unique_queries) >= 5 and selected and alternative
                else None
            )
            supported = (
                len(unique_queries) >= 10
                and bootstrap is not None
                and not bootstrap.get("inconclusive")
            )
            recommendations[question_type] = {
                **execution_summary,
                "query_count": len(unique_queries),
                "evidence_level": "supported" if supported else "descriptive",
                "classification": (
                    "recomendación respaldada"
                    if supported
                    else "resultado inconcluso"
                    if len(unique_queries) >= 10
                    else "resultado descriptivo"
                ),
                "observed_candidate_id": selected,
                "observed_strategy_ids": observed_strategies,
                "eligible_strategy_count": len({
                    metric.strategy_id for metric in metrics if metric.candidate_id in scores
                }),
                "recommended_candidate_id": selected if supported else None,
                "recommended_strategy_id": (
                    decision.get("strategy_id") if supported else None
                ),
                "alternative_candidate_id": alternative,
                "bootstrap": bootstrap,
            }
        return recommendations

    @staticmethod
    def _when_to_use(
        metrics: Sequence[ExperimentStrategyMetrics],
        context: UseCaseContext,
    ) -> dict[str, list[str]]:
        output: dict[str, list[str]] = defaultdict(list)
        for metric in metrics:
            context_line = (
                f"[contexto del usuario] {context.normalized_summary}"
                if context.origin == "user"
                else f"[ejemplo inferido] {context.normalized_summary}"
            )
            if context_line not in output[metric.strategy_id]:
                output[metric.strategy_id].append(context_line)
            quality = quality_score(metric)
            if quality is not None:
                output[metric.strategy_id].append(
                    f"[evidencia medida] Calidad agregada {quality:.3f} en "
                    f"{metric.observation_count} observaciones."
                )
            output[metric.strategy_id].append(
                f"[evidencia medida] Latencia p95 {metric.latency_p95_ms:.0f} ms y coste proxy "
                f"{metric.cost_proxy:.2f}."
            )
            if metric.repeatability is not None:
                output[metric.strategy_id].append(
                    f"[evidencia medida] Repetibilidad {metric.repeatability:.3f} "
                    "en la validación final."
                )
        return dict(output)

    @staticmethod
    def _when_to_avoid(
        metrics: Sequence[ExperimentStrategyMetrics],
        context: UseCaseContext,
    ) -> dict[str, list[str]]:
        output: dict[str, list[str]] = defaultdict(list)
        for metric in metrics:
            reasons: list[str] = []
            if metric.failure_rate > 0:
                reasons.append(
                    f"[evidencia medida] Tasa de fallo {metric.failure_rate:.1%}."
                )
            if metric.external_context_chars > 0:
                reasons.append(
                    f"[evidencia medida] Expone en promedio "
                    f"{metric.external_context_chars:.0f} caracteres "
                    "a proveedores externos."
                )
            if metric.average_remote_calls > 0:
                reasons.append(
                    f"[evidencia medida] Usa {metric.average_remote_calls:.2f} "
                    "llamadas remotas por consulta."
                )
            if not reasons:
                source = "contexto del usuario" if context.origin == "user" else "ejemplo inferido"
                reasons.append(
                    f"[{source}] Evitar cuando sus trade-offs de latencia o calidad "
                    "no coincidan con los pesos congelados."
                )
            output[metric.strategy_id].extend(reasons)
        return dict(output)

    @staticmethod
    def _report_markdown(report: Mapping[str, Any]) -> str:
        def block(value: object) -> str:
            return (
                "```json\n"
                + json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n```"
            )

        limitations = report.get("limitations") or []
        limitation_lines = "\n".join(f"- {item}" for item in limitations) or "- Ninguna"
        return (
            "\n\n".join(
                (
                    f"# Informe de calibración {report.get('experiment_id', '')}",
                    str(report.get("executive_recommendation", "")),
                    f"**Confianza:** {report.get('confidence', 'descriptive')}",
                    "## Mejor configuración por estrategia\n\n"
                    + block(
                        report.get("best_configurations") or report.get("best_by_strategy", {})
                    ),
                    "## Comparación con la alternativa\n\n" + block(report.get("comparison", {})),
                    "## Frente Pareto\n\n" + block(report.get("pareto_front", [])),
                    "## Sensibilidad de pesos\n\n" + block(report.get("sensitivity", {})),
                    "## Cuándo usar\n\n" + block(report.get("when_to_use", {})),
                    "## Cuándo evitar\n\n" + block(report.get("when_to_avoid", {})),
                    "## Limitaciones\n\n" + limitation_lines,
                    "## Interpretación del asesor\n\n" + str(report.get("narrative", "")),
                    "## Proveniencia\n\n" + block(report.get("provenance", {})),
                )
            )
            + "\n"
        )
