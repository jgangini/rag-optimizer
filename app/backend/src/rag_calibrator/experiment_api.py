from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, field_validator, model_validator

from rag_calibrator.experiment_models import (
    ApplyRecommendationsRequest,
    ApplyRecommendationsResponse,
    ExperimentRequest,
    UseCaseAnalysis,
    UseCaseAnalysisRequest,
)
from rag_calibrator.providers import ProviderUnavailable

experiment_router = APIRouter(prefix="/api", tags=["calibration-experiments"])


class ExperimentApprovalRequest(BaseModel):
    plan_hash: str = Field(min_length=1)


class ExperimentAdvisorMessageRequest(BaseModel):
    message: str | None = Field(default=None, min_length=1, max_length=500)
    report_ids: list[str] | None = Field(default=None, min_length=1, max_length=3)
    proposal_id: str | None = Field(default=None, min_length=1)
    decision: Literal["approve", "reject"] | None = None

    @field_validator("report_ids")
    @classmethod
    def unique_report_ids(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("Report ids must be non-empty")
        if len(normalized) != len(set(normalized)):
            raise ValueError("Report ids must be unique")
        return normalized

    @model_validator(mode="after")
    def message_or_decision(self) -> ExperimentAdvisorMessageRequest:
        has_message = self.message is not None
        has_decision = self.proposal_id is not None or self.decision is not None
        if has_message == has_decision or (self.proposal_id is None) != (self.decision is None):
            raise ValueError("Send either a message or one complete proposal decision")
        if has_decision and self.report_ids:
            raise ValueError("Report ids are only valid with an advisor message")
        return self


def _detail(error: Exception) -> str:
    return str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error)


def _service(request: Request):
    return request.app.state.experiments


def _raise_api_error(error: Exception) -> None:
    if isinstance(error, KeyError):
        raise HTTPException(status_code=404, detail=_detail(error)) from error
    if isinstance(error, ProviderUnavailable):
        raise HTTPException(status_code=503, detail=str(error)) from error
    raise HTTPException(status_code=409, detail=str(error)) from error


@experiment_router.post(
    "/projects/{project_id}/calibration-experiments",
    status_code=status.HTTP_201_CREATED,
)
def plan_experiment(
    project_id: str, payload: ExperimentRequest, request: Request
) -> dict[str, Any]:
    try:
        return _service(request).plan(project_id, payload)
    except (KeyError, ValueError, ProviderUnavailable) as exc:
        _raise_api_error(exc)


@experiment_router.delete("/calibration-experiments/{experiment_id}/advisor/messages")
def clear_experiment_advisor_messages(
    experiment_id: str,
    request: Request,
) -> dict[str, int]:
    try:
        return _service(request).clear_advisor_messages(experiment_id)
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)


@experiment_router.post(
    "/projects/{project_id}/calibration-experiments/context-analysis",
    response_model=UseCaseAnalysis,
)
def analyze_experiment_context(
    project_id: str,
    payload: UseCaseAnalysisRequest,
    request: Request,
) -> UseCaseAnalysis | dict[str, Any]:
    try:
        return _service(request).analyze_use_case(project_id, payload)
    except (KeyError, ValueError, ProviderUnavailable) as exc:
        _raise_api_error(exc)


@experiment_router.get("/projects/{project_id}/calibration-experiments")
def list_project_experiments(project_id: str, request: Request) -> list[dict[str, Any]]:
    try:
        return _service(request).list(project_id=project_id)
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)


@experiment_router.get("/calibration-experiments")
def list_experiments(request: Request) -> list[dict[str, Any]]:
    return _service(request).list()


@experiment_router.get("/calibration-experiments/{experiment_id}")
def get_experiment(experiment_id: str, request: Request) -> dict[str, Any]:
    try:
        return _service(request).get(experiment_id)
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)


@experiment_router.get("/calibration-experiments/{experiment_id}/observations")
def get_experiment_observations(
    experiment_id: str, request: Request
) -> list[dict[str, Any]]:
    try:
        service = _service(request)
        experiment = service.get(experiment_id)
        if experiment.get("experiment_id") != experiment_id:
            raise ValueError("Experiment identity mismatch")
        rows = service.campaign_store.list_observations(experiment_id)
        if any(row.get("experiment_id") != experiment_id for row in rows):
            raise ValueError("Observation identity mismatch")
        return rows
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)


@experiment_router.post("/calibration-experiments/{experiment_id}/approve")
def approve_experiment(
    experiment_id: str,
    payload: ExperimentApprovalRequest,
    request: Request,
) -> dict[str, Any]:
    try:
        experiment = _service(request).approve(experiment_id, payload.plan_hash)
        if experiment["status"] == "pending":
            request.app.state.job_executor.submit(_service(request).execute, experiment_id)
        return experiment
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)


@experiment_router.post("/calibration-experiments/{experiment_id}/pause")
def pause_experiment(experiment_id: str, request: Request) -> dict[str, Any]:
    try:
        return _service(request).pause(experiment_id)
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)


@experiment_router.post("/calibration-experiments/{experiment_id}/resume")
def resume_experiment(experiment_id: str, request: Request) -> dict[str, Any]:
    try:
        experiment = _service(request).resume(experiment_id)
        if experiment["status"] == "pending":
            request.app.state.job_executor.submit(_service(request).execute, experiment_id)
        return experiment
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)


@experiment_router.post("/calibration-experiments/{experiment_id}/cancel")
def cancel_experiment(experiment_id: str, request: Request) -> dict[str, Any]:
    try:
        return _service(request).cancel(experiment_id)
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)


@experiment_router.post("/calibration-experiments/{experiment_id}/advisor/messages")
def advise_experiment(
    experiment_id: str,
    payload: ExperimentAdvisorMessageRequest,
    request: Request,
) -> dict[str, Any]:
    try:
        if payload.message is not None:
            return _service(request).advise(
                experiment_id,
                payload.message,
                report_ids=payload.report_ids,
            )
        response = _service(request).decide_advisor_proposal(
            experiment_id,
            str(payload.proposal_id),
            str(payload.decision),
        )
        if _service(request).get(experiment_id)["status"] == "pending":
            request.app.state.job_executor.submit(_service(request).execute, experiment_id)
        return response
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)


@experiment_router.post(
    "/calibration-experiments/{experiment_id}/recommendations/apply",
    response_model=ApplyRecommendationsResponse,
)
def apply_experiment_recommendations(
    experiment_id: str,
    payload: ApplyRecommendationsRequest,
    request: Request,
) -> ApplyRecommendationsResponse | dict[str, Any]:
    try:
        return _service(request).apply_recommendations(
            experiment_id,
            payload.recommendation_ids,
        )
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)


@experiment_router.get("/calibration-experiments/{experiment_id}/report")
def export_experiment_report(
    experiment_id: str, request: Request, format: str = "json"
) -> Response:
    if format not in {"json", "markdown"}:
        raise HTTPException(status_code=400, detail="format must be json or markdown")
    try:
        body, media_type = _service(request).render_report(experiment_id, format)
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)
    return Response(content=body, media_type=media_type)


@experiment_router.delete("/calibration-experiments/{experiment_id}")
def delete_experiment(experiment_id: str, request: Request) -> dict[str, str]:
    try:
        _service(request).delete(experiment_id)
    except (KeyError, ValueError) as exc:
        _raise_api_error(exc)
    return {"status": "deleted", "experiment_id": experiment_id}
