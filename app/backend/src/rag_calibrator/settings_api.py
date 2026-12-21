from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, SecretStr, field_validator

from rag_calibrator.experiment_advisor import list_available_models
from rag_calibrator.provider_settings import ProviderSettingsStore
from rag_calibrator.providers import (
    OPENAI_GENERATION_MODEL,
    ProviderUnavailable,
    create_openai_client,
)

settings_router = APIRouter(prefix="/api/settings", tags=["settings"])


class ProviderCredentialStatus(BaseModel):
    configured: bool
    masked_key: str | None = None


class CalibrationAdvisorSettings(BaseModel):
    model: str | None = None
    available_models: list[str]
    generation_model: str
    evaluation_model: str
    retry_limit: int = Field(ge=0, le=3)


class ProviderSettingsResponse(BaseModel):
    openai: ProviderCredentialStatus
    cohere: ProviderCredentialStatus
    calibration_advisor: CalibrationAdvisorSettings


class ProviderSettingsUpdate(BaseModel):
    openai_api_key: SecretStr | None = None
    cohere_api_key: SecretStr | None = None
    calibration_advisor_model: str | None = None
    benchmark_generation_model: str | None = None
    benchmark_evaluation_model: str | None = None
    calibration_advisor_retry_limit: int | None = Field(default=None, ge=0, le=3)

    @field_validator("openai_api_key", "cohere_api_key")
    @classmethod
    def non_blank_secret(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not value.get_secret_value().strip():
            raise ValueError("API key cannot be blank")
        return value

    def values(self) -> dict[str, str]:
        return {
            provider: key.get_secret_value().strip()
            for provider, key in {
                "openai": self.openai_api_key,
                "cohere": self.cohere_api_key,
            }.items()
            if key is not None
        }

    @field_validator(
        "calibration_advisor_model",
        "benchmark_generation_model",
        "benchmark_evaluation_model",
    )
    @classmethod
    def non_blank_model(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Calibration advisor model cannot be blank")
        return value.strip() if value is not None else None

    def advisor_values(self) -> dict[str, str | int]:
        values: dict[str, str | int] = {}
        if self.calibration_advisor_model is not None:
            values["model"] = self.calibration_advisor_model
        if self.benchmark_generation_model is not None:
            values["generation_model"] = self.benchmark_generation_model
        if self.benchmark_evaluation_model is not None:
            values["evaluation_model"] = self.benchmark_evaluation_model
        if self.calibration_advisor_retry_limit is not None:
            values["retry_limit"] = self.calibration_advisor_retry_limit
        return values


def _store(request: Request) -> ProviderSettingsStore:
    return request.app.state.provider_settings


def _settings_payload(
    store: ProviderSettingsStore, *, refresh_models: bool = False
) -> dict[str, object]:
    available = list_available_models(refresh=refresh_models)
    advisor = store.advisor_settings()
    configured = advisor["model"]
    selected = configured or ("gpt-5.5" if "gpt-5.5" in available else None)
    generation_model = (
        advisor["generation_model"] or os.getenv("OPENAI_MODEL") or OPENAI_GENERATION_MODEL
    )
    evaluation_model = (
        advisor["evaluation_model"]
        or os.getenv("RAG_CALIBRATOR_EVAL_MODEL")
        or generation_model
    )
    return {
        **store.status(),
        "calibration_advisor": {
            "model": selected,
            "available_models": available,
            "generation_model": generation_model,
            "evaluation_model": evaluation_model,
            "retry_limit": advisor["retry_limit"],
        },
    }


def _apply_benchmark_models(request: Request, settings: dict[str, object]) -> None:
    advisor = settings["calibration_advisor"]
    assert isinstance(advisor, dict)
    request.app.state.calibration.answerer.model_name = str(advisor["generation_model"])
    request.app.state.calibration.judge.model_name = str(advisor["evaluation_model"])


def _available_models_for_candidate_key(api_key: str | None) -> list[str]:
    if api_key is None:
        return list_available_models()
    try:
        with create_openai_client(api_key, timeout=5.0) as client:
            return list_available_models(client)
    except ProviderUnavailable:
        return []


@settings_router.get("/providers", response_model=ProviderSettingsResponse)
def get_provider_settings(request: Request, refresh_models: bool = False) -> dict[str, object]:
    return _settings_payload(_store(request), refresh_models=refresh_models)


@settings_router.put("/providers", response_model=ProviderSettingsResponse)
def update_provider_settings(
    payload: ProviderSettingsUpdate, request: Request
) -> dict[str, object]:
    store = _store(request)
    values = payload.values()
    advisor_values = payload.advisor_values()
    selected_models = [
        value
        for name, value in advisor_values.items()
        if name in {"model", "generation_model", "evaluation_model"}
    ]
    if selected_models:
        available = _available_models_for_candidate_key(values.get("openai"))
        if any(model not in available for model in selected_models):
            raise HTTPException(
                status_code=400,
                detail="A selected calibration model is not available for this key",
            )
    store.update(values)
    if advisor_values:
        store.update_advisor_settings(advisor_values)
    settings = _settings_payload(store)
    _apply_benchmark_models(request, settings)
    return settings
