from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

PROVIDER_ENVIRONMENT = {
    "openai": "OPENAI_API_KEY",
    "cohere": "COHERE_API_KEY",
}
MAX_ADVISOR_RETRY_LIMIT = 3
DEFAULT_ADVISOR_RETRY_LIMIT = 1


class ProviderSettingsStore:
    """Persist local provider credentials without returning them through the API."""

    def __init__(self, home: Path) -> None:
        self.path = home / "provider-settings.json"
        self.advisor_path = home / "calibration-advisor.json"

    def load(self) -> None:
        for provider, key in self._read().items():
            os.environ[PROVIDER_ENVIRONMENT[provider]] = key

    def status(self) -> dict[str, dict[str, bool | str | None]]:
        return {
            provider: self._status(os.getenv(environment))
            for provider, environment in PROVIDER_ENVIRONMENT.items()
        }

    def update(self, updates: dict[str, str]) -> dict[str, dict[str, bool | str | None]]:
        values = self._read()
        values.update(updates)
        self._write(values)
        for provider, key in updates.items():
            os.environ[PROVIDER_ENVIRONMENT[provider]] = key
        return self.status()

    def advisor_model(self) -> str | None:
        model = self.advisor_settings()["model"]
        return model if isinstance(model, str) else None

    def advisor_settings(self) -> dict[str, str | int | None]:
        value = self._read_advisor()
        retry_limit = value.get("retry_limit")
        return {
            "model": self._model_value(value.get("model")),
            "generation_model": self._model_value(value.get("generation_model")),
            "evaluation_model": self._model_value(value.get("evaluation_model")),
            "retry_limit": (
                retry_limit
                if isinstance(retry_limit, int)
                and not isinstance(retry_limit, bool)
                and 0 <= retry_limit <= MAX_ADVISOR_RETRY_LIMIT
                else DEFAULT_ADVISOR_RETRY_LIMIT
            ),
        }

    def advisor_retry_limit(self) -> int:
        return int(self.advisor_settings()["retry_limit"])

    def update_advisor_settings(self, updates: dict[str, str | int]) -> dict[str, str | int | None]:
        value = self._read_advisor()
        for name, setting in updates.items():
            if name in {"model", "generation_model", "evaluation_model"}:
                selected = self._model_value(setting)
                if selected is None:
                    raise ValueError("Calibration agent model is invalid")
                value[name] = selected
            elif name == "retry_limit":
                if (
                    isinstance(setting, bool)
                    or not isinstance(setting, int)
                    or not 0 <= setting <= MAX_ADVISOR_RETRY_LIMIT
                ):
                    raise ValueError("Calibration agent retry limit is invalid")
                value[name] = setting
            else:
                raise ValueError("Calibration agent setting is unsupported")
        self._write_advisor(value)
        return self.advisor_settings()

    def update_advisor_model(self, model: str) -> str:
        selected = self.update_advisor_settings({"model": model})["model"]
        assert isinstance(selected, str)
        return selected

    def _read_advisor(self) -> dict[str, object]:
        try:
            value = json.loads(self.advisor_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return dict(value) if isinstance(value, dict) else {}

    @staticmethod
    def _model_value(value: object) -> str | None:
        if not isinstance(value, str):
            return None
        selected = value.strip()
        return selected if selected and len(selected) <= 128 else None

    def _write_advisor(self, value: dict[str, object]) -> None:
        self.advisor_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.advisor_path.with_name(
            f".{self.advisor_path.name}.{uuid4().hex}.tmp"
        )
        temporary.write_text(
            json.dumps(value, separators=(",", ":")), encoding="utf-8"
        )
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        temporary.replace(self.advisor_path)

    def _read(self) -> dict[str, str]:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return {
            provider: key
            for provider, key in value.items()
            if provider in PROVIDER_ENVIRONMENT and isinstance(key, str) and key.strip()
        } if isinstance(value, dict) else {}

    def _write(self, values: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        temporary.write_text(json.dumps(values, separators=(",", ":")), encoding="utf-8")
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        temporary.replace(self.path)

    @staticmethod
    def _status(key: str | None) -> dict[str, bool | str | None]:
        if not key:
            return {"configured": False, "masked_key": None}
        return {"configured": True, "masked_key": f"••••{key[-4:]}"}
