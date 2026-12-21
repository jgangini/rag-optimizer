from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from rag_calibrator.experiment_advisor import (
    CANDIDATE_SCHEMA,
    CHAT_SCHEMA,
    MAX_ADVISOR_MESSAGE_CHARS,
    USE_CASE_ANALYSIS_SCHEMA,
    ExperimentAdvisor,
    get_model_catalog,
    list_available_models,
    require_available_model,
)
from rag_calibrator.experiment_models import ExperimentAdvisorResponse
from rag_calibrator.models import CalibrationRequest, CalibrationWeights
from rag_calibrator.providers import ProviderUnavailable


class FakeModels:
    def __init__(self, ids: list[str], *, fail: bool = False) -> None:
        self.ids = ids
        self.fail = fail

    def list(self) -> SimpleNamespace:
        if self.fail:
            raise RuntimeError("catalog unavailable")
        return SimpleNamespace(data=[SimpleNamespace(id=value) for value in self.ids])


class FakeResponses:
    def __init__(self, output: str | list[str]) -> None:
        self.output = output
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        output = self.output.pop(0) if isinstance(self.output, list) else self.output
        return SimpleNamespace(status="completed", output_text=output)


def _client(output: str | list[str] = "{}") -> SimpleNamespace:
    return SimpleNamespace(
        models=FakeModels(["text-embedding-3-small", "gpt-5.5", "gpt-4.1"]),
        responses=FakeResponses(output),
    )


def test_model_catalog_filters_gpt_and_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()

    assert list_available_models(client) == ["gpt-4.1", "gpt-5.5"]
    assert require_available_model("gpt-5.5", client) == "gpt-5.5"
    with pytest.raises(ProviderUnavailable, match="not available"):
        require_available_model("gpt-5.6", client)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert list_available_models() == []
    assert list_available_models(SimpleNamespace(models=FakeModels([], fail=True))) == []


def test_calibration_reuses_recent_settings_catalog_until_refresh_or_key_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "gpt-5.4-mini"
    catalog = FakeModels([model])
    client = SimpleNamespace(models=catalog)
    client.with_options = lambda **_: client
    monkeypatch.setattr(
        "rag_calibrator.experiment_advisor._openai_client", lambda _key: nullcontext(client)
    )
    monkeypatch.setattr("rag_calibrator.experiment_advisor._model_catalog_cache", None)
    monkeypatch.setenv("OPENAI_API_KEY", "test-catalog-key")

    assert list_available_models() == [model]
    catalog.fail = True
    assert get_model_catalog() == [model]
    assert list_available_models(refresh=True) == []
    with pytest.raises(ProviderUnavailable, match="catálogo de OpenAI"):
        get_model_catalog()

    catalog.fail = False
    assert get_model_catalog() == [model]
    catalog.ids = ["gpt-4.1"]
    monkeypatch.setenv("OPENAI_API_KEY", "another-test-catalog-key")
    assert get_model_catalog() == ["gpt-4.1"]


def test_candidate_is_bounded_to_known_ids_and_search_space() -> None:
    output = json.dumps(
        {
            "experiment_id": "exp-1",
            "strategy_id": "hybrid_rrf",
            "hypothesis": "A larger pool may improve recall.",
            "parameters": {
                "top_k": 10,
                "candidate_k": 100,
                "agentic_max_tool_calls": None,
                "agentic_token_budget": None,
            },
            "referenced_trial_ids": ["trial-1", "trial-1"],
        }
    )
    client = _client(output)

    proposal = ExperimentAdvisor("gpt-5.5", client).propose_candidate(
        experiment_id="exp-1",
        strategy_id="hybrid_rrf",
        evidence={"trials": [{"trial_id": "trial-1", "score": 0.5}]},
        search_space={"top_k": [5, 10, 20], "candidate_k": [25, 50, 100]},
        known_trial_ids={"trial-1"},
    )

    assert proposal == {
        "strategy_id": "hybrid_rrf",
        "hypothesis": "A larger pool may improve recall.",
        "parameters": {"top_k": 10, "candidate_k": 100},
        "referenced_trial_ids": ["trial-1"],
    }
    request = client.responses.calls[0]
    assert request["store"] is False
    assert "temperature" not in request
    assert request["text"] == {
        "format": {
            "type": "json_schema",
            "name": "calibration_candidate",
            "strict": True,
            "schema": CANDIDATE_SCHEMA,
        }
    }
    assert '"uniqueItems"' not in json.dumps(CHAT_SCHEMA)


def test_use_case_analysis_only_suggests_weights_or_p95() -> None:
    description = "Prioriza exactitud regulatoria con una respuesta menor a un segundo."
    client = _client(
        json.dumps(
            {
                "normalized_summary": "Asistente regulatorio sensible a exactitud y latencia.",
                "objectives": ["Responder con exactitud"],
                "priority_question_types": ["regulatory"],
                "suggestions": [
                    {
                        "field": "weights.quality",
                        "proposed_value": 0.55,
                        "rationale": "La exactitud es el requisito principal.",
                    },
                    {
                        "field": "weights.cost",
                        "proposed_value": 0.1,
                        "rationale": "El coste cede cinco puntos a la calidad.",
                    },
                    {
                        "field": "max_p95_ms",
                        "proposed_value": 1000,
                        "rationale": "El caso declara un límite de un segundo.",
                    },
                ],
            }
        )
    )

    result = ExperimentAdvisor("gpt-5.5", client).analyze_use_case(
        description=description,
        calibration=CalibrationRequest(
            weights=CalibrationWeights(),
            max_p95_ms=1500,
        ),
    )

    assert result.fallback is False
    assert [item.field for item in result.context.suggestions] == [
        "weights.quality",
        "weights.cost",
        "max_p95_ms",
    ]
    assert result.context.suggestions[0].current_value == 0.5
    assert result.context.suggestions[1].current_value == 0.15
    assert result.context.suggestions[2].current_value == 1500
    request = client.responses.calls[0]
    assert request["store"] is False
    assert request["text"] == {
        "format": {
            "type": "json_schema",
            "name": "calibration_use_case",
            "strict": True,
            "schema": USE_CASE_ANALYSIS_SCHEMA,
        }
    }
    assert description not in str(request["instructions"])
    assert description in str(request["input"])
    assert "relative ranking priority" in str(request["instructions"])
    assert "0.9" in str(request["instructions"])
    assert "0.55 as 55 %" in str(request["instructions"])
    assert "sum exactly to 1" in str(request["instructions"])
    payload = json.loads(str(request["input"]))
    assert payload["decision_weight_definitions"]["stability"] == (
        "Successful execution rate: 1 - failure_rate across evaluated questions."
    )


def test_use_case_analysis_rejects_an_unbalanced_weight_distribution() -> None:
    client = _client(
        json.dumps(
            {
                "normalized_summary": "Caso con prioridad de calidad.",
                "objectives": [],
                "priority_question_types": [],
                "suggestions": [
                    {
                        "field": "weights.quality",
                        "proposed_value": 0.55,
                        "rationale": "Aumentar calidad sin compensación.",
                    }
                ],
            }
        )
    )

    result = ExperimentAdvisor("gpt-5.5", client).analyze_use_case(
        description="Priorizar calidad.", calibration=CalibrationRequest()
    )

    assert result.fallback is True
    assert result.context.suggestions == []


def test_use_case_analysis_retries_an_unverifiable_response_before_fallback() -> None:
    client = _client(
        [
            "not-json",
            json.dumps(
                {
                    "normalized_summary": "Caso verificado en el segundo intento.",
                    "objectives": ["Mantener trazabilidad"],
                    "priority_question_types": ["legal"],
                    "suggestions": [],
                }
            ),
        ]
    )

    result = ExperimentAdvisor(
        "gpt-5.5", client, use_case_retry_limit=1
    ).analyze_use_case(
        description="Priorizar trazabilidad legal.",
        calibration=CalibrationRequest(),
    )

    assert result.fallback is False
    assert result.context.normalized_summary == "Caso verificado en el segundo intento."
    assert len(client.responses.calls) == 2


def test_use_case_analysis_rejects_changes_outside_policy_with_fallback() -> None:
    client = _client(
        json.dumps(
            {
                "normalized_summary": "Caso de prueba.",
                "objectives": [],
                "priority_question_types": [],
                "suggestions": [
                    {
                        "field": "strategies",
                        "proposed_value": 1,
                        "rationale": "No permitido.",
                    }
                ],
            }
        )
    )

    result = ExperimentAdvisor("gpt-5.5", client).analyze_use_case(
        description="Caso de prueba sin secretos.",
        calibration=CalibrationRequest(),
    )

    assert result.fallback is True
    assert result.context.suggestions == []
    assert result.context.normalized_summary == "Caso de prueba sin secretos."


def test_candidate_rejects_unknown_trials_values_and_duplicates() -> None:
    base = {
        "experiment_id": "exp-1",
        "strategy_id": "lexical_bm25",
        "hypothesis": "Try the next bounded value.",
        "parameters": {
            "top_k": 20,
            "candidate_k": None,
            "agentic_max_tool_calls": None,
            "agentic_token_budget": None,
        },
        "referenced_trial_ids": ["invented"],
    }
    advisor = ExperimentAdvisor("gpt-5.5", _client(json.dumps(base)))
    arguments = {
        "experiment_id": "exp-1",
        "strategy_id": "lexical_bm25",
        "evidence": {},
        "search_space": {"top_k": [5, 10, 20]},
        "known_trial_ids": {"trial-1"},
    }

    assert advisor.propose_candidate(**arguments) is None

    base["referenced_trial_ids"] = ["trial-1"]
    advisor.client.responses.output = json.dumps(base)
    assert (
        advisor.propose_candidate(
            **arguments,
            known_candidates=[{"strategy_id": "lexical_bm25", "parameters": {"top_k": 20}}],
        )
        is None
    )


def test_narrative_uses_contract_and_invalid_output_has_deterministic_fallback() -> None:
    client = _client(
        json.dumps(
            {
                "experiment_id": "exp-1",
                "message": "Use BM25 when latency is the priority.",
                "referenced_trial_ids": ["trial-1"],
            }
        )
    )
    advisor = ExperimentAdvisor("gpt-5.5", client)

    response = advisor.narrate_report(
        experiment_id="exp-1",
        evidence={"executive_recommendation": "lexical_bm25"},
        known_trial_ids={"trial-1"},
    )

    assert isinstance(response, ExperimentAdvisorResponse)
    assert response.fallback is False
    assert response.referenced_trial_ids == ["trial-1"]
    instructions = client.responses.calls[-1]["instructions"]
    assert isinstance(instructions, str)
    assert "[contexto del usuario]" in instructions
    assert "[evidencia medida]" in instructions
    assert "[ejemplo inferido]" in instructions

    client.responses.output = "not-json"
    fallback = advisor.narrate_report(
        experiment_id="exp-1",
        evidence={"executive_recommendation": "lexical_bm25"},
        known_trial_ids={"trial-1"},
    )
    assert fallback.fallback is True
    assert "lexical_bm25" in fallback.message
    assert fallback.proposal is None


def test_chat_is_scoped_and_rejects_an_invented_strategy() -> None:
    client = _client(
        json.dumps(
            {
                "experiment_id": "exp-1",
                "message": "I recommend another corpus.",
                "referenced_trial_ids": [],
                "proposal": {
                    "strategy_id": "invented",
                    "hypothesis": "outside scope",
                    "parameters": {
                        "top_k": 5,
                        "candidate_k": None,
                        "agentic_max_tool_calls": None,
                        "agentic_token_budget": None,
                    },
                    "referenced_trial_ids": [],
                },
            }
        )
    )

    response = ExperimentAdvisor("gpt-5.5", client).chat(
        experiment_id="exp-1",
        message="What should I use?",
        evidence={"recommendation": {"recommended_strategy": "lexical_bm25"}},
        known_trial_ids=set(),
        search_spaces={"lexical_bm25": {"top_k": [5, 10, 20]}},
    )

    assert response.fallback is True
    assert response.proposal is None
    assert "lexical_bm25" in response.message
    request = client.responses.calls[0]
    assert "other corpora" in str(request["instructions"])
    assert "Do not use general chat knowledge or the web" in str(request["instructions"])
    assert "Never add a 'Report(s) used' preamble" in str(request["instructions"])
    assert "multiple reports expands the available evidence but never forces" in str(
        request["instructions"]
    )
    assert "unless the user explicitly asks to compare reports" in str(
        request["instructions"]
    )
    assert "Markdown" in str(request["instructions"])
    assert "report_label" in str(request["instructions"])


def test_chat_rejects_messages_over_the_ui_limit() -> None:
    advisor = ExperimentAdvisor("gpt-5.5", _client())

    with pytest.raises(ValueError, match="too long"):
        advisor.chat(
            experiment_id="exp-1",
            message="x" * (MAX_ADVISOR_MESSAGE_CHARS + 1),
            evidence={},
            known_trial_ids=set(),
            search_spaces={},
        )
