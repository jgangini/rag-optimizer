from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from random import randrange
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints

from rag_calibrator.calibration import CalibrationService
from rag_calibrator.corpus_io import iter_rows, schema_descriptor
from rag_calibrator.experiment_api import experiment_router
from rag_calibrator.experiment_service import ExperimentService
from rag_calibrator.models import (
    CalibrationRequest,
    ChatComparisonRequest,
    ChatComparisonResponse,
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationSummary,
    Project,
    RunProgress,
)
from rag_calibrator.provider_settings import ProviderSettingsStore
from rag_calibrator.providers import ProviderUnavailable
from rag_calibrator.services import MAX_ZIP_BYTES, ChatService, ProjectService
from rag_calibrator.settings_api import settings_router
from rag_calibrator.storage import ProjectStore
from rag_calibrator.strategies import STRATEGIES, list_strategies, pipeline_snapshot

# ponytail: one worker keeps model/GPU state serialized for the local single-user MVP;
# replace it with a durable job queue only if multi-user measurements require concurrency.
JOB_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-calibrator")


def _error_detail(exc: Exception) -> str:
    return str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)


class ProjectCreate(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    corpus_path: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ProjectResponse(Project):
    lexical_ready: bool
    dense_ready: bool
    openai_dense_ready: bool


class IndexRequest(BaseModel):
    dense: bool = True
    openai_dense: bool = False
    force: bool = False


class ProjectImportResponse(BaseModel):
    project: ProjectResponse
    job_id: str


class ArtifactPreviewResponse(BaseModel):
    artifact: Literal["queries", "qrels", "corpus"]
    columns: list[dict[str, str]]
    rows: list[dict[str, Any]]
    total_rows: int
    query_ids: list[str]


class BenchmarkQuestionResponse(BaseModel):
    query_id: str
    text: str


class CalibrationSampleResponse(BaseModel):
    evaluation_file: str
    query_count: int


MAX_EVALUATION_SAMPLE_BYTES = 4 * 1024 * 1024
OPENAI_DENSE_STRATEGIES = {"dense_openai", "hybrid_rrf_openai", "agentic_dense"}
calibration_router = APIRouter()


def _artifact_preview_rows(
    corpus_path: Path,
    artifact: Literal["queries", "qrels", "corpus"],
    limit: int,
    query_id: str | None,
    offset: int,
    search: str | None,
) -> tuple[list[dict[str, Any]], int]:
    if not query_id and not search:
        rows = list(islice(iter_rows(corpus_path, artifact), offset, offset + limit))
        return rows, -1

    if not query_id:
        matching_rows = iter_rows(corpus_path, artifact)
    elif artifact == "corpus":
        document_ids = {
            str(row.get("doc_id", ""))
            for row in iter_rows(corpus_path, "qrels")
            if str(row.get("query_id", "")) == query_id
        }
        matching_rows = (
            row
            for row in iter_rows(corpus_path, artifact)
            if str(row.get("doc_id", "")) in document_ids
        )
    else:
        matching_rows = (
            row
            for row in iter_rows(corpus_path, artifact)
            if str(row.get("query_id", "")) == query_id
        )

    search_term = search.casefold() if search else ""
    if search_term:
        matching_rows = (
            row
            for row in matching_rows
            if search_term in " ".join(str(value) for value in row.values()).casefold()
        )

    rows: list[dict[str, Any]] = []
    total_rows = 0
    for row in matching_rows:
        if total_rows >= offset and len(rows) < limit:
            rows.append(row)
        total_rows += 1
    return rows, total_rows


def _sample_benchmark_questions(
    corpus_path: Path,
    limit: int,
    excluded_query_ids: set[str],
) -> list[BenchmarkQuestionResponse]:
    """Reservoir-sample the evaluation queries without loading the corpus into memory."""
    sample: list[BenchmarkQuestionResponse] = []
    eligible_count = 0
    for row in iter_rows(corpus_path, "queries"):
        query_id = str(row.get("query_id", "")).strip()
        text = str(row.get("text", "")).strip()
        if not query_id or not text or query_id in excluded_query_ids:
            continue
        eligible_count += 1
        question = BenchmarkQuestionResponse(query_id=query_id, text=text)
        if len(sample) < limit:
            sample.append(question)
            continue
        replacement_index = randrange(eligible_count)
        if replacement_index < limit:
            sample[replacement_index] = question
    return sample


async def _read_zip_payload(request: Request) -> bytes:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type not in {
        "application/zip",
        "application/x-zip-compressed",
        "application/octet-stream",
    }:
        raise HTTPException(status_code=415, detail="Expected an application/zip body")
    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > MAX_ZIP_BYTES:
            raise HTTPException(status_code=413, detail="ZIP payload is too large")
    return bytes(payload)


async def _read_ndjson_payload(request: Request) -> str:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/x-ndjson":
        raise HTTPException(status_code=415, detail="Expected an application/x-ndjson body")
    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > MAX_EVALUATION_SAMPLE_BYTES:
            raise HTTPException(status_code=413, detail="Evaluation sample is too large")
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Evaluation sample must be UTF-8") from exc

def _calibration_sample_row(
    line: str, line_number: int, seen: set[str]
) -> dict[str, object]:
    try:
        value = json.loads(line)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Evaluation sample line {line_number} is not valid JSON",
        ) from exc
    if not isinstance(value, dict):
        raise HTTPException(
            status_code=400,
            detail=f"Evaluation sample line {line_number} must be an object",
        )
    query_id = value.get("query_id")
    text = value.get("text")
    if not isinstance(query_id, str) or not query_id.strip():
        raise HTTPException(
            status_code=400,
            detail=f"Evaluation sample line {line_number} requires query_id",
        )
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(
            status_code=400,
            detail=f"Evaluation sample line {line_number} requires text",
        )
    if query_id in seen:
        raise HTTPException(
            status_code=400,
            detail=f"Evaluation sample repeats query_id: {query_id}",
        )
    seen.add(query_id)
    row: dict[str, object] = {"query_id": query_id, "text": text}
    if isinstance(value.get("question_type"), str):
        row["question_type"] = value["question_type"]
    return row


async def _read_calibration_sample(request: Request) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    lines = (await _read_ndjson_payload(request)).splitlines()
    for line_number, line in enumerate(lines, start=1):
        if line.strip():
            rows.append(_calibration_sample_row(line, line_number, seen))
    if not rows:
        raise HTTPException(status_code=400, detail="Evaluation sample must contain a query")
    return rows


def _save_calibration_sample(
    store: ProjectStore, project_id: str, rows: list[dict[str, object]]
) -> CalibrationSampleResponse:
    project = store.get_project(project_id)
    corpus = Path(project.corpus_path)
    query_ids = {
        str(row.get("query_id", ""))
        for row in iter_rows(corpus, "queries")
        if str(row.get("query_id", ""))
    }
    gold_ids = {
        str(row.get("query_id", ""))
        for row in iter_rows(corpus, "gold")
        if str(row.get("query_id", ""))
    }
    invalid = [
        str(row["query_id"])
        for row in rows
        if str(row["query_id"]) not in query_ids or str(row["query_id"]) not in gold_ids
    ]
    if invalid:
        raise ValueError(
            "Evaluation sample query_id must exist in queries and gold: "
            + ", ".join(invalid[:10])
        )

    samples = store.project_dir(project_id) / "evaluation-samples"
    samples.mkdir(parents=True, exist_ok=True)
    reference = f"evaluation-samples/{uuid4().hex}.jsonl"
    destination = store.project_dir(project_id) / reference
    temporary = destination.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(destination)
    return CalibrationSampleResponse(evaluation_file=reference, query_count=len(rows))


def _validated_calibration_request(
    store: ProjectStore, project_id: str, request: CalibrationRequest
) -> CalibrationRequest:
    project = store.get_project(project_id)
    if project.benchmark_status != "ready":
        raise ValueError(
            "Exploratory Markdown corpora require evaluation artifacts before calibration"
        )
    if project.index_revision is None:
        raise ValueError("Project must be indexed first")
    status_value = _project_response(store, project)
    profiles = {profile.id: profile for profile in list_strategies()}
    for strategy_id in request.strategies:
        profile = profiles.get(strategy_id)
        if profile is None:
            raise ValueError(f"Unknown strategy: {strategy_id}")
        if not profile.available:
            raise ValueError(
                profile.unavailable_reason or f"Strategy is unavailable: {strategy_id}"
            )
        if profile.requires_dense:
            ready = (
                status_value.openai_dense_ready
                if strategy_id in OPENAI_DENSE_STRATEGIES
                else status_value.dense_ready
            )
            if not ready:
                label = (
                    "OpenAI dense index"
                    if strategy_id in OPENAI_DENSE_STRATEGIES
                    else "dense index"
                )
                raise ValueError(f"Build the {label} before calibration")
    return store.normalize_calibration_config(project_id, request)


def _project_response(store: ProjectStore, project: Project) -> ProjectResponse:
    index_dir = store.project_dir(project.id) / "index"
    lexical_ready = all(
        (index_dir / filename).is_file()
        for filename in ("documents.sqlite", "lexical.manifest.json")
    )
    dense_ready = lexical_ready and all(
        (index_dir / filename).is_file()
        for filename in ("dense.manifest.json", "embeddings.f16.npy", "dense.ids.jsonl")
    )
    openai_dense_ready = lexical_ready and all(
        (index_dir / "dense-openai" / filename).is_file()
        for filename in ("dense.manifest.json", "embeddings.f16.npy", "dense.ids.jsonl")
    )
    return ProjectResponse(
        **project.model_dump(),
        lexical_ready=lexical_ready,
        dense_ready=dense_ready,
        openai_dense_ready=openai_dense_ready,
    )


def create_app(home: Path | None = None) -> FastAPI:
    app = FastAPI(title="RAG Calibrator", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    store = ProjectStore(home)
    store.recover_interrupted_runs()
    provider_settings = ProviderSettingsStore(store.home)
    provider_settings.load()
    agent_settings = provider_settings.advisor_settings()
    projects = ProjectService(store)
    chat = ChatService(store)
    calibration = CalibrationService(
        store,
        generation_model=agent_settings["generation_model"],
        evaluation_model=agent_settings["evaluation_model"],
    )
    experiments = ExperimentService(store, calibration, provider_settings)
    app.state.store = store
    app.state.projects = projects
    app.state.calibration = calibration
    app.state.experiments = experiments
    app.state.provider_settings = provider_settings
    app.state.job_executor = JOB_EXECUTOR
    app.include_router(calibration_router)
    app.include_router(experiment_router)
    app.include_router(settings_router)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/strategies")
    def strategies(allow_remote_context: bool = True) -> list[dict[str, Any]]:
        return [
            profile.model_dump(mode="json")
            for profile in list_strategies(allow_remote_context=allow_remote_context)
        ]

    @app.get("/api/projects", response_model=list[ProjectResponse])
    def list_projects_endpoint() -> list[ProjectResponse]:
        return [_project_response(store, project) for project in store.list_projects()]

    @app.post(
        "/api/projects",
        response_model=ProjectResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_project_endpoint(request: ProjectCreate) -> ProjectResponse:
        try:
            project = projects.create(request.name, Path(request.corpus_path))
            return _project_response(store, project)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/projects/import",
        response_model=ProjectImportResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def import_project_endpoint(
        request: Request,
        name: Annotated[
            str,
            Query(min_length=1, max_length=120),
        ],
    ) -> ProjectImportResponse:
        payload = await _read_zip_payload(request)
        try:
            project = projects.import_zip(name, payload)
            index_request = IndexRequest(dense=True)
            run_id = store.create_run(project.id, "index", index_request.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        JOB_EXECUTOR.submit(
            _run_index_job,
            store,
            projects,
            project.id,
            run_id,
            index_request,
        )
        return ProjectImportResponse(
            project=_project_response(store, project),
            job_id=run_id,
        )

    @app.post(
        "/api/projects/import-notes",
        response_model=ProjectImportResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def import_notes_endpoint(
        request: Request,
        name: Annotated[str, Query(min_length=1, max_length=120)],
    ) -> ProjectImportResponse:
        payload = await _read_zip_payload(request)
        try:
            project = projects.import_notes_zip(name, payload)
            index_request = IndexRequest(dense=False)
            run_id = store.create_run(project.id, "index", index_request.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        JOB_EXECUTOR.submit(
            _run_index_job,
            store,
            projects,
            project.id,
            run_id,
            index_request,
        )
        return ProjectImportResponse(
            project=_project_response(store, project),
            job_id=run_id,
        )

    @app.get("/api/projects/{project_id}", response_model=ProjectResponse)
    def get_project_endpoint(project_id: str) -> ProjectResponse:
        try:
            return _project_response(store, store.get_project(project_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc

    @app.get(
        "/api/projects/{project_id}/artifacts/{artifact}/preview",
        response_model=ArtifactPreviewResponse,
    )
    def preview_project_artifact_endpoint(
        project_id: str,
        artifact: Literal["queries", "qrels", "corpus"],
        limit: Annotated[int, Query(ge=1, le=10)] = 10,
        query_id: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        search: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
    ) -> ArtifactPreviewResponse:
        try:
            project = store.get_project(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc

        try:
            corpus_path = Path(project.corpus_path)
            rows, filtered_total = _artifact_preview_rows(
                corpus_path,
                artifact,
                limit,
                query_id,
                offset,
                search,
            )
            query_ids = [
                str(row["query_id"])
                for row in iter_rows(corpus_path, "queries")
                if str(row.get("query_id", ""))
            ]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        count_key = {"corpus": "documents", "queries": "queries", "qrels": "qrels"}[artifact]
        return ArtifactPreviewResponse(
            artifact=artifact,
            columns=[
                {"name": name, "type": field_type}
                for name, field_type in schema_descriptor()[artifact].items()
            ],
            rows=rows,
            total_rows=(
                filtered_total
                if filtered_total >= 0
                else int((project.manifest_counts or {}).get(count_key, len(rows)))
            ),
            query_ids=query_ids,
        )

    @app.get(
        "/api/projects/{project_id}/benchmark-questions",
        response_model=list[BenchmarkQuestionResponse],
    )
    def sample_benchmark_questions_endpoint(
        project_id: str,
        limit: Annotated[int, Query(ge=1, le=3)] = 3,
        exclude_query_id: Annotated[list[str] | None, Query()] = None,
    ) -> list[BenchmarkQuestionResponse]:
        try:
            project = store.get_project(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc

        excluded_query_ids = {
            query_id.strip()
            for query_id in exclude_query_id or []
            if query_id.strip()
        }
        try:
            return _sample_benchmark_questions(
                Path(project.corpus_path),
                limit,
                excluded_query_ids,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/projects/{project_id}/evaluation",
        response_model=ProjectImportResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def promote_project_evaluation_endpoint(
        project_id: str,
        request: Request,
    ) -> ProjectImportResponse:
        payload = await _read_zip_payload(request)
        try:
            project = projects.promote_evaluation(project_id, payload)
            index_request = IndexRequest(dense=True, force=True)
            run_id = store.create_run(project.id, "index", index_request.model_dump())
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        JOB_EXECUTOR.submit(
            _run_index_job,
            store,
            projects,
            project.id,
            run_id,
            index_request,
        )
        return ProjectImportResponse(
            project=_project_response(store, project),
            job_id=run_id,
        )

    @app.delete("/api/projects/{project_id}")
    def delete_project_endpoint(
        project_id: str,
        response: Response,
        cancel_active: bool = False,
    ) -> dict[str, str | list[str]]:
        try:
            if cancel_active:
                active_run_ids = store.request_project_cancellation(project_id)
                if active_run_ids:
                    response.status_code = status.HTTP_202_ACCEPTED
                    return {"status": "cancellation_requested", "run_ids": active_run_ids}
            store.delete_project(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"status": "deleted"}

    @app.post("/api/projects/{project_id}/chat", response_model=ChatResponse)
    def chat_endpoint(project_id: str, request: ChatRequest) -> ChatResponse:
        try:
            return chat.ask(project_id, request)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
        except ProviderUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/projects/{project_id}/chat/compare",
        response_model=ChatComparisonResponse,
    )
    def compare_chat_endpoint(
        project_id: str, request: ChatComparisonRequest
    ) -> ChatComparisonResponse:
        try:
            return chat.compare(project_id, request)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
        except ProviderUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/chat/compare/stream")
    def compare_chat_stream_endpoint(
        project_id: str, request: ChatComparisonRequest
    ) -> StreamingResponse:
        try:
            conversation_id, responses = chat.compare_responses(project_id, request)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
        except ProviderUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def line(event: dict[str, Any]) -> str:
            return json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"

        def events():
            total = len(request.strategy_ids)
            yield line(
                {
                    "type": "started",
                    "conversation_id": conversation_id,
                    "strategy_ids": request.strategy_ids,
                    "total_strategies": total,
                }
            )
            for index, strategy_id in enumerate(request.strategy_ids, start=1):
                yield line(
                    {
                        "type": "strategy_started",
                        "conversation_id": conversation_id,
                        "strategy_id": strategy_id,
                        "strategy_index": index,
                        "total_strategies": total,
                    }
                )
                try:
                    response = next(responses)
                except Exception as exc:
                    yield line(
                        {
                            "type": "strategy_failed",
                            "conversation_id": conversation_id,
                            "strategy_id": strategy_id,
                            "strategy_index": index,
                            "total_strategies": total,
                            "error": str(exc),
                        }
                    )
                    yield line(
                        {
                            "type": "completed",
                            "conversation_id": conversation_id,
                            "total_strategies": total,
                            "success": False,
                        }
                    )
                    return
                yield line(
                    {
                        "type": "strategy_completed",
                        "conversation_id": conversation_id,
                        "strategy_id": strategy_id,
                        "strategy_index": index,
                        "total_strategies": total,
                        "response": response.model_dump(mode="json"),
                    }
                )
            yield line(
                {
                    "type": "completed",
                    "conversation_id": conversation_id,
                    "total_strategies": total,
                    "success": True,
                }
            )

        return StreamingResponse(
            events(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/conversations", response_model=list[ConversationSummary])
    def list_conversations_endpoint(
        search: str | None = None,
        project_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> list[ConversationSummary]:
        try:
            return store.list_conversations(
                search=search,
                project_id=project_id,
                limit=limit,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc

    @app.get(
        "/api/conversations/{conversation_id}",
        response_model=ConversationDetail,
    )
    def get_conversation_endpoint(conversation_id: str) -> ConversationDetail:
        try:
            return store.get_conversation(conversation_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation_endpoint(conversation_id: str) -> dict[str, str]:
        try:
            store.delete_conversation(conversation_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
        return {"status": "deleted"}

    return app


def _run_index_job(
    store: ProjectStore,
    service: ProjectService,
    project_id: str,
    run_id: str,
    request: IndexRequest,
) -> None:
    try:
        if not store.start_run(run_id):
            if store.get_run(run_id)["status"] == "cancel_requested":
                store.update_run(run_id, "cancelled", result={"cancelled": True})
            return
        result = service.build_index(
            project_id,
            dense=request.dense,
            openai_dense=request.openai_dense,
            force=request.force,
            on_progress=lambda progress: store.update_run_progress(run_id, progress),
        )
        store.update_run(run_id, "completed", result=result, honor_cancellation=True)
    except Exception as exc:
        store.update_run(run_id, "failed", error=str(exc))


def _run_calibration_job(
    store: ProjectStore,
    service: CalibrationService,
    project_id: str,
    run_id: str,
    request: CalibrationRequest,
) -> None:
    try:
        if not store.start_run(run_id):
            if store.get_run(run_id)["status"] == "cancel_requested":
                store.update_run(run_id, "cancelled", result={"cancelled": True})
            return
        result = service.run(
            project_id,
            request,
            should_cancel=lambda: store.get_run(run_id)["status"] == "cancel_requested",
            on_progress=lambda progress, snapshot: store.update_run_progress(
                run_id, progress, snapshot
            ),
        )
        status_value = (
            "cancelled"
            if result.get("cancelled")
            else "incomplete"
            if result.get("incomplete")
            else "completed"
        )
        store.update_run(
            run_id,
            status_value,
            result=result,
            honor_cancellation=True,
        )
    except Exception as exc:
        store.update_run(
            run_id,
            "failed",
            error=str(exc),
            honor_cancellation=True,
        )


@calibration_router.get(
    "/api/projects/{project_id}/calibration-config",
    response_model=CalibrationRequest,
    response_model_exclude_none=True,
)
def get_calibration_config_endpoint(project_id: str, request: Request) -> CalibrationRequest:
    try:
        return request.app.state.store.get_calibration_config(project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc


@calibration_router.put(
    "/api/projects/{project_id}/calibration-config",
    response_model=CalibrationRequest,
    response_model_exclude_none=True,
)
def put_calibration_config_endpoint(
    project_id: str, payload: CalibrationRequest, request: Request
) -> CalibrationRequest:
    store: ProjectStore = request.app.state.store
    try:
        return store.set_calibration_config(project_id, payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@calibration_router.post(
    "/api/projects/{project_id}/calibration-samples",
    response_model=CalibrationSampleResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_calibration_sample_endpoint(
    project_id: str, request: Request
) -> CalibrationSampleResponse:
    rows = await _read_calibration_sample(request)
    try:
        return _save_calibration_sample(request.app.state.store, project_id, rows)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@calibration_router.post("/api/projects/{project_id}/index", status_code=status.HTTP_202_ACCEPTED)
def build_index_endpoint(
    project_id: str, payload: IndexRequest, request: Request
) -> dict[str, str]:
    if payload.openai_dense and not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is required for OpenAI dense retrieval",
        )
    store: ProjectStore = request.app.state.store
    try:
        run_id = store.create_run(project_id, "index", payload.model_dump())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
    request.app.state.job_executor.submit(
        _run_index_job,
        store,
        request.app.state.projects,
        project_id,
        run_id,
        payload,
    )
    return {"job_id": run_id}


@calibration_router.get("/api/jobs/{job_id}")
def job(job_id: str, request: Request) -> dict[str, Any]:
    try:
        return request.app.state.store.get_run(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc


@calibration_router.post(
    "/api/projects/{project_id}/calibrations",
    status_code=status.HTTP_202_ACCEPTED,
)
def calibrate_endpoint(
    project_id: str, payload: CalibrationRequest, request: Request
) -> dict[str, str]:
    store: ProjectStore = request.app.state.store
    try:
        payload = _validated_calibration_request(store, project_id, payload)
        project = store.get_project(project_id)
        initial_strategy = next(
            (strategy_id for strategy_id in payload.strategies if strategy_id in STRATEGIES),
            "lexical_bm25",
        )
        run_id = store.create_run(
            project_id,
            "calibration",
            payload.model_dump(),
            progress=RunProgress(
                strategy_id=initial_strategy,
                stage_id="query",
                total_queries=payload.sample_size,
            ),
            pipeline_snapshot=pipeline_snapshot(initial_strategy, project.corpus_revision),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    request.app.state.job_executor.submit(
        _run_calibration_job,
        store,
        request.app.state.calibration,
        project_id,
        run_id,
        payload,
    )
    return {"run_id": run_id}


@calibration_router.get("/api/calibrations")
def list_calibration_history(request: Request) -> list[dict[str, Any]]:
    return request.app.state.store.list_calibration_history()


@calibration_router.delete("/api/calibrations/{run_id}")
def delete_calibration_history(run_id: str, request: Request) -> dict[str, str]:
    try:
        request.app.state.store.delete_calibration_history_run(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "deleted", "run_id": run_id}


@calibration_router.get("/api/projects/{project_id}/calibrations")
def list_calibrations(project_id: str, request: Request) -> list[dict[str, Any]]:
    try:
        return request.app.state.store.list_calibration_runs(project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc


@calibration_router.delete("/api/projects/{project_id}/calibrations/{run_id}")
def delete_calibration(project_id: str, run_id: str, request: Request) -> dict[str, str]:
    try:
        request.app.state.store.delete_calibration_run(project_id, run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "deleted", "run_id": run_id}


@calibration_router.get("/api/projects/{project_id}/calibrations/{run_id}")
def calibration_status(project_id: str, run_id: str, request: Request) -> dict[str, Any]:
    try:
        run = request.app.state.store.get_run(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
    if run["project_id"] != project_id or run["kind"] != "calibration":
        raise HTTPException(status_code=404, detail="Calibration not found")
    return run


@calibration_router.post("/api/projects/{project_id}/calibrations/{run_id}/cancel")
def cancel_calibration(project_id: str, run_id: str, request: Request) -> dict[str, str]:
    store: ProjectStore = request.app.state.store
    try:
        run = store.get_run(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=_error_detail(exc)) from exc
    if run["project_id"] != project_id or run["kind"] != "calibration":
        raise HTTPException(status_code=404, detail="Calibration not found")
    return {"status": store.request_run_cancellation(run_id)}


app = create_app()
