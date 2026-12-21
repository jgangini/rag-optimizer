from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from rag_calibrator.calibration import CalibrationService
from rag_calibrator.corpus import build_enterprise_corpus, migrate_corpus, sample_corpus
from rag_calibrator.experiment_models import ExperimentRequest
from rag_calibrator.experiment_service import ExperimentService
from rag_calibrator.models import CalibrationRequest, ChatRequest, RunProgress
from rag_calibrator.provider_settings import ProviderSettingsStore
from rag_calibrator.providers import ProviderUnavailable
from rag_calibrator.services import ChatService, ProjectService
from rag_calibrator.storage import ProjectStore
from rag_calibrator.strategies import STRATEGIES, list_strategies, pipeline_snapshot


def load_project_env(path: Path | None = None) -> None:
    """Load a simple untracked .env without overriding the process environment."""

    candidates = (Path.cwd(), *Path.cwd().parents)
    env_path = path or next(
        (candidate / ".env" for candidate in candidates if (candidate / ".env").is_file()),
        Path.cwd() / ".env",
    )
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        # ponytail: multiline values and interpolation are intentionally unsupported;
        # use a dedicated dotenv parser only if the project's secrets require them.
        os.environ.setdefault(key, value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-calibrator")
    commands = parser.add_subparsers(dest="command", required=True)

    corpus = commands.add_parser("corpus")
    corpus_commands = corpus.add_subparsers(dest="corpus_command", required=True)
    build = corpus_commands.add_parser("build-enterprise")
    build.add_argument("--source", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--force", action="store_true")
    build.add_argument("--format", choices=("parquet", "jsonl"), default="parquet")
    build.add_argument("--limit-documents", type=int)
    build.add_argument("--limit-questions", type=int)
    sample = corpus_commands.add_parser("sample")
    sample.add_argument("--source", type=Path, required=True)
    sample.add_argument("--output", type=Path, required=True)
    sample.add_argument("--questions", type=int, required=True)
    sample.add_argument("--documents", type=int, required=True)
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--force", action="store_true")
    sample.add_argument("--format", choices=("parquet", "jsonl"), default="parquet")
    migrate = corpus_commands.add_parser("migrate")
    migrate.add_argument("--source", type=Path, required=True)
    migrate.add_argument("--output", type=Path, required=True)
    migrate.add_argument("--format", choices=("parquet", "jsonl"), default="parquet")
    migrate.add_argument("--force", action="store_true")

    strategy = commands.add_parser("strategy")
    strategy.add_subparsers(dest="strategy_command", required=True).add_parser("list")

    project = commands.add_parser("project")
    project_commands = project.add_subparsers(dest="project_command", required=True)
    create = project_commands.add_parser("create")
    create.add_argument("--name", required=True)
    create.add_argument("--corpus", type=Path, required=True)
    project_commands.add_parser("list")

    index = commands.add_parser("index")
    index_commands = index.add_subparsers(dest="index_command", required=True)
    index_build = index_commands.add_parser("build")
    index_build.add_argument("--project", required=True)
    index_build.add_argument("--dense", action="store_true")
    index_build.add_argument("--force", action="store_true")

    chat = commands.add_parser("chat")
    chat.add_argument("--project", required=True)
    chat.add_argument("--strategy", default="hybrid_rrf")
    chat.add_argument("--top-k", type=int, default=10)
    chat.add_argument("--allow-external-processing", action="store_true")
    chat.add_argument("question")

    calibrate = commands.add_parser("calibrate")
    calibrate_commands = calibrate.add_subparsers(dest="calibrate_command", required=True)
    calibrate_run = calibrate_commands.add_parser("run")
    calibrate_run.add_argument("--project", required=True)
    calibrate_run.add_argument("--sample-size", type=int, default=500)
    calibrate_run.add_argument("--strategies", default="")
    calibrate_run.add_argument("--max-p95-ms", type=float)
    calibrate_run.add_argument("--allow-external-reranking", action="store_true")
    calibrate_run.add_argument("--allow-agentic-processing", action="store_true")
    calibrate_run.add_argument("--agentic-max-tool-calls", type=int, default=20)
    calibrate_run.add_argument("--agentic-timeout-seconds", type=int, default=60)
    calibrate_run.add_argument("--agentic-token-budget", type=int, default=32_000)
    calibrate_status = calibrate_commands.add_parser("status")
    calibrate_status.add_argument("--run", required=True)
    calibrate_cancel = calibrate_commands.add_parser("cancel")
    calibrate_cancel.add_argument("--run", required=True)
    calibrate_export = calibrate_commands.add_parser("export")
    calibrate_export.add_argument("--run", required=True)
    calibrate_export.add_argument("--output", type=Path, required=True)

    experiment = commands.add_parser("experiment")
    experiment_commands = experiment.add_subparsers(dest="experiment_command", required=True)
    experiment_plan = experiment_commands.add_parser("plan")
    experiment_plan.add_argument("--project", required=True)
    experiment_plan.add_argument(
        "--profile",
        choices=("moderate", "balanced", "exhaustive"),
        help="Deprecated fixed profile; omit it to use automatic optimization",
    )
    experiment_plan.add_argument("--advisor-model")
    experiment_plan.add_argument("--seed", type=int, default=0)
    experiment_plan.add_argument("--sample-size", type=int)
    experiment_plan.add_argument("--strategies")
    experiment_plan.add_argument("--max-p95-ms", type=float)
    experiment_plan.add_argument(
        "--allow-external-reranking", action=argparse.BooleanOptionalAction, default=None
    )
    experiment_plan.add_argument(
        "--allow-agentic-processing", action=argparse.BooleanOptionalAction, default=None
    )
    experiment_plan.add_argument("--agentic-max-tool-calls", type=int)
    experiment_plan.add_argument("--agentic-timeout-seconds", type=int)
    experiment_plan.add_argument("--agentic-token-budget", type=int)
    experiment_approve = experiment_commands.add_parser("approve")
    experiment_approve.add_argument("--run", required=True)
    experiment_approve.add_argument("--plan-hash", required=True)
    experiment_run = experiment_commands.add_parser("run")
    experiment_run.add_argument("--run", required=True)
    experiment_run.add_argument("--plan-hash")
    experiment_commands.add_parser("list").add_argument("--project")
    for command in ("status", "pause", "resume", "cancel"):
        experiment_lifecycle = experiment_commands.add_parser(command)
        experiment_lifecycle.add_argument("--run", required=True)
    experiment_export = experiment_commands.add_parser("export")
    experiment_export.add_argument("--run", required=True)
    experiment_export.add_argument("--format", choices=("json", "markdown"), default="json")
    experiment_export.add_argument("--output", type=Path, required=True)
    experiment_apply = experiment_commands.add_parser("apply")
    experiment_apply.add_argument("--run", required=True)
    experiment_apply.add_argument(
        "--recommendations",
        required=True,
        help="Comma-separated recommendation ids to apply without starting a run",
    )

    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    return parser


def _print(value: Any) -> None:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _corpus(args: argparse.Namespace) -> None:
    if args.corpus_command == "migrate":
        _print(
            migrate_corpus(
                args.source,
                args.output,
                format=args.format,
                force=args.force,
            )
        )
        return
    if args.corpus_command == "sample":
        _print(
            sample_corpus(
                args.source,
                args.output,
                questions=args.questions,
                documents=args.documents,
                seed=args.seed,
                format=args.format,
                force=args.force,
            )
        )
        return
    _print(
        build_enterprise_corpus(
            args.source,
            args.output,
            format=args.format,
            force=args.force,
            limit_documents=args.limit_documents,
            limit_questions=args.limit_questions,
        )
    )


def _project(args: argparse.Namespace, store: ProjectStore) -> None:
    service = ProjectService(store)
    if args.project_command == "create":
        _print(service.create(args.name, args.corpus))
    else:
        _print([project.model_dump(mode="json") for project in store.list_projects()])


def _index(args: argparse.Namespace, store: ProjectStore) -> None:
    config = {"dense": args.dense, "force": args.force}
    run_id = store.create_run(args.project, "index", config)
    store.start_run(run_id)
    try:
        result = ProjectService(store).build_index(args.project, **config)
        store.update_run(run_id, "completed", result=result)
    except Exception as exc:
        store.update_run(run_id, "failed", error=str(exc))
        raise
    _print({"run_id": run_id, **result})


def _chat(args: argparse.Namespace, store: ProjectStore) -> None:
    _print(
        ChatService(store).ask(
            args.project,
            ChatRequest(
                question=args.question,
                strategy_id=args.strategy,
                top_k=args.top_k,
                allow_external_processing=args.allow_external_processing,
            ),
        )
    )


def _calibrate(args: argparse.Namespace, store: ProjectStore) -> None:
    if args.calibrate_command == "status":
        _print(store.get_run(args.run))
        return
    if args.calibrate_command == "cancel":
        if store.get_run(args.run)["kind"] != "calibration":
            raise ValueError("Run is not a calibration")
        _print({"run_id": args.run, "status": store.request_run_cancellation(args.run)})
        return
    if args.calibrate_command == "export":
        run = store.get_run(args.run)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        _print({"output": str(args.output.resolve()), "run_id": args.run})
        return
    request = CalibrationRequest(
        strategies=[item.strip() for item in args.strategies.split(",") if item.strip()],
        sample_size=args.sample_size,
        max_p95_ms=args.max_p95_ms,
        allow_external_reranking=args.allow_external_reranking,
        allow_agentic_processing=args.allow_agentic_processing,
        agentic_max_tool_calls=args.agentic_max_tool_calls,
        agentic_timeout_seconds=args.agentic_timeout_seconds,
        agentic_token_budget=args.agentic_token_budget,
    )
    project = store.get_project(args.project)
    if project.benchmark_status != "ready":
        raise ValueError(
            "Exploratory Markdown corpora require evaluation artifacts before calibration"
        )
    initial_strategy = next(
        (strategy_id for strategy_id in request.strategies if strategy_id in STRATEGIES),
        "lexical_bm25",
    )
    total_queries = request.sample_size
    run_id = store.create_run(
        args.project,
        "calibration",
        request.model_dump(),
        progress=RunProgress(
            strategy_id=initial_strategy,
            stage_id="query",
            total_queries=total_queries,
        ),
        pipeline_snapshot=pipeline_snapshot(initial_strategy, project.corpus_revision),
    )
    store.start_run(run_id)
    try:
        result = CalibrationService(store).run(
            args.project,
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
        store.update_run(run_id, status_value, result=result, honor_cancellation=True)
    except KeyboardInterrupt:
        store.update_run(run_id, "cancelled", result={"cancelled": True})
        raise
    except Exception as exc:
        store.update_run(run_id, "failed", error=str(exc), honor_cancellation=True)
        raise
    _print({"run_id": run_id, **result})


def _experiment(args: argparse.Namespace, store: ProjectStore) -> None:
    provider_settings = ProviderSettingsStore(store.home)
    provider_settings.load()
    service = ExperimentService(
        store,
        CalibrationService(store),
        provider_settings,
    )
    command = args.experiment_command
    if command == "plan":
        _experiment_plan(args, store, service, provider_settings)
    elif command in {"list", "status", "pause", "cancel", "export", "apply"}:
        _experiment_query(args, service)
    else:
        _experiment_execute(args, service)


def _experiment_plan(
    args: argparse.Namespace,
    store: ProjectStore,
    service: ExperimentService,
    provider_settings: ProviderSettingsStore,
) -> None:
    calibration = store.get_calibration_config(args.project)
    updates = {
        name: value
        for name in (
            "sample_size",
            "max_p95_ms",
            "allow_external_reranking",
            "allow_agentic_processing",
            "agentic_max_tool_calls",
            "agentic_timeout_seconds",
            "agentic_token_budget",
        )
        if (value := getattr(args, name)) is not None
    }
    if args.strategies is not None:
        updates["strategies"] = [
            item.strip() for item in args.strategies.split(",") if item.strip()
        ]
    advisor_model = args.advisor_model or provider_settings.advisor_model()
    if advisor_model is None:
        raise ValueError("Select a calibration advisor model in Settings or pass --advisor-model")
    _print(
        service.plan(
            args.project,
            ExperimentRequest(
                calibration=CalibrationRequest.model_validate(
                    {**calibration.model_dump(), **updates}
                ),
                profile=args.profile,
                advisor_model=advisor_model,
                seed=args.seed,
            ),
        )
    )


def _experiment_query(args: argparse.Namespace, service: ExperimentService) -> None:
    command = args.experiment_command
    if command == "list":
        _print(service.list(project_id=args.project))
    elif command == "status":
        _print(service.get(args.run))
    elif command == "pause":
        _print(service.pause(args.run))
    elif command == "cancel":
        _print(service.cancel(args.run))
    elif command == "apply":
        recommendation_ids = [
            item.strip() for item in args.recommendations.split(",") if item.strip()
        ]
        if not recommendation_ids:
            raise ValueError("Pass at least one recommendation id")
        _print(service.apply_recommendations(args.run, recommendation_ids))
    else:
        body, _ = service.render_report(args.run, args.format)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body, encoding="utf-8")
        _print(
            {
                "output": str(args.output.resolve()),
                "run_id": args.run,
                "format": args.format,
            }
        )


def _experiment_execute(args: argparse.Namespace, service: ExperimentService) -> None:
    command = args.experiment_command
    if command == "approve":
        experiment = service.approve(args.run, args.plan_hash)
    else:
        experiment = service.get(args.run)
    if command == "run" and experiment["status"] == "awaiting_approval":
        experiment = service.approve(args.run, args.plan_hash)
    elif command == "run" and experiment["status"] == "paused":
        experiment = service.resume(args.run)
    elif command == "resume":
        experiment = service.resume(args.run)
    if experiment["status"] == "pending":
        experiment = service.execute(args.run)
    _print(experiment)


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("rag_calibrator.api:app", host=args.host, port=args.port, reload=args.reload)


def _dispatch(args: argparse.Namespace) -> None:
    if args.command == "corpus":
        _corpus(args)
    elif args.command == "strategy":
        _print([profile.model_dump() for profile in list_strategies()])
    elif args.command == "project":
        _project(args, ProjectStore())
    elif args.command == "index":
        _index(args, ProjectStore())
    elif args.command == "chat":
        _chat(args, ProjectStore())
    elif args.command == "calibrate":
        _calibrate(args, ProjectStore())
    elif args.command == "experiment":
        _experiment(args, ProjectStore())
    elif args.command == "serve":
        _serve(args)


def main(argv: list[str] | None = None) -> int:
    if os.getenv("RAG_CALIBRATOR_SKIP_DOTENV") != "1":
        load_project_env()
    args = build_parser().parse_args(argv)
    try:
        _dispatch(args)
    except (KeyError, ValueError, FileNotFoundError, FileExistsError, ProviderUnavailable) as exc:
        detail = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
        print(f"error: {detail}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("error: cancelled by user", file=sys.stderr)
        return 130
    return 0
