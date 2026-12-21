from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath
from time import perf_counter
from typing import Any
from uuid import uuid4

from rag_calibrator.corpus_io import (
    ARTIFACTS,
    ArtifactName,
    ArtifactStats,
    iter_parquet_rows,
    iter_rows,
    revision_from_digests,
    schema_descriptor,
    validate_bundle,
    write_rows,
)
from rag_calibrator.models import (
    ChatComparisonRequest,
    ChatComparisonResponse,
    ChatRequest,
    ChatResponse,
    Citation,
    RunMetrics,
    RunProgress,
)
from rag_calibrator.providers import (
    OPENAI_GENERATION_MODEL,
    BgeReranker,
    NomicEmbedder,
    OpenAIAgenticSearch,
    OpenAIAnswerer,
    OpenAIEmbedder,
    ProviderUnavailable,
    cites_document,
)
from rag_calibrator.retrieval import CorpusTools, build_dense_index, build_lexical_index
from rag_calibrator.storage import ProjectStore, validate_project_corpus
from rag_calibrator.strategies import (
    STRATEGIES,
    StrategyEngine,
    pipeline_snapshot,
    strategy_profile,
)

MAX_ZIP_BYTES = 128 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_ZIP_COMPRESSION_RATIO = 200
MAX_ZIP_ENTRIES = 10_000
_REQUIRED_ZIP_FILES = {
    "manifest.json",
    "corpus.parquet",
    "queries.parquet",
    "qrels.parquet",
    "gold.parquet",
}
_ALLOWED_ZIP_FILES = _REQUIRED_ZIP_FILES | {"README.md"}
_EVALUATION_ZIP_FILES = {"queries.parquet", "qrels.parquet", "gold.parquet"}
_H1_PATTERN = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


class ProjectService:
    def __init__(self, store: ProjectStore) -> None:
        self.store = store

    def create(self, name: str, corpus: Path):
        return self.store.create_project(name, corpus)

    def import_zip(self, name: str, payload: bytes):
        self._validate_payload(payload)
        corpora = self.store.home / "corpora"
        corpora.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".import-", dir=corpora))
        target = corpora / f"bundle-{uuid4().hex}"
        try:
            try:
                self._extract_zip(payload, staging)
            except (RuntimeError, zipfile.BadZipFile) as exc:
                raise ValueError("Invalid ZIP archive") from exc
            info = validate_bundle(staging, complete=True)
            if info.schema_version != 2 or info.format != "parquet":
                raise ValueError("Uploaded corpus must be a Parquet v2 bundle")
            os.replace(staging, target)
            try:
                return self.store.create_project(name, target)
            except Exception:
                shutil.rmtree(target, ignore_errors=True)
                raise
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def import_notes_zip(self, name: str, payload: bytes):
        """Import Markdown notes as a canonical exploratory Parquet v2 corpus."""

        self._validate_payload(payload)
        corpora = self.store.home / "corpora"
        corpora.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".notes-import-", dir=corpora))
        target = corpora / f"bundle-{uuid4().hex}"
        try:
            rows, source_hashes = self._extract_notes(payload, staging / "notes")
            stats = self._write_bundle_artifacts(
                staging,
                corpus_rows=rows,
                evaluation_rows={artifact: [] for artifact in ("queries", "qrels", "gold")},
            )
            self._write_bundle_manifest(
                staging,
                stats,
                source_kind="markdown",
                benchmark_status="exploratory",
                source_hashes=source_hashes,
            )
            validate_bundle(staging, complete=True)
            os.replace(staging, target)
            try:
                return self.store.create_project(name, target)
            except Exception:
                shutil.rmtree(target, ignore_errors=True)
                raise
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def promote_evaluation(self, project_id: str, payload: bytes):
        """Attach a validated evaluation ZIP to an exploratory Markdown corpus."""

        self._validate_payload(payload)
        project = self.store.get_project(project_id)
        target = Path(project.corpus_path).expanduser().resolve()
        current = validate_bundle(target, complete=True)
        if current.manifest.get("source_kind") != "markdown":
            raise ValueError("Only Markdown corpora can be promoted with evaluation artifacts")

        parent = target.parent
        extracted = Path(tempfile.mkdtemp(prefix=".evaluation-", dir=parent))
        staging = Path(tempfile.mkdtemp(prefix=".promotion-", dir=parent))
        backup = parent / f".backup-{uuid4().hex}"
        published = False
        try:
            self._extract_evaluation(payload, extracted)
            evaluation_rows = {
                artifact: iter_parquet_rows(extracted / f"{artifact}.parquet", artifact)
                for artifact in ("queries", "qrels", "gold")
            }
            stats = self._write_bundle_artifacts(
                staging,
                corpus_rows=iter_rows(target, "corpus"),
                evaluation_rows=evaluation_rows,
            )
            if any(stats[artifact].count == 0 for artifact in ("queries", "qrels", "gold")):
                raise ValueError("Evaluation artifacts must contain queries, qrels, and gold rows")
            notes = target / "notes"
            if not notes.is_dir():
                raise ValueError("Markdown corpus is missing its preserved notes directory")
            shutil.copytree(notes, staging / "notes")
            source_hashes = current.manifest.get("source_sha256", {})
            self._write_bundle_manifest(
                staging,
                stats,
                source_kind="markdown",
                benchmark_status="ready",
                source_hashes=source_hashes if isinstance(source_hashes, dict) else {},
            )
            validate_bundle(staging, complete=True)

            os.replace(target, backup)
            try:
                os.replace(staging, target)
                published = True
                refreshed = self.store.refresh_project_corpus(project_id)
            except Exception:
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                os.replace(backup, target)
                published = False
                raise
            shutil.rmtree(backup, ignore_errors=True)
            return refreshed
        finally:
            shutil.rmtree(extracted, ignore_errors=True)
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if backup.exists() and published:
                shutil.rmtree(backup, ignore_errors=True)

    @staticmethod
    def _validate_payload(payload: bytes) -> None:
        if not payload:
            raise ValueError("ZIP payload is empty")
        if len(payload) > MAX_ZIP_BYTES:
            raise ValueError(f"ZIP payload exceeds {MAX_ZIP_BYTES} bytes")

    @staticmethod
    def _checked_archive(payload: bytes) -> tuple[zipfile.ZipFile, list[zipfile.ZipInfo]]:
        try:
            archive = zipfile.ZipFile(io.BytesIO(payload))
        except zipfile.BadZipFile as exc:
            raise ValueError("Invalid ZIP archive") from exc
        members = archive.infolist()
        if len(members) > MAX_ZIP_ENTRIES:
            archive.close()
            raise ValueError("ZIP archive contains too many entries")
        total_declared = 0
        for member in members:
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                archive.close()
                raise ValueError(f"ZIP symlink is not allowed: {member.filename}")
            if member.flag_bits & 0x1:
                archive.close()
                raise ValueError(f"Encrypted ZIP entry is not allowed: {member.filename}")
            total_declared += member.file_size
            if total_declared > MAX_ZIP_UNCOMPRESSED_BYTES:
                archive.close()
                raise ValueError("ZIP uncompressed content exceeds the allowed size")
            if member.file_size > 0 and member.file_size / max(member.compress_size, 1) > (
                MAX_ZIP_COMPRESSION_RATIO
            ):
                archive.close()
                raise ValueError(f"ZIP entry compression ratio is unsafe: {member.filename}")
        return archive, members

    @staticmethod
    def _safe_note_path(name: str) -> Path:
        if not name or "\\" in name or name.startswith("/"):
            raise ValueError(f"ZIP entry is not allowed: {name}")
        parts = list(PurePosixPath(name).parts)
        if parts and parts[0].casefold() == "notes":
            parts.pop(0)
        if not parts or any(part in {"", ".", ".."} or ":" in part for part in parts):
            raise ValueError(f"ZIP entry is not allowed: {name}")
        relative = Path(*parts)
        if relative.suffix.casefold() != ".md":
            raise ValueError(f"Only Markdown files are allowed: {name}")
        return relative

    @classmethod
    def _extract_notes(
        cls, payload: bytes, notes_dir: Path
    ) -> tuple[list[dict[str, str]], dict[str, str]]:
        archive, members = cls._checked_archive(payload)
        rows: list[dict[str, str]] = []
        source_hashes: dict[str, str] = {}
        seen: set[str] = set()
        total_written = 0
        with archive:
            files: list[tuple[str, Path, zipfile.ZipInfo]] = []
            for member in members:
                if member.is_dir():
                    continue
                relative = cls._safe_note_path(member.filename)
                collision_key = relative.as_posix().casefold()
                if collision_key in seen:
                    raise ValueError(f"ZIP entry collides by case: {member.filename}")
                seen.add(collision_key)
                files.append((relative.as_posix(), relative, member))
            if not files:
                raise ValueError("ZIP archive does not contain Markdown files")
            for relative_posix, relative, member in sorted(files, key=lambda item: item[0]):
                with archive.open(member) as source:
                    raw = source.read(MAX_ZIP_UNCOMPRESSED_BYTES + 1)
                total_written += len(raw)
                if total_written > MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise ValueError("ZIP uncompressed content exceeds the allowed size")
                try:
                    text = raw.decode("utf-8-sig")
                except UnicodeDecodeError as exc:
                    raise ValueError(
                        f"Markdown file is not valid UTF-8: {member.filename}"
                    ) from exc
                normalized = text.replace("\r\n", "\n").replace("\r", "\n")
                destination = notes_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(normalized, encoding="utf-8", newline="\n")
                doc_id = f"notes/{relative_posix}"
                digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                heading = _H1_PATTERN.search(normalized)
                rows.append(
                    {
                        "doc_id": doc_id,
                        "title": heading.group(1).strip() if heading else relative.stem,
                        "text": normalized,
                        "source_type": "markdown",
                        "path": doc_id,
                        "content_hash": digest,
                    }
                )
                source_hashes[doc_id] = digest
        return rows, source_hashes

    @classmethod
    def _extract_evaluation(cls, payload: bytes, staging: Path) -> None:
        archive, members = cls._checked_archive(payload)
        with archive:
            if len(members) != len(_EVALUATION_ZIP_FILES):
                raise ValueError("Evaluation ZIP must contain exactly three Parquet files")
            seen: set[str] = set()
            total_written = 0
            for member in members:
                name = member.filename
                normalized = name.casefold()
                if member.is_dir() or "\\" in name or "/" in name:
                    raise ValueError(f"ZIP entry is not allowed: {name}")
                if normalized in seen:
                    raise ValueError(f"ZIP entry collides by case: {name}")
                seen.add(normalized)
                if name not in _EVALUATION_ZIP_FILES:
                    raise ValueError(f"ZIP entry is not allowed: {name}")
                destination = staging / name
                with archive.open(member) as source, destination.open("wb") as output:
                    while chunk := source.read(1024 * 1024):
                        total_written += len(chunk)
                        if total_written > MAX_ZIP_UNCOMPRESSED_BYTES:
                            raise ValueError("ZIP uncompressed content exceeds the allowed size")
                        output.write(chunk)

    @staticmethod
    def _write_bundle_artifacts(
        root: Path,
        *,
        corpus_rows: Any,
        evaluation_rows: dict[ArtifactName, Any],
    ) -> dict[ArtifactName, ArtifactStats]:
        rows = {"corpus": corpus_rows, **evaluation_rows}
        return {
            artifact: write_rows(
                root / f"{artifact}.parquet",
                artifact,
                rows[artifact],
                format="parquet",
            )
            for artifact in ARTIFACTS
        }

    @staticmethod
    def _write_bundle_manifest(
        root: Path,
        stats: dict[ArtifactName, ArtifactStats],
        *,
        source_kind: str,
        benchmark_status: str,
        source_hashes: dict[str, str],
    ) -> None:
        artifacts = {artifact: f"{artifact}.parquet" for artifact in ARTIFACTS}
        logical = {artifact: stats[artifact].logical_sha256 for artifact in ARTIFACTS}
        manifest = {
            "schema_version": 2,
            "format": "parquet",
            "artifacts": artifacts,
            "schema": schema_descriptor(),
            "source": source_kind,
            "source_kind": source_kind,
            "benchmark_status": benchmark_status,
            "evaluation_complete": benchmark_status == "ready",
            "source_sha256": source_hashes,
            "counts": {
                "documents": stats["corpus"].count,
                "queries": stats["queries"].count,
                "qrels": stats["qrels"].count,
                "gold": stats["gold"].count,
            },
            "sha256": {
                artifacts[artifact]: stats[artifact].sha256 for artifact in ARTIFACTS
            },
            "logical_sha256": logical,
            "revision": revision_from_digests(logical),
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _extract_zip(payload: bytes, staging: Path) -> None:
        try:
            archive = zipfile.ZipFile(io.BytesIO(payload))
        except zipfile.BadZipFile as exc:
            raise ValueError("Invalid ZIP archive") from exc
        with archive:
            members = archive.infolist()
            if len(members) > len(_ALLOWED_ZIP_FILES):
                raise ValueError("ZIP archive contains too many entries")
            seen: set[str] = set()
            total_declared = 0
            for member in members:
                name = member.filename
                normalized = name.casefold()
                if member.is_dir() or "\\" in name or "/" in name:
                    raise ValueError(f"ZIP entry is not allowed: {name}")
                if normalized in seen:
                    raise ValueError(f"ZIP entry collides by case: {name}")
                seen.add(normalized)
                if name not in _ALLOWED_ZIP_FILES:
                    raise ValueError(f"ZIP entry is not allowed: {name}")
                mode = member.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise ValueError(f"ZIP symlink is not allowed: {name}")
                if member.flag_bits & 0x1:
                    raise ValueError(f"Encrypted ZIP entry is not allowed: {name}")
                total_declared += member.file_size
                if total_declared > MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise ValueError("ZIP uncompressed content exceeds the allowed size")
                if member.file_size > 0 and member.file_size / max(member.compress_size, 1) > (
                    MAX_ZIP_COMPRESSION_RATIO
                ):
                    raise ValueError(f"ZIP entry compression ratio is unsafe: {name}")
            missing = _REQUIRED_ZIP_FILES - {member.filename for member in members}
            if missing:
                raise ValueError("ZIP archive is missing files: " + ", ".join(sorted(missing)))

            total_written = 0
            for member in members:
                destination = staging / member.filename
                with archive.open(member) as source, destination.open("wb") as output:
                    while chunk := source.read(1024 * 1024):
                        total_written += len(chunk)
                        if total_written > MAX_ZIP_UNCOMPRESSED_BYTES:
                            raise ValueError("ZIP uncompressed content exceeds the allowed size")
                        output.write(chunk)

    def build_index(
        self,
        project_id: str,
        *,
        dense: bool = True,
        openai_dense: bool = False,
        force: bool = False,
        embedder: NomicEmbedder | None = None,
        openai_embedder: OpenAIEmbedder | None = None,
        on_progress: Callable[[RunProgress], None] | None = None,
    ) -> dict[str, Any]:
        project = self.store.get_project(project_id)
        validate_project_corpus(project)
        index_dir = self.store.project_dir(project_id) / "index"
        stages = [
            "lexical",
            *(["dense"] if dense else []),
            *(["dense_openai"] if openai_dense else []),
        ]

        def report(stage_id: str, completed_steps: int) -> None:
            if on_progress:
                on_progress(
                    RunProgress(
                        stage_id=stage_id,
                        completed_steps=completed_steps,
                        total_steps=len(stages),
                    )
                )

        report("lexical", 0)
        lexical = build_lexical_index(Path(project.corpus_path), index_dir, force=force)
        result: dict[str, Any] = {"lexical": lexical}
        completed_steps = 1
        if dense:
            report("dense", completed_steps)
            actual_embedder = embedder or NomicEmbedder()
            result["dense"] = build_dense_index(
                Path(project.corpus_path), index_dir, actual_embedder.embed, force=force
            )
            completed_steps += 1
        if openai_dense:
            report("dense_openai", completed_steps)
            if not os.getenv("OPENAI_API_KEY"):
                raise ProviderUnavailable("OPENAI_API_KEY is required for OpenAI dense retrieval")
            actual_openai_embedder = openai_embedder or OpenAIEmbedder()
            result["dense_openai"] = build_dense_index(
                Path(project.corpus_path),
                index_dir / "dense-openai",
                actual_openai_embedder.embed,
                batch_size=actual_openai_embedder.batch_size,
                force=force,
            )
            completed_steps += 1
        report(stages[-1], completed_steps)
        self.store.set_index_revision(project_id, str(lexical["revision"]))
        return result


class ChatService:
    def __init__(
        self,
        store: ProjectStore,
        *,
        answerer: OpenAIAnswerer | None = None,
        engine_factory: Any = None,
        agent_factory: Any = OpenAIAgenticSearch,
    ) -> None:
        self.store = store
        self.answerer = answerer or OpenAIAnswerer(
            model_name=os.getenv("OPENAI_MODEL", OPENAI_GENERATION_MODEL)
        )
        # Reuse the CPU model, never the per-request engine, callbacks or project data.
        chat_bge = BgeReranker(interactive=True)
        self.engine_factory = engine_factory or (lambda path: StrategyEngine(path, bge=chat_bge))
        self.agent_factory = agent_factory

    def ask(self, project_id: str, request: ChatRequest) -> ChatResponse:
        project = self._validate_request(
            project_id,
            [request.strategy_id],
            request.allow_external_processing,
        )
        conversation_id = self.store.create_conversation(project_id, request.conversation_id)
        snapshot = pipeline_snapshot(request.strategy_id, project.corpus_revision)
        return self._run_strategy(
            project_id,
            request,
            conversation_id,
            snapshot,
            add_user_message=True,
        )

    def compare(
        self, project_id: str, request: ChatComparisonRequest
    ) -> ChatComparisonResponse:
        conversation_id, responses = self.compare_responses(project_id, request)
        return ChatComparisonResponse(
            conversation_id=conversation_id,
            responses=list(responses),
        )

    def compare_responses(
        self, project_id: str, request: ChatComparisonRequest
    ) -> tuple[str, Iterator[ChatResponse]]:
        project = self._validate_request(
            project_id,
            request.strategy_ids,
            request.allow_external_processing,
        )
        conversation_id = self.store.create_conversation(project_id, request.conversation_id)
        self.store.add_message(conversation_id, "user", request.question)

        def run() -> Iterator[ChatResponse]:
            # ponytail: keep runs serial to preserve one ordered chat history and avoid local
            # model/GPU contention; use isolated workers only when that runtime is available.
            for strategy_id in request.strategy_ids:
                strategy_request = ChatRequest(
                    question=request.question,
                    strategy_id=strategy_id,
                    conversation_id=conversation_id,
                    top_k=request.top_k,
                    allow_external_processing=request.allow_external_processing,
                )
                yield self._run_strategy(
                    project_id,
                    strategy_request,
                    conversation_id,
                    pipeline_snapshot(strategy_id, project.corpus_revision),
                )

        return conversation_id, run()

    def _validate_request(
        self,
        project_id: str,
        strategy_ids: list[str],
        allow_external_processing: bool,
    ) -> Any:
        project = self.store.get_project(project_id)
        if project.index_revision is None:
            raise ValueError(f"Project is not indexed: {project_id}")
        validate_project_corpus(project, require_current_index=True)
        for strategy_id in strategy_ids:
            if strategy_id not in STRATEGIES:
                raise ValueError(f"Unknown strategy: {strategy_id}")
        if not allow_external_processing:
            raise ValueError("External answer generation is not authorized")
        for strategy_id in strategy_ids:
            profile = strategy_profile(
                strategy_id,
                allow_remote_context=allow_external_processing,
            )
            if not profile.available:
                raise ProviderUnavailable(profile.unavailable_reason or "Strategy is unavailable")
        return project

    def _run_strategy(
        self,
        project_id: str,
        request: ChatRequest,
        conversation_id: str,
        snapshot: Any,
        *,
        add_user_message: bool = False,
    ) -> ChatResponse:
        run_id = self.store.create_run(
            project_id,
            "chat",
            {
                "question": request.question,
                "strategy_id": request.strategy_id,
                "top_k": request.top_k,
                "allow_external_processing": request.allow_external_processing,
            },
            progress=RunProgress(
                strategy_id=request.strategy_id,
                stage_id="query",
                total_queries=1,
            ),
            pipeline_snapshot=snapshot,
        )
        if add_user_message:
            self.store.add_message(
                conversation_id, "user", request.question, request.strategy_id, run_id
            )
        self.store.update_run(run_id, "running")
        started = perf_counter()
        try:
            if STRATEGIES[request.strategy_id].agentic:
                response = self._agentic(project_id, request, conversation_id, run_id, started)
            else:
                response = self._retrieval(project_id, request, conversation_id, run_id, started)
            self.store.add_message(
                conversation_id,
                "assistant",
                response.answer,
                response.strategy_id,
                response.run_id,
            )
            self.store.update_run(run_id, "completed", result=response.model_dump(mode="json"))
            return response
        except Exception as exc:
            self.store.update_run(run_id, "failed", error=str(exc))
            raise

    def _retrieval(
        self,
        project_id: str,
        request: ChatRequest,
        conversation_id: str,
        run_id: str,
        started: float,
    ) -> ChatResponse:
        index_dir = self.store.project_dir(project_id) / "index"
        engine = self.engine_factory(index_dir)
        engine.stage_callback = lambda stage_id: self.store.update_run_progress(
            run_id,
            RunProgress(
                strategy_id=request.strategy_id,
                stage_id=stage_id,
                total_queries=1,
            ),
        )
        hits, search_metrics = engine.search(request.question, request.strategy_id, request.top_k)
        generation_started = perf_counter()
        answer, usage = self.answerer.answer(request.question, hits)
        generation_ms = (perf_counter() - generation_started) * 1_000
        citation_hits = [hit for hit in hits if cites_document(answer, hit.doc_id)]
        citations = [
            Citation(
                doc_id=hit.doc_id,
                title=hit.title,
                path=hit.path,
                source_type=hit.source_type,
                quote=hit.text[:500],
            )
            for hit in citation_hits
        ]
        self.store.update_run_progress(
            run_id,
            RunProgress(
                strategy_id=request.strategy_id,
                stage_id="top_k",
                completed_queries=1,
                total_queries=1,
            ),
        )
        return ChatResponse(
            answer=answer,
            strategy_id=request.strategy_id,
            conversation_id=conversation_id,
            run_id=run_id,
            citations=citations,
            metrics=RunMetrics(
                retrieval_ms=search_metrics["retrieval_ms"],
                rerank_ms=search_metrics["rerank_ms"],
                generation_ms=generation_ms,
                total_ms=(perf_counter() - started) * 1_000,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                external_context_chars=int(
                    search_metrics["external_context_chars"] + usage["external_context_chars"]
                ),
            ),
        )

    def _agentic(
        self,
        project_id: str,
        request: ChatRequest,
        conversation_id: str,
        run_id: str,
        started: float,
    ) -> ChatResponse:
        index_dir = self.store.project_dir(project_id) / "index"
        database = index_dir / "documents.sqlite"
        dense_embedder = OpenAIEmbedder() if request.strategy_id == "agentic_dense" else None
        tools = CorpusTools(
            database,
            dense_index_dir=index_dir / "dense-openai" if dense_embedder else None,
            dense_embed=dense_embedder.embed if dense_embedder else None,
        )
        agent = self.agent_factory(
            tools=tools,
            model_name=os.getenv("OPENAI_MODEL", OPENAI_GENERATION_MODEL),
            client=self.answerer.client,
            stage_callback=lambda stage_id: self.store.update_run_progress(
                run_id,
                RunProgress(
                    strategy_id=request.strategy_id,
                    stage_id=stage_id,
                    total_queries=1,
                ),
            ),
        )
        answer, citations, trace, usage = agent.answer(request.question)
        self.store.update_run_progress(
            run_id,
            RunProgress(
                strategy_id=request.strategy_id,
                stage_id="answer",
                completed_queries=1,
                total_queries=1,
            ),
        )
        total_ms = (perf_counter() - started) * 1_000
        return ChatResponse(
            answer=answer,
            strategy_id=request.strategy_id,
            conversation_id=conversation_id,
            run_id=run_id,
            citations=citations,
            metrics=RunMetrics(
                generation_ms=total_ms,
                total_ms=total_ms,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                external_context_chars=usage["external_context_chars"],
            ),
            trace=trace,
        )
