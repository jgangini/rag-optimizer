from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from rag_calibrator.models import (
    CalibrationRequest,
    ConversationDetail,
    ConversationMessage,
    ConversationSummary,
    PipelineSnapshot,
    Project,
    RunProgress,
)


def calibrator_home() -> Path:
    configured = os.getenv("RAG_CALIBRATOR_HOME")
    if configured:
        return Path(configured).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "app" / "backend" / "pyproject.toml").is_file():
            return parent / "data"
    # ponytail: installed packages without a repository root retain the historical
    # relative default; deployments set RAG_CALIBRATOR_HOME explicitly.
    return Path("data").resolve()


def _slug(value: str) -> str:
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", value)
    slug = re.sub(r"[^a-z0-9]+", "-", words.casefold()).strip("-")
    return slug or "project"


def _integer_counts(value: object) -> dict[str, int] | None:
    return (
        {
            str(key): int(count)
            for key, count in value.items()
            if isinstance(count, int) and not isinstance(count, bool)
        }
        if isinstance(value, dict)
        else None
    )


def _corpus_metadata(
    corpus: Path,
) -> tuple[int, str | None, bool, dict[str, int] | None, dict[str, str] | None]:
    manifest_path = corpus / "manifest.json"
    manifest: dict[str, object] = {}
    if manifest_path.is_file():
        try:
            value = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = value if isinstance(value, dict) else {}
        except (OSError, json.JSONDecodeError):
            manifest = {}
    raw_counts = manifest.get("counts")
    counts = _integer_counts(raw_counts)
    raw_hashes = manifest.get("sha256")
    hashes = (
        {
            str(key): str(value)
            for key, value in raw_hashes.items()
            if isinstance(value, str) and value
        }
        if isinstance(raw_hashes, dict)
        else None
    )

    parquet = corpus / "corpus.parquet"
    legacy = corpus / "corpus.jsonl"
    if parquet.is_file():
        artifacts = manifest.get("artifacts")
        corpus_name = artifacts.get("corpus") if isinstance(artifacts, dict) else None
        valid = (
            manifest.get("schema_version") == 2
            and manifest.get("format") == "parquet"
            and corpus_name == "corpus.parquet"
            and bool(manifest.get("revision"))
        )
        if not valid:
            raise ValueError(
                f"Parquet corpus requires a valid v2 manifest.json: {corpus}"
            )
        return 2, str(manifest["revision"]), True, counts, hashes
    if not legacy.is_file():
        raise ValueError(
            f"Corpus directory must contain corpus.parquet with a v2 manifest "
            f"or legacy corpus.jsonl: {corpus}"
        )

    schema_version = int(manifest.get("schema_version", manifest.get("format_version", 1)))
    revision = manifest.get("revision")
    if not revision:
        logical = manifest.get("logical_sha256")
        if isinstance(logical, dict):
            revision = logical.get("corpus")
    if not revision:
        physical = manifest.get("sha256")
        if isinstance(physical, dict):
            revision = physical.get("corpus.jsonl")
    valid = bool(manifest) and (
        isinstance(manifest.get("sha256"), dict) or bool(manifest.get("revision"))
    )
    return schema_version, str(revision) if revision else None, valid, counts, hashes


def _json_object(value: RunProgress | PipelineSnapshot | dict[str, object]) -> str:
    payload = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
    return json.dumps(payload)


def _corpus_character_count(corpus: Path) -> int:
    from rag_calibrator.corpus_io import iter_rows

    return sum(len(str(row.get("text", ""))) for row in iter_rows(corpus, "corpus"))


def _project_contract(corpus: Path) -> tuple[str, str]:
    """Read optional project lifecycle metadata without changing the v2 contract."""

    manifest_path = corpus / "manifest.json"
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "parquet", "ready"
    manifest = value if isinstance(value, dict) else {}
    source_kind = manifest.get("source_kind", "parquet")
    if source_kind not in {"parquet", "markdown"}:
        raise ValueError(f"Unsupported corpus source_kind: {source_kind}")
    benchmark_status = manifest.get("benchmark_status", "ready")
    if benchmark_status not in {"exploratory", "ready"}:
        raise ValueError(f"Unsupported corpus benchmark_status: {benchmark_status}")
    return str(source_kind), str(benchmark_status)


def _validated_corpus_metadata(
    corpus: Path, *, strict: bool
) -> tuple[int, str | None, bool, dict[str, int] | None, dict[str, str] | None]:
    metadata = _corpus_metadata(corpus)
    if metadata[0] < 2:
        return metadata
    try:
        from rag_calibrator.corpus_io import validate_bundle

        validate_bundle(corpus, complete=True)
    except (ImportError, OSError, ValueError) as exc:
        if strict:
            raise ValueError(f"Invalid v2 corpus bundle: {exc}") from exc
        return metadata[0], metadata[1], False, metadata[3], metadata[4]
    return metadata[0], metadata[1], True, metadata[3], metadata[4]


def validate_project_corpus(
    project: Project, *, require_current_index: bool = False
) -> str | None:
    """Reject a changed v2 bundle or an index built from another revision."""

    if getattr(project, "schema_version", 1) < 2:
        return getattr(project, "corpus_revision", None)

    from rag_calibrator.corpus_io import bundle_revision, validate_bundle

    info = validate_bundle(Path(project.corpus_path), complete=True)
    live_revision = bundle_revision(info.root)
    if not project.manifest_valid or project.corpus_revision != live_revision:
        raise ValueError(
            "Project corpus revision changed; register the bundle again before continuing"
        )
    manifest_counts = _integer_counts(info.manifest.get("counts"))
    manifest_hashes = info.manifest.get("sha256")
    if project.manifest_counts != manifest_counts or project.manifest_hashes != manifest_hashes:
        raise ValueError(
            "Project corpus manifest changed; register the bundle again before continuing"
        )
    if require_current_index and project.index_revision != live_revision:
        raise ValueError("Project index revision does not match the current corpus revision")
    return live_revision


class ProjectStore:
    def __init__(self, home: Path | None = None) -> None:
        self.home = (home or calibrator_home()).resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.db_path = self.home / "calibrator.sqlite"
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def _initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    corpus_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    index_revision TEXT,
                    schema_version INTEGER,
                    corpus_revision TEXT,
                    manifest_valid INTEGER,
                    manifest_counts_json TEXT,
                    manifest_hashes_json TEXT,
                    character_count INTEGER NOT NULL DEFAULT 0,
                    source_kind TEXT NOT NULL DEFAULT 'parquet',
                    benchmark_status TEXT NOT NULL DEFAULT 'ready',
                    calibration_config_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    result_json TEXT,
                    progress_json TEXT,
                    pipeline_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS calibration_history (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'calibration',
                    corpus_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    result_json TEXT,
                    progress_json TEXT,
                    pipeline_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    archived_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    strategy_id TEXT,
                    run_id TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS answer_evaluations (
                    cache_key TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    corpus_revision TEXT NOT NULL,
                    query_id TEXT NOT NULL,
                    answer_hash TEXT NOT NULL,
                    judge_model TEXT NOT NULL,
                    rubric_version TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_conversations_project_created
                    ON conversations(project_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
                    ON messages(conversation_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_answer_evaluations_project_query
                    ON answer_evaluations(project_id, query_id);
                CREATE INDEX IF NOT EXISTS idx_calibration_history_updated
                    ON calibration_history(updated_at DESC);
                """
            )
            columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(runs)").fetchall()
            }
            if "progress_json" not in columns:
                connection.execute("ALTER TABLE runs ADD COLUMN progress_json TEXT")
            if "pipeline_json" not in columns:
                connection.execute("ALTER TABLE runs ADD COLUMN pipeline_json TEXT")
            project_columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(projects)").fetchall()
            }
            for name, definition in (
                ("schema_version", "INTEGER"),
                ("corpus_revision", "TEXT"),
                ("manifest_valid", "INTEGER"),
                ("manifest_counts_json", "TEXT"),
                ("manifest_hashes_json", "TEXT"),
                ("character_count", "INTEGER"),
                ("source_kind", "TEXT NOT NULL DEFAULT 'parquet'"),
                ("benchmark_status", "TEXT NOT NULL DEFAULT 'ready'"),
                ("calibration_config_json", "TEXT NOT NULL DEFAULT '{}'"),
            ):
                if name not in project_columns:
                    connection.execute(f"ALTER TABLE projects ADD COLUMN {name} {definition}")
            history_columns = {
                str(row["name"])
                for row in connection.execute(
                    "PRAGMA table_info(calibration_history)"
                ).fetchall()
            }
            if "kind" not in history_columns:
                connection.execute(
                    "ALTER TABLE calibration_history "
                    "ADD COLUMN kind TEXT NOT NULL DEFAULT 'calibration'"
                )
            self._migrate_project_metadata(connection)
            self._migrate_character_counts(connection)
            self._migrate_project_contracts(connection)

    @staticmethod
    def _migrate_project_metadata(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            "SELECT id, corpus_path FROM projects WHERE schema_version IS NULL"
        ).fetchall()
        for row in rows:
            try:
                metadata = _validated_corpus_metadata(
                    Path(row["corpus_path"]), strict=False
                )
            except (OSError, ValueError):
                metadata = (1, None, False, None, None)
            connection.execute(
                """UPDATE projects
                   SET schema_version = ?, corpus_revision = ?, manifest_valid = ?,
                       manifest_counts_json = ?, manifest_hashes_json = ?
                   WHERE id = ?""",
                (
                    metadata[0],
                    metadata[1],
                    int(metadata[2]),
                    json.dumps(metadata[3]) if metadata[3] is not None else None,
                    json.dumps(metadata[4]) if metadata[4] is not None else None,
                    row["id"],
                ),
            )

    @staticmethod
    def _migrate_character_counts(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            "SELECT id, corpus_path FROM projects WHERE character_count IS NULL"
        ).fetchall()
        for row in rows:
            try:
                count = _corpus_character_count(Path(row["corpus_path"]))
            except (OSError, ValueError):
                count = 0
            connection.execute(
                "UPDATE projects SET character_count = ? WHERE id = ?",
                (count, row["id"]),
            )

    @staticmethod
    def _migrate_project_contracts(connection: sqlite3.Connection) -> None:
        rows = connection.execute("SELECT id, corpus_path FROM projects").fetchall()
        for row in rows:
            try:
                source_kind, benchmark_status = _project_contract(Path(row["corpus_path"]))
            except (OSError, ValueError):
                source_kind, benchmark_status = "parquet", "ready"
            connection.execute(
                """UPDATE projects
                   SET source_kind = ?, benchmark_status = ?
                   WHERE id = ?""",
                (source_kind, benchmark_status, row["id"]),
            )

    def create_project(self, name: str, corpus_path: Path) -> Project:
        name = name.strip()
        if not name:
            raise ValueError("Project name cannot be empty")
        corpus = corpus_path.expanduser().resolve()
        if not corpus.is_dir():
            raise ValueError(f"Corpus directory does not exist: {corpus}")
        (
            schema_version,
            corpus_revision,
            manifest_valid,
            manifest_counts,
            manifest_hashes,
        ) = _validated_corpus_metadata(corpus, strict=True)
        character_count = _corpus_character_count(corpus)
        source_kind, benchmark_status = _project_contract(corpus)
        base = _slug(name)
        project_id = base
        with self.connect() as connection:
            suffix = 2
            while connection.execute(
                "SELECT 1 FROM projects WHERE id = ?", (project_id,)
            ).fetchone():
                project_id = f"{base}-{suffix}"
                suffix += 1
            project = Project(
                id=project_id,
                name=name,
                corpus_path=str(corpus),
                schema_version=schema_version,
                corpus_revision=corpus_revision,
                manifest_valid=manifest_valid,
                manifest_counts=manifest_counts,
                manifest_hashes=manifest_hashes,
                character_count=character_count,
                source_kind=source_kind,
                benchmark_status=benchmark_status,
            )
            connection.execute(
                """INSERT INTO projects(
                    id, name, corpus_path, created_at, index_revision,
                    schema_version, corpus_revision, manifest_valid,
                    manifest_counts_json, manifest_hashes_json, character_count,
                    source_kind, benchmark_status
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    project.id,
                    project.name,
                    project.corpus_path,
                    project.created_at.isoformat(),
                    project.index_revision,
                    project.schema_version,
                    project.corpus_revision,
                    int(project.manifest_valid),
                    json.dumps(project.manifest_counts)
                    if project.manifest_counts is not None
                    else None,
                    json.dumps(project.manifest_hashes)
                    if project.manifest_hashes is not None
                    else None,
                    project.character_count,
                    project.source_kind,
                    project.benchmark_status,
                ),
            )
        self.project_dir(project.id).mkdir(parents=True, exist_ok=True)
        return project

    def list_projects(self) -> list[Project]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM projects ORDER BY created_at").fetchall()
        return [self._project(row) for row in rows]

    def get_project(self, project_id: str) -> Project:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown project: {project_id}")
        return self._project(row)

    def set_index_revision(self, project_id: str, revision: str) -> None:
        with self.connect() as connection:
            cursor = connection.execute(
                "UPDATE projects SET index_revision = ? WHERE id = ?", (revision, project_id)
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown project: {project_id}")

    def refresh_project_corpus(self, project_id: str) -> Project:
        """Refresh metadata after atomically publishing a new corpus revision."""

        project = self.get_project(project_id)
        corpus = Path(project.corpus_path)
        (
            schema_version,
            corpus_revision,
            manifest_valid,
            manifest_counts,
            manifest_hashes,
        ) = _validated_corpus_metadata(corpus, strict=True)
        character_count = _corpus_character_count(corpus)
        source_kind, benchmark_status = _project_contract(corpus)
        with self.connect() as connection:
            connection.execute(
                """UPDATE projects
                   SET index_revision = NULL, schema_version = ?, corpus_revision = ?,
                       manifest_valid = ?, manifest_counts_json = ?,
                       manifest_hashes_json = ?, character_count = ?, source_kind = ?,
                       benchmark_status = ?
                   WHERE id = ?""",
                (
                    schema_version,
                    corpus_revision,
                    int(manifest_valid),
                    json.dumps(manifest_counts) if manifest_counts is not None else None,
                    json.dumps(manifest_hashes) if manifest_hashes is not None else None,
                    character_count,
                    source_kind,
                    benchmark_status,
                    project_id,
                ),
            )
        return self.get_project(project_id)

    def get_answer_evaluation(self, cache_key: str) -> dict[str, object] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT result_json FROM answer_evaluations WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        return json.loads(row["result_json"]) if row is not None else None

    def put_answer_evaluation(
        self,
        cache_key: str,
        *,
        project_id: str,
        corpus_revision: str | None,
        query_id: str,
        answer_hash: str,
        judge_model: str,
        rubric_version: str,
        result: dict[str, object],
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO answer_evaluations(
                       cache_key, project_id, corpus_revision, query_id, answer_hash,
                       judge_model, rubric_version, result_json, created_at
                   ) VALUES(?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(cache_key) DO NOTHING""",
                (
                    cache_key,
                    project_id,
                    corpus_revision or "",
                    query_id,
                    answer_hash,
                    judge_model,
                    rubric_version,
                    json.dumps(result),
                    datetime.now(UTC).isoformat(),
                ),
            )

    def project_dir(self, project_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", project_id):
            raise ValueError("Invalid project id")
        target = (self.home / "projects" / project_id).resolve()
        root = (self.home / "projects").resolve()
        if target != root and root not in target.parents:
            raise ValueError("Project path escaped local data directory")
        return target

    def delete_project(self, project_id: str) -> None:
        project = self.get_project(project_id)
        with self.connect() as connection:
            active = connection.execute(
                """SELECT 1 FROM runs
                WHERE project_id = ? AND status IN (
                    'pending', 'planning', 'awaiting_approval', 'running',
                    'pause_requested', 'paused', 'validating', 'analyzing',
                    'cancel_requested'
                )
                LIMIT 1""",
                (project_id,),
            ).fetchone()
            if active is not None:
                raise ValueError("Project cannot be deleted while a run is active")
            connection.execute(
                """INSERT INTO calibration_history(
                       id, project_id, kind, corpus_name, status, config_json, result_json,
                       progress_json, pipeline_json, error, created_at, updated_at, archived_at
                   )
                   SELECT id, project_id, kind, ?, status, config_json, result_json,
                          progress_json, pipeline_json, error, created_at, updated_at, ?
                   FROM runs
                   WHERE project_id = ? AND kind IN ('calibration', 'calibration_experiment')
                     AND status IN ('completed', 'incomplete', 'failed', 'cancelled')
                   ON CONFLICT(id) DO NOTHING""",
                (project.name, datetime.now(UTC).isoformat(), project_id),
            )
            cursor = connection.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown project: {project_id}")

        project_dir = self.project_dir(project_id)
        if project_dir.exists():
            shutil.rmtree(project_dir)
        corpus = Path(project.corpus_path).resolve()
        managed_corpora = (self.home / "corpora").resolve()
        if managed_corpora in corpus.parents and corpus.exists():
            shutil.rmtree(corpus)

    def request_project_cancellation(self, project_id: str) -> list[str]:
        self.get_project(project_id)
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT id FROM runs
                   WHERE project_id = ? AND status IN (
                       'pending', 'planning', 'awaiting_approval', 'running',
                       'pause_requested', 'paused', 'validating', 'analyzing',
                       'cancel_requested'
                   )""",
                (project_id,),
            ).fetchall()
            connection.execute(
                """UPDATE runs
                   SET status = CASE
                           WHEN kind = 'calibration_experiment'
                                AND status IN ('planning', 'awaiting_approval', 'paused')
                               THEN 'cancelled'
                           ELSE 'cancel_requested'
                       END,
                       updated_at = ?
                   WHERE project_id = ? AND status IN (
                       'pending', 'planning', 'awaiting_approval', 'running',
                       'pause_requested', 'paused', 'validating', 'analyzing'
                   )""",
                (datetime.now(UTC).isoformat(), project_id),
            )
        return [str(row["id"]) for row in rows]

    def recover_interrupted_runs(self) -> list[str]:
        """Close ordinary jobs and pause resumable experiments after a restart."""
        with self.connect() as connection:
            recovered_at = datetime.now(UTC).isoformat()
            rows = connection.execute(
                """SELECT id, kind, status, result_json FROM runs WHERE status IN (
                    'pending', 'running', 'pause_requested', 'validating', 'analyzing',
                    'cancel_requested'
                )"""
            ).fetchall()
            connection.execute(
                """UPDATE runs
                   SET status = CASE
                           WHEN status = 'cancel_requested' THEN 'cancelled'
                           WHEN kind = 'calibration_experiment' THEN 'paused'
                           ELSE 'failed'
                       END,
                       error = CASE
                           WHEN status = 'cancel_requested' THEN NULL
                           WHEN kind = 'calibration_experiment' THEN NULL
                           ELSE 'Run interrupted by service restart'
                       END,
                       updated_at = ?
                   WHERE status IN (
                       'pending', 'running', 'pause_requested', 'validating', 'analyzing',
                       'cancel_requested'
                   )""",
                (recovered_at,),
            )
            has_campaign_trials = connection.execute(
                """SELECT 1 FROM sqlite_master
                   WHERE type = 'table' AND name = 'campaign_trials'"""
            ).fetchone()
            for row in rows:
                if row["kind"] != "calibration_experiment":
                    continue
                recovered_status = (
                    "cancelled" if row["status"] == "cancel_requested" else "paused"
                )
                result = json.loads(row["result_json"]) if row["result_json"] else {}
                progress = result.get("progress")
                if isinstance(progress, dict):
                    progress.update(
                        status=recovered_status,
                        active_strategy_id=None,
                        active_trial_id=None,
                        updated_at=recovered_at,
                        message=(
                            "Campaña cancelada durante el reinicio"
                            if recovered_status == "cancelled"
                            else "Campaña pausada tras reiniciar el servicio"
                        ),
                    )
                    for strategy in progress.get("strategy_progress", []):
                        if not isinstance(strategy, dict):
                            continue
                        if recovered_status == "cancelled":
                            if strategy.get("status") not in {"completed", "failed"}:
                                strategy["status"] = "cancelled"
                            strategy["is_final"] = True
                        elif strategy.get("status") == "running":
                            strategy["status"] = "pending"
                        latest = strategy.get("latest_trial")
                        if isinstance(latest, dict) and latest.get("status") == "running":
                            latest["status"] = (
                                "cancelled"
                                if recovered_status == "cancelled"
                                else "pending"
                            )
                    result["progress"] = progress
                    connection.execute(
                        "UPDATE runs SET result_json = ? WHERE id = ?",
                        (json.dumps(result, ensure_ascii=False), row["id"]),
                    )
                if has_campaign_trials is None:
                    continue
                trial_status = "cancelled" if recovered_status == "cancelled" else "pending"
                active_trials = connection.execute(
                    """SELECT trial_id, payload_json FROM campaign_trials
                       WHERE experiment_id = ? AND status = 'running'""",
                    (row["id"],),
                ).fetchall()
                for trial in active_trials:
                    payload = json.loads(trial["payload_json"])
                    payload["status"] = trial_status
                    connection.execute(
                        """UPDATE campaign_trials
                           SET status = ?, payload_json = ?, updated_at = ?
                           WHERE experiment_id = ? AND trial_id = ?""",
                        (
                            trial_status,
                            json.dumps(
                                payload,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                            recovered_at,
                            row["id"],
                            trial["trial_id"],
                        ),
                    )
        return [str(row["id"]) for row in rows]

    def create_conversation(self, project_id: str, conversation_id: str | None = None) -> str:
        self.get_project(project_id)
        identifier = conversation_id or f"conv_{uuid4().hex}"
        if len(identifier) > 128 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", identifier):
            raise ValueError("Invalid conversation id")
        now = datetime.now(UTC).isoformat()
        with self.connect() as connection:
            existing = connection.execute(
                "SELECT project_id FROM conversations WHERE id = ?", (identifier,)
            ).fetchone()
            if existing is not None and existing["project_id"] != project_id:
                raise ValueError("Conversation belongs to a different project")
            if existing is None:
                connection.execute(
                    "INSERT INTO conversations(id, project_id, created_at) VALUES(?,?,?)",
                    (identifier, project_id, now),
                )
        return identifier

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        strategy_id: str | None = None,
        run_id: str | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO messages(
                    conversation_id, role, content, strategy_id, run_id, created_at
                ) VALUES(?,?,?,?,?,?)""",
                (
                    conversation_id,
                    role,
                    content,
                    strategy_id,
                    run_id,
                    datetime.now(UTC).isoformat(),
                ),
            )

    def list_conversations(
        self,
        *,
        search: str | None = None,
        project_id: str | None = None,
        limit: int = 50,
    ) -> list[ConversationSummary]:
        if project_id is not None:
            self.get_project(project_id)
        if not 1 <= limit <= 100:
            raise ValueError("Conversation limit must be between 1 and 100")
        conditions: list[str] = []
        parameters: list[object] = []
        if project_id is not None:
            conditions.append("c.project_id = ?")
            parameters.append(project_id)
        query = (search or "").strip()
        if query:
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            conditions.append(
                "EXISTS (SELECT 1 FROM messages sm WHERE sm.conversation_id = c.id "
                "AND sm.content LIKE ? ESCAPE '\\')"
            )
            parameters.append(f"%{escaped}%")
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        parameters.append(limit)
        with self.connect() as connection:
            rows = connection.execute(
                f"""SELECT c.id, c.project_id, c.created_at,
                       COALESCE(
                           NULLIF(TRIM((
                               SELECT substr(first.content, 1, 120)
                               FROM messages first
                               WHERE first.conversation_id = c.id AND first.role = 'user'
                               ORDER BY first.id LIMIT 1
                           )), ''),
                           'Nueva conversación'
                       ) AS title,
                       SUM(CASE WHEN m.role = 'user' THEN 1 ELSE 0 END) AS turns,
                       COALESCE((
                           SELECT substr(last.content, 1, 180)
                           FROM messages last
                           WHERE last.conversation_id = c.id
                           ORDER BY last.id DESC LIMIT 1
                       ), '') AS last_message_preview,
                       COALESCE(MAX(m.created_at), c.created_at) AS updated_at
                    FROM conversations c
                    LEFT JOIN messages m ON m.conversation_id = c.id
                    {where}
                    GROUP BY c.id, c.project_id, c.created_at
                    ORDER BY updated_at DESC, c.id DESC
                    LIMIT ?""",
                parameters,
            ).fetchall()
        return [
            ConversationSummary(
                id=row["id"],
                project_id=row["project_id"],
                title=row["title"],
                turns=int(row["turns"] or 0),
                last_message_preview=row["last_message_preview"],
                created_at=datetime.fromisoformat(row["created_at"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
            for row in rows
        ]

    def get_conversation(self, conversation_id: str) -> ConversationDetail:
        with self.connect() as connection:
            conversation = connection.execute(
                """SELECT c.id, c.project_id, c.created_at,
                          COALESCE(
                              NULLIF(TRIM((
                                  SELECT substr(first.content, 1, 120)
                                  FROM messages first
                                  WHERE first.conversation_id = c.id AND first.role = 'user'
                                  ORDER BY first.id LIMIT 1
                              )), ''),
                              'Nueva conversación'
                          ) AS title,
                          SUM(CASE WHEN m.role = 'user' THEN 1 ELSE 0 END) AS turns,
                          COALESCE((
                              SELECT substr(last.content, 1, 180)
                              FROM messages last
                              WHERE last.conversation_id = c.id
                              ORDER BY last.id DESC LIMIT 1
                          ), '') AS last_message_preview,
                          COALESCE(MAX(m.created_at), c.created_at) AS updated_at
                   FROM conversations c
                   LEFT JOIN messages m ON m.conversation_id = c.id
                   WHERE c.id = ?
                   GROUP BY c.id, c.project_id, c.created_at""",
                (conversation_id,),
            ).fetchone()
            if conversation is None:
                raise KeyError(f"Unknown conversation: {conversation_id}")
            rows = connection.execute(
                """SELECT m.*, r.result_json
                   FROM messages m
                   LEFT JOIN runs r ON r.id = m.run_id
                   WHERE m.conversation_id = ?
                   ORDER BY m.id""",
                (conversation_id,),
            ).fetchall()
        messages = []
        for row in rows:
            response = None
            if row["role"] == "assistant" and row["result_json"]:
                try:
                    value = json.loads(row["result_json"])
                    response = value if isinstance(value, dict) else None
                except json.JSONDecodeError:
                    response = None
            messages.append(
                ConversationMessage(
                    id=int(row["id"]),
                    role=row["role"],
                    content=row["content"],
                    strategy_id=row["strategy_id"],
                    run_id=row["run_id"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    response=response,
                )
            )
        return ConversationDetail(
            id=conversation["id"],
            project_id=conversation["project_id"],
            title=conversation["title"],
            turns=int(conversation["turns"] or 0),
            last_message_preview=conversation["last_message_preview"],
            created_at=datetime.fromisoformat(conversation["created_at"]),
            updated_at=datetime.fromisoformat(conversation["updated_at"]),
            messages=messages,
        )

    def delete_conversation(self, conversation_id: str) -> None:
        with self.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown conversation: {conversation_id}")

    def get_calibration_config(self, project_id: str) -> CalibrationRequest:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT calibration_config_json FROM projects WHERE id = ?",
                (project_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown project: {project_id}")
        return CalibrationRequest.model_validate_json(row["calibration_config_json"] or "{}")

    def resolve_calibration_sample(self, project_id: str, reference: str) -> Path:
        self.get_project(project_id)
        if not re.fullmatch(r"evaluation-samples/[a-f0-9]{32}\.jsonl", reference):
            raise ValueError("Evaluation sample must be a project-local JSONL reference")
        samples = (self.project_dir(project_id) / "evaluation-samples").resolve()
        target = (self.project_dir(project_id) / reference).resolve()
        if samples not in target.parents or not target.is_file():
            raise ValueError("Evaluation sample was not found in the project")
        return target

    def normalize_calibration_config(
        self, project_id: str, config: CalibrationRequest
    ) -> CalibrationRequest:
        project = self.get_project(project_id)
        if config.evaluation_file:
            sample = self.resolve_calibration_sample(project_id, config.evaluation_file)
            limit = sum(1 for line in sample.read_text(encoding="utf-8").splitlines() if line)
        else:
            limit = int((project.manifest_counts or {}).get("queries", config.sample_size))
        if limit < 1:
            raise ValueError("Calibration requires at least one evaluation query")
        return config.model_copy(update={"sample_size": min(config.sample_size, limit)})

    def set_calibration_config(
        self, project_id: str, config: CalibrationRequest
    ) -> CalibrationRequest:
        config = self.normalize_calibration_config(project_id, config)
        with self.connect() as connection:
            cursor = connection.execute(
                "UPDATE projects SET calibration_config_json = ? WHERE id = ?",
                (config.model_dump_json(), project_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown project: {project_id}")
        return config

    def create_run(
        self,
        project_id: str,
        kind: str,
        config: dict[str, object],
        *,
        progress: RunProgress | dict[str, object] | None = None,
        pipeline_snapshot: PipelineSnapshot | dict[str, object] | None = None,
    ) -> str:
        project = self.get_project(project_id)
        config = {
            **config,
            "corpus_snapshot": {
                "schema_version": project.schema_version,
                "corpus_revision": project.corpus_revision,
                "manifest_hashes": project.manifest_hashes,
            },
        }
        run_id = f"run_{uuid4().hex}"
        now = datetime.now(UTC).isoformat()
        initial_progress = progress or RunProgress()
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO runs(
                    id, project_id, kind, status, config_json, progress_json,
                    pipeline_json, created_at, updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    run_id,
                    project_id,
                    kind,
                    "pending",
                    json.dumps(config),
                    _json_object(initial_progress),
                    _json_object(pipeline_snapshot) if pipeline_snapshot is not None else None,
                    now,
                    now,
                ),
            )
        return run_id

    def update_run_progress(
        self,
        run_id: str,
        progress: RunProgress | dict[str, object],
        pipeline_snapshot: PipelineSnapshot | dict[str, object] | None = None,
    ) -> None:
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE runs
                   SET progress_json = ?,
                       pipeline_json = COALESCE(?, pipeline_json),
                       updated_at = ?
                   WHERE id = ?""",
                (
                    _json_object(progress),
                    _json_object(pipeline_snapshot) if pipeline_snapshot is not None else None,
                    datetime.now(UTC).isoformat(),
                    run_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown run: {run_id}")

    def update_run(
        self,
        run_id: str,
        status: str,
        *,
        result: dict[str, object] | None = None,
        error: str | None = None,
        honor_cancellation: bool = False,
        expected_status: str | None = None,
    ) -> bool:
        cancelled_result = {**(result or {}), "cancelled": True}
        cancelled_result.pop("recommendation", None)
        status_guard = " AND status = ?" if expected_status is not None else ""
        parameters = (
            honor_cancellation,
            status,
            honor_cancellation,
            json.dumps(cancelled_result),
            json.dumps(result) if result is not None else None,
            honor_cancellation,
            error,
            datetime.now(UTC).isoformat(),
            run_id,
        )
        if expected_status is not None:
            parameters += (expected_status,)
        with self.connect() as connection:
            cursor = connection.execute(
                f"""UPDATE runs
                   SET status = CASE
                           WHEN ? AND status = 'cancel_requested' THEN 'cancelled'
                           ELSE ?
                       END,
                       result_json = CASE
                           WHEN ? AND status = 'cancel_requested' THEN ?
                           ELSE ?
                       END,
                       error = CASE
                           WHEN ? AND status = 'cancel_requested' THEN NULL
                           ELSE ?
                       END,
                       updated_at = ?
                   WHERE id = ?{status_guard}""",
                parameters,
            )
            if cursor.rowcount == 1:
                return True
            if connection.execute(
                "SELECT 1 FROM runs WHERE id = ?", (run_id,)
            ).fetchone() is None:
                raise KeyError(f"Unknown run: {run_id}")
        return False

    def start_run(self, run_id: str) -> bool:
        """Atomically claim a pending run, preserving a concurrent cancellation request."""
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE runs SET status = 'running', updated_at = ?
                   WHERE id = ? AND status = 'pending'""",
                (datetime.now(UTC).isoformat(), run_id),
            )
            if cursor.rowcount == 1:
                return True
            if connection.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone() is None:
                raise KeyError(f"Unknown run: {run_id}")
            return False

    def request_run_cancellation(self, run_id: str) -> str:
        """Request cancellation without reviving a run that already reached a terminal state."""
        with self.connect() as connection:
            connection.execute(
                """UPDATE runs
                   SET status = CASE
                           WHEN kind = 'calibration_experiment'
                                AND status IN ('planning', 'awaiting_approval', 'paused')
                               THEN 'cancelled'
                           ELSE 'cancel_requested'
                       END,
                       updated_at = ?
                   WHERE id = ? AND status IN (
                       'pending', 'planning', 'awaiting_approval', 'running',
                       'pause_requested', 'paused', 'validating', 'analyzing'
                   )""",
                (datetime.now(UTC).isoformat(), run_id),
            )
            row = connection.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown run: {run_id}")
        return str(row["status"])

    def list_calibration_runs(self, project_id: str) -> list[dict[str, object]]:
        self.get_project(project_id)
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT id FROM runs
                   WHERE project_id = ? AND kind = 'calibration'
                     AND status IN ('completed', 'incomplete')
                   ORDER BY updated_at DESC""",
                (project_id,),
            ).fetchall()
        return [self.get_run(str(row["id"])) for row in rows]

    def list_calibration_history(self) -> list[dict[str, object]]:
        """Return terminal calibrations, including those archived with a deleted corpus."""

        with self.connect() as connection:
            rows = connection.execute(
                """SELECT r.id, r.project_id, r.kind, r.status, r.config_json,
                          r.result_json, r.progress_json, r.pipeline_json, r.error,
                          r.created_at, r.updated_at, p.name AS corpus_name, 0 AS archived
                   FROM runs r
                   JOIN projects p ON p.id = r.project_id
                   WHERE r.kind = 'calibration'
                     AND r.status IN ('completed', 'incomplete')
                   UNION ALL
                   SELECT h.id, h.project_id, h.kind, h.status, h.config_json,
                          h.result_json, h.progress_json, h.pipeline_json, h.error,
                          h.created_at, h.updated_at, h.corpus_name, 1 AS archived
                   FROM calibration_history h
                   WHERE h.kind = 'calibration' AND h.status IN ('completed', 'incomplete')
                   ORDER BY updated_at DESC"""
            ).fetchall()
        return [
            {
                "id": row["id"],
                "project_id": row["project_id"],
                "kind": row["kind"],
                "status": row["status"],
                "config": json.loads(row["config_json"]),
                "result": json.loads(row["result_json"]) if row["result_json"] else None,
                "progress": (
                    json.loads(row["progress_json"])
                    if row["progress_json"]
                    else RunProgress().model_dump(mode="json")
                ),
                "pipeline_snapshot": (
                    json.loads(row["pipeline_json"]) if row["pipeline_json"] else None
                ),
                "error": row["error"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "corpus_name": row["corpus_name"],
                "archived": bool(row["archived"]),
            }
            for row in rows
        ]

    def delete_calibration_run(self, project_id: str, run_id: str) -> None:
        """Delete one terminal calibration without ever cancelling an active run."""
        with self.connect() as connection:
            cursor = connection.execute(
                """DELETE FROM runs
                   WHERE id = ? AND project_id = ? AND kind = 'calibration'
                     AND status IN ('completed', 'incomplete', 'failed', 'cancelled')""",
                (run_id, project_id),
            )
            if cursor.rowcount == 1:
                return
            row = connection.execute(
                "SELECT project_id, kind, status FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None or row["project_id"] != project_id or row["kind"] != "calibration":
            raise KeyError("Calibration not found")
        raise ValueError("Calibration is still active")

    def delete_calibration_history_run(self, run_id: str) -> None:
        """Delete a terminal calibration from either live data or historical storage."""

        with self.connect() as connection:
            archived = connection.execute(
                "DELETE FROM calibration_history WHERE id = ? AND kind = 'calibration'",
                (run_id,),
            )
            if archived.rowcount == 1:
                return
            live = connection.execute(
                """DELETE FROM runs
                   WHERE id = ? AND kind = 'calibration'
                     AND status IN ('completed', 'incomplete', 'failed', 'cancelled')""",
                (run_id,),
            )
            if live.rowcount == 1:
                return
            row = connection.execute(
                "SELECT kind, status FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None or row["kind"] != "calibration":
            raise KeyError("Calibration not found")
        raise ValueError("Calibration is still active")

    def get_run(self, run_id: str) -> dict[str, object]:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown run: {run_id}")
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "kind": row["kind"],
            "status": row["status"],
            "config": json.loads(row["config_json"]),
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "progress": (
                json.loads(row["progress_json"])
                if row["progress_json"]
                else RunProgress().model_dump(mode="json")
            ),
            "pipeline_snapshot": (
                json.loads(row["pipeline_json"]) if row["pipeline_json"] else None
            ),
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _project(row: sqlite3.Row) -> Project:
        return Project(
            id=row["id"],
            name=row["name"],
            corpus_path=row["corpus_path"],
            created_at=datetime.fromisoformat(row["created_at"]),
            index_revision=row["index_revision"],
            schema_version=int(row["schema_version"] or 1),
            corpus_revision=row["corpus_revision"],
            manifest_valid=bool(row["manifest_valid"]),
            manifest_counts=(
                json.loads(row["manifest_counts_json"])
                if row["manifest_counts_json"]
                else None
            ),
            manifest_hashes=(
                json.loads(row["manifest_hashes_json"])
                if row["manifest_hashes_json"]
                else None
            ),
            character_count=int(row["character_count"] or 0),
            source_kind=str(row["source_kind"] or "parquet"),
            benchmark_status=str(row["benchmark_status"] or "ready"),
        )
