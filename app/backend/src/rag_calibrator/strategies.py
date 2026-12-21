from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from time import perf_counter

from rag_calibrator.models import (
    PipelineEdge,
    PipelineSnapshot,
    PipelineStage,
    SearchHit,
    StrategyProfile,
)
from rag_calibrator.providers import (
    BGE_REVISION,
    NOMIC_REVISION,
    OPENAI_EMBED_MODEL,
    OPENAI_GENERATION_MODEL,
    BgeReranker,
    CohereReranker,
    NomicEmbedder,
    OpenAIEmbedder,
    ProviderUnavailable,
)
from rag_calibrator.retrieval import (
    documents_by_id,
    reciprocal_rank_fusion,
    search_dense,
    search_lexical,
)

STRATEGIES = {
    profile.id: profile
    for profile in (
        StrategyProfile(
            id="lexical_bm25",
            label="Recuperación Léxica — BM25",
            description="Recuperación léxica local con SQLite FTS5.",
            provider="SQLite FTS5",
        ),
        StrategyProfile(
            id="dense_local",
            label="Recuperación Semántica — Dense",
            description="Búsqueda semántica local con embeddings Nomic.",
            requires_dense=True,
            provider="Nomic",
        ),
        StrategyProfile(
            id="dense_openai",
            label="Recuperación Semántica — Dense",
            description="Búsqueda semántica con text-embedding-3-small de OpenAI.",
            requires_dense=True,
            remote_context=True,
            location="remote",
            provider=f"OpenAI · {OPENAI_EMBED_MODEL}",
        ),
        StrategyProfile(
            id="hybrid_rrf",
            label="Recuperación Híbrida por Fusión — RRF",
            description="Fusión local de recuperación léxica y semántica mediante RRF.",
            requires_dense=True,
            provider="SQLite FTS5 + Nomic",
        ),
        StrategyProfile(
            id="hybrid_rrf_openai",
            label="Fusión de Clasificación Recíproca — RRF",
            description="Fusión de BM25 con Dense API de OpenAI mediante RRF.",
            requires_dense=True,
            remote_context=True,
            location="mixed",
            provider=f"SQLite FTS5 + OpenAI · {OPENAI_EMBED_MODEL}",
        ),
        StrategyProfile(
            id="hybrid_rrf_bge",
            label="Recuperación Híbrida con Reranking — BGE",
            description="Candidatos híbridos reordenados localmente con BGE.",
            requires_dense=True,
            reranker="bge",
            provider="BAAI",
        ),
        StrategyProfile(
            id="hybrid_rrf_cohere",
            label="Recuperación Híbrida con Reranking — Cohere",
            description="Candidatos híbridos reordenados externamente con Cohere Rerank.",
            requires_dense=True,
            reranker="cohere",
            remote_context=True,
            location="mixed",
            provider="Cohere",
        ),
        StrategyProfile(
            id="agentic_search",
            label="Recuperación Agéntica — Documents (SQLite)",
            description="Agentic RAG con búsqueda léxica en Documents mediante SQLite FTS5.",
            agentic=True,
            remote_context=True,
            location="mixed",
            provider="OpenAI · SQLite FTS5",
        ),
        StrategyProfile(
            id="agentic_dense",
            label="Recuperación Agéntica — Documents (Dense)",
            description=(
                "Agentic RAG con búsqueda semántica Dense de OpenAI sobre el mismo Documents."
            ),
            requires_dense=True,
            agentic=True,
            remote_context=True,
            location="mixed",
            provider=f"OpenAI · {OPENAI_EMBED_MODEL}",
        ),
    )
}


def strategy_profile(
    strategy_id: str, *, allow_remote_context: bool = True
) -> StrategyProfile:
    profile = STRATEGIES.get(strategy_id)
    if profile is None:
        raise KeyError(f"Unknown strategy: {strategy_id}")
    reason = None
    if profile.remote_context and not allow_remote_context:
        reason = "El procesamiento externo no está autorizado para esta ejecución."
    elif strategy_id == "hybrid_rrf_cohere" and not os.getenv("COHERE_API_KEY"):
        reason = "Cohere no está configurado en el entorno local."
    elif strategy_id in {"agentic_search", "agentic_dense"} and not os.getenv("OPENAI_API_KEY"):
        reason = "OpenAI no está configurado en el entorno local."
    elif strategy_id in {"dense_openai", "hybrid_rrf_openai"} and not os.getenv(
        "OPENAI_API_KEY"
    ):
        reason = "OpenAI no está configurado en el entorno local."
    return profile.model_copy(update={"available": reason is None, "unavailable_reason": reason})


def list_strategies(*, allow_remote_context: bool = True) -> list[StrategyProfile]:
    return [
        strategy_profile(strategy_id, allow_remote_context=allow_remote_context)
        for strategy_id in STRATEGIES
    ]


def pipeline_snapshot(
    strategy_id: str, corpus_revision: str | None = None
) -> PipelineSnapshot:
    if strategy_id not in STRATEGIES:
        raise KeyError(f"Unknown strategy: {strategy_id}")
    stages = {
        "query": PipelineStage(
            id="query", label="Question", type="input", provider="RAG Calibrator"
        ),
        "bm25": PipelineStage(
            id="bm25", label="BM25", type="retriever", provider="SQLite FTS5"
        ),
        "nomic": PipelineStage(
            id="nomic",
            label="Dense",
            type="retriever",
            provider="Nomic",
            model_revision=NOMIC_REVISION,
        ),
        "openai_dense": PipelineStage(
            id="openai_dense",
            label="Dense",
            type="retriever",
            location="remote",
            provider=f"OpenAI · {OPENAI_EMBED_MODEL}",
            model_revision=OPENAI_EMBED_MODEL,
        ),
        "rrf": PipelineStage(
            id="rrf",
            label="RRF",
            type="fusion",
            provider="RAG Calibrator",
        ),
        "bge": PipelineStage(
            id="bge",
            label="Rerank (BGE)",
            type="reranker",
            provider="BAAI",
            model_revision=BGE_REVISION,
        ),
        "cohere": PipelineStage(
            id="cohere",
            label="Rerank",
            type="reranker",
            location="remote",
            provider="Cohere",
            model_revision=os.getenv("COHERE_RERANK_MODEL", "rerank-v4.0-fast"),
        ),
        "agent": PipelineStage(
            id="agent",
            label="Agente",
            type="agent",
            location="remote",
            provider="OpenAI",
            model_revision=os.getenv("OPENAI_MODEL", OPENAI_GENERATION_MODEL),
        ),
        "documents_fts5": PipelineStage(
            id="documents",
            label="Documents (SQLite + FTS5)",
            type="tools",
            provider="SQLite FTS5",
        ),
        "documents_dense": PipelineStage(
            id="documents",
            label="Documents (Dense)",
            type="tools",
            location="remote",
            provider=f"OpenAI · {OPENAI_EMBED_MODEL}",
            model_revision=OPENAI_EMBED_MODEL,
        ),
        "evidence": PipelineStage(
            id="evidence", label="Evidencia", type="evidence", provider="RAG Calibrator"
        ),
        "answer": PipelineStage(
            id="answer",
            label="Respuesta",
            type="output",
            location="remote",
            provider="OpenAI",
        ),
        "top_k": PipelineStage(
            id="top_k", label="Top-k", type="output", provider="RAG Calibrator"
        ),
    }
    paths = {
        "lexical_bm25": (["query", "bm25", "top_k"], [("query", "bm25"), ("bm25", "top_k")]),
        "dense_local": (["query", "nomic", "top_k"], [("query", "nomic"), ("nomic", "top_k")]),
        "dense_openai": (
            ["query", "openai_dense", "top_k"],
            [("query", "openai_dense"), ("openai_dense", "top_k")],
        ),
        "hybrid_rrf": (
            ["query", "bm25", "nomic", "rrf", "top_k"],
            [
                ("query", "bm25"),
                ("query", "nomic"),
                ("bm25", "rrf"),
                ("nomic", "rrf"),
                ("rrf", "top_k"),
            ],
        ),
        "hybrid_rrf_openai": (
            ["query", "bm25", "openai_dense", "rrf", "top_k"],
            [
                ("query", "bm25"),
                ("query", "openai_dense"),
                ("bm25", "rrf"),
                ("openai_dense", "rrf"),
                ("rrf", "top_k"),
            ],
        ),
        "hybrid_rrf_bge": (
            ["query", "bm25", "nomic", "rrf", "bge", "top_k"],
            [
                ("query", "bm25"),
                ("query", "nomic"),
                ("bm25", "rrf"),
                ("nomic", "rrf"),
                ("rrf", "bge"),
                ("bge", "top_k"),
            ],
        ),
        "hybrid_rrf_cohere": (
            ["query", "bm25", "nomic", "rrf", "cohere", "top_k"],
            [
                ("query", "bm25"),
                ("query", "nomic"),
                ("bm25", "rrf"),
                ("nomic", "rrf"),
                ("rrf", "cohere"),
                ("cohere", "top_k"),
            ],
        ),
        "agentic_search": (
            ["query", "agent", "documents_fts5", "evidence", "answer"],
            [
                ("query", "agent"),
                ("agent", "documents"),
                ("documents", "evidence"),
                ("evidence", "agent"),
                ("agent", "answer"),
            ],
        ),
        "agentic_dense": (
            ["query", "agent", "documents_dense", "evidence", "answer"],
            [
                ("query", "agent"),
                ("agent", "documents"),
                ("documents", "evidence"),
                ("evidence", "agent"),
                ("agent", "answer"),
            ],
        ),
    }
    stage_ids, connections = paths[strategy_id]
    return PipelineSnapshot(
        strategy_id=strategy_id,
        corpus_revision=corpus_revision,
        stages=[stages[stage_id] for stage_id in stage_ids],
        edges=[
            PipelineEdge(
                id=f"{source}-{target}",
                source=source,
                target=target,
                label="iteración" if (source, target) == ("evidence", "agent") else None,
            )
            for source, target in connections
        ],
    )


class StrategyEngine:
    def __init__(
        self,
        index_dir: Path,
        *,
        embedder: NomicEmbedder | None = None,
        openai_embedder: OpenAIEmbedder | None = None,
        bge: BgeReranker | None = None,
        cohere: CohereReranker | None = None,
        stage_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.index_dir = index_dir.resolve()
        self.database = self.index_dir / "documents.sqlite"
        self.embedder = embedder or NomicEmbedder()
        self.openai_embedder = openai_embedder or OpenAIEmbedder()
        self.bge = bge or BgeReranker()
        self.cohere = cohere or CohereReranker(
            model_name=os.getenv("COHERE_RERANK_MODEL", "rerank-v4.0-fast"),
            max_external_chars=int(os.getenv("RAG_CALIBRATOR_MAX_EXTERNAL_CHARS", "120000")),
        )
        self.stage_callback = stage_callback

    def search(
        self,
        question: str,
        strategy_id: str,
        top_k: int = 10,
        *,
        candidate_k: int = 50,
    ) -> tuple[list[SearchHit], dict[str, float]]:
        profile = STRATEGIES.get(strategy_id)
        if profile is None:
            raise KeyError(f"Unknown strategy: {strategy_id}")
        if profile.agentic:
            raise ValueError(
                "Agentic strategies are executed by ChatService, not the retrieval engine"
            )
        if not self.database.is_file():
            raise FileNotFoundError(f"Lexical index not found: {self.database}")
        dense_index_dir, dense_embedder = self._dense_resources(strategy_id)
        dense_files = (
            dense_index_dir / "dense.manifest.json",
            dense_index_dir / "embeddings.f16.npy",
            dense_index_dir / "dense.ids.jsonl",
        )
        if profile.requires_dense and not all(path.is_file() for path in dense_files):
            raise ProviderUnavailable("Build the local dense index before using this strategy")

        started = perf_counter()
        rerank_ms = 0.0
        external_chars = 0.0
        if strategy_id == "lexical_bm25":
            self._stage("bm25")
            hits = search_lexical(self.database, question, top_k)
        elif strategy_id in {"dense_local", "dense_openai"}:
            self._stage("openai_dense" if strategy_id == "dense_openai" else "nomic")
            hits = search_dense(
                dense_index_dir, self.database, question, dense_embedder.embed, top_k
            )
            if strategy_id == "dense_openai":
                external_chars = float(dense_embedder.last_external_chars)
        else:
            hits = self._hybrid_candidates(
                question,
                candidate_k,
                dense_index_dir,
                dense_embedder,
                "openai_dense" if strategy_id == "hybrid_rrf_openai" else "nomic",
            )
            if strategy_id == "hybrid_rrf_openai":
                external_chars = float(dense_embedder.last_external_chars)
            if strategy_id == "hybrid_rrf_bge":
                self._stage("bge")
                rerank_started = perf_counter()
                hits = self.bge.rerank(question, hits, top_k)
                rerank_ms = (perf_counter() - rerank_started) * 1_000
            elif strategy_id == "hybrid_rrf_cohere":
                self._stage("cohere")
                rerank_started = perf_counter()
                hits = self.cohere.rerank(question, hits, top_k)
                rerank_ms = (perf_counter() - rerank_started) * 1_000
                external_chars = float(getattr(self.cohere, "last_external_chars", 0))
            else:
                hits = hits[:top_k]
        self._stage("top_k")
        total_ms = (perf_counter() - started) * 1_000
        return hits, {
            "retrieval_ms": max(0.0, total_ms - rerank_ms),
            "rerank_ms": rerank_ms,
            "external_context_chars": external_chars,
        }

    def _hybrid_candidates(
        self,
        question: str,
        candidate_k: int,
        dense_index_dir: Path,
        dense_embedder: NomicEmbedder | OpenAIEmbedder,
        dense_stage: str,
    ) -> list[SearchHit]:
        self._stage("bm25")
        lexical = search_lexical(self.database, question, candidate_k)
        self._stage(dense_stage)
        dense = search_dense(
            dense_index_dir, self.database, question, dense_embedder.embed, candidate_k
        )
        fused = reciprocal_rank_fusion(
            [[hit.doc_id for hit in lexical], [hit.doc_id for hit in dense]], k=60
        )[:candidate_k]
        self._stage("rrf")
        documents = documents_by_id(self.database, [doc_id for doc_id, _ in fused])
        return [
            documents[doc_id].model_copy(update={"score": score})
            for doc_id, score in fused
            if doc_id in documents
        ]

    def _dense_resources(self, strategy_id: str) -> tuple[Path, NomicEmbedder | OpenAIEmbedder]:
        if strategy_id in {"dense_openai", "hybrid_rrf_openai"}:
            return self.index_dir / "dense-openai", self.openai_embedder
        return self.index_dir, self.embedder

    def _stage(self, stage_id: str) -> None:
        if self.stage_callback:
            self.stage_callback(stage_id)


def document_ids(hits: Sequence[SearchHit]) -> list[str]:
    return [hit.doc_id for hit in hits]
