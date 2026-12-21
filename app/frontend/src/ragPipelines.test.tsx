import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { flowEdges, pipelineStageStatuses, RagArchitectureFlow, shouldAnimateEdge } from './components/RagArchitectureFlow';
import { strategyToPipeline } from './ragPipelines';

describe('strategyToPipeline', () => {
  it('connects the Parquet artifacts from questions to relevance judgments and corpus documents', () => {
    const edges = flowEdges([
      { source: 'queries', target: 'qrels' },
      { source: 'qrels', target: 'corpus' },
    ], undefined, false);

    expect(edges.map((edge) => edge.source + '->' + edge.target)).toEqual([
      'queries->qrels',
      'qrels->corpus',
    ]);
  });

  it.each([
    ['lexical_bm25', ['question', 'bm25', 'top-k'], ['question->bm25', 'bm25->top-k']],
    ['dense_local', ['question', 'nomic', 'top-k'], ['question->nomic', 'nomic->top-k']],
    ['dense_openai', ['question', 'openai_dense', 'top-k'], ['question->openai_dense', 'openai_dense->top-k']],
    ['hybrid_rrf', ['question', 'bm25', 'nomic', 'rrf', 'top-k'], ['question->bm25', 'question->nomic', 'bm25->rrf', 'nomic->rrf', 'rrf->top-k']],
    ['hybrid_rrf_openai', ['question', 'bm25', 'openai_dense', 'rrf', 'top-k'], ['question->bm25', 'question->openai_dense', 'bm25->rrf', 'openai_dense->rrf', 'rrf->top-k']],
    ['hybrid_rrf_bge', ['question', 'bm25', 'nomic', 'rrf', 'reranker', 'top-k'], ['question->bm25', 'question->nomic', 'bm25->rrf', 'nomic->rrf', 'rrf->reranker', 'reranker->top-k']],
    ['hybrid_rrf_cohere', ['question', 'bm25', 'nomic', 'rrf', 'reranker', 'top-k'], ['question->bm25', 'question->nomic', 'bm25->rrf', 'nomic->rrf', 'rrf->reranker', 'reranker->top-k']],
    ['agentic_search', ['question', 'agent', 'documents', 'evidence', 'answer'], ['question->agent', 'agent->documents', 'documents->evidence', 'evidence->agent', 'agent->answer']],
    ['agentic_dense', ['question', 'agent', 'documents', 'evidence', 'answer'], ['question->agent', 'agent->documents', 'documents->evidence', 'evidence->agent', 'agent->answer']],
  ])('maps %s to its reproducible topology', (strategyId, stageIds, connections) => {
    const pipeline = strategyToPipeline(strategyId);
    expect(pipeline.stages.map((stage) => stage.id)).toEqual(stageIds);
    expect(pipeline.edges.map((edge) => edge.source + '->' + edge.target)).toEqual(connections);
  });

  it('marks only remote providers outside the local boundary', () => {
    const cohere = strategyToPipeline('hybrid_rrf_cohere').stages.find((stage) => stage.id === 'reranker');
    const bge = strategyToPipeline('hybrid_rrf_bge').stages.find((stage) => stage.id === 'reranker');
    expect(cohere?.location).toBe('external');
    expect(bge?.location).toBe('local');
    expect(strategyToPipeline('dense_openai').stages.find((stage) => stage.id === 'openai_dense')?.location).toBe('external');
  });

  it('marks active-stage ancestors completed and descendants pending', () => {
    const pipeline = strategyToPipeline('hybrid_rrf_bge');
    const statuses = pipelineStageStatuses(pipeline.stages, pipeline.edges, 'reranker', 'running');
    expect(statuses.get('question')).toBe('completed');
    expect(statuses.get('bm25')).toBe('completed');
    expect(statuses.get('nomic')).toBe('completed');
    expect(statuses.get('rrf')).toBe('completed');
    expect(statuses.get('reranker')).toBe('active');
    expect(statuses.get('top-k')).toBe('pending');
  });

  it('does not treat the Agentic feedback edge as completed forward progress', () => {
    const pipeline = strategyToPipeline('agentic_search');
    const statuses = pipelineStageStatuses(pipeline.stages, pipeline.edges, 'agent', 'running');
    expect(statuses.get('question')).toBe('completed');
    expect(statuses.get('agent')).toBe('active');
    expect(statuses.get('documents')).toBe('pending');
    expect(statuses.get('evidence')).toBe('pending');
  });

  it('exposes distinct lexical and Dense Documents tools over the same document contract', () => {
    const fts5Documents = strategyToPipeline('agentic_search').stages.find((stage) => stage.id === 'documents');
    const denseDocuments = strategyToPipeline('agentic_dense').stages.find((stage) => stage.id === 'documents');
    expect(fts5Documents?.label).toBe('Documents (SQLite + FTS5)');
    expect(fts5Documents?.provider).toBe('SQLite FTS5');
    expect(denseDocuments?.label).toBe('Documents (Dense)');
    expect(denseDocuments?.provider).toBe('OpenAI · text-embedding-3-small');
    expect(denseDocuments?.location).toBe('external');
  });
});

describe('RagArchitectureFlow accessibility', () => {
  it('keeps the linear fallback visible and disables edge motion when motion is reduced', () => {
    Object.defineProperty(window, 'matchMedia', {
      configurable: true,
      value: (query: string) => ({
        matches: query === '(prefers-reduced-motion: reduce)',
        media: query,
        onchange: null,
        addListener: () => undefined,
        removeListener: () => undefined,
        addEventListener: () => undefined,
        removeEventListener: () => undefined,
        dispatchEvent: () => false,
      }),
    });

    render(<RagArchitectureFlow strategyId="lexical_bm25" activeStageId="bm25" runStatus="running" />);

    expect(screen.getByTestId('rag-architecture')).toHaveAttribute('data-motion', 'reduced');
    expect(screen.getByRole('list', { name: 'Etapas de la arquitectura RAG' })).toHaveTextContent('BM25');
    expect(shouldAnimateEdge('bm25', 'bm25', true)).toBe(false);
    expect(shouldAnimateEdge('bm25', 'bm25', false)).toBe(true);
  });
});
