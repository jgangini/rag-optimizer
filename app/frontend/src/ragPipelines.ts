import type { PipelineStage } from './types';

export const STRATEGY_LABELS: Record<string, string> = {
  lexical_bm25: 'Recuperación Léxica — BM25',
  dense_local: 'Recuperación Semántica — Dense',
  dense_openai: 'Recuperación Semántica — Dense',
  hybrid_rrf: 'Recuperación Híbrida por Fusión — RRF',
  hybrid_rrf_openai: 'Fusión de Clasificación Recíproca — RRF',
  hybrid_rrf_bge: 'Recuperación Híbrida con Reranking — BGE',
  hybrid_rrf_cohere: 'Recuperación Híbrida con Reranking — Cohere',
  agentic_search: 'Recuperación Agéntica — Documents (SQLite)',
  agentic_dense: 'Recuperación Agéntica — Documents (Dense)',
};

const STRATEGY_EXPLANATIONS: Record<string, string> = {
  lexical_bm25: 'Consulta el índice SQLite FTS5 con BM25 y ordena por coincidencia de términos. Es rápida y totalmente local; funciona mejor cuando la pregunta comparte vocabulario con los documentos, pero no interpreta sinónimos ni paráfrasis.',
  dense_local: 'Convierte la consulta y el corpus en vectores Nomic locales y recupera por similitud semántica. Encuentra ideas equivalentes aunque cambie el vocabulario; necesita el índice denso y puede perder coincidencias terminológicas muy específicas.',
  dense_openai: 'Consulta el índice denso independiente creado con text-embedding-3-small de OpenAI. Amplía la cobertura semántica con un proveedor remoto; requiere OPENAI_API_KEY, el índice OpenAI listo y procesa el texto de embedding fuera del equipo.',
  hybrid_rrf: 'Ejecuta BM25 y Dense Nomic en paralelo y fusiona sus rangos con RRF, sin mezclar escalas de puntuación. Conserva coincidencias exactas y recupera paráfrasis; todo el recorrido de búsqueda se mantiene local.',
  hybrid_rrf_openai: 'Fusiona BM25 local y Dense OpenAI mediante RRF. Combina términos exactos con cobertura semántica remota; requiere OPENAI_API_KEY y el índice denso OpenAI construido para el corpus seleccionado.',
  hybrid_rrf_bge: 'Genera candidatos con BM25, Dense Nomic y RRF; después BGE los reordena localmente antes de devolver top-k. Suele mejorar la precisión de los primeros resultados a cambio de más cómputo local sobre candidate-k.',
  hybrid_rrf_cohere: 'Genera los mismos candidatos híbridos y los reordena con Cohere Rerank. Puede aportar una segunda evaluación semántica; requiere COHERE_API_KEY y autorización porque la consulta y los candidatos se procesan externamente.',
  agentic_search: 'Un agente de OpenAI decide iterativamente cuándo listar, buscar o leer documentos mediante SQLite FTS5. Revisa la evidencia antes de responder con citas; es útil en preguntas de investigación y requiere OpenAI y procesamiento externo autorizados.',
  agentic_dense: 'Un agente de OpenAI dirige búsquedas iterativas sobre Documents Dense y vuelve a la evidencia cuando necesita resolver ambigüedades. Usa el índice OpenAI del corpus, produce citas trazables y puede aumentar latencia y coste frente a una recuperación directa.',
};

export function strategyLabel(strategyId: string, fallback?: string): string {
  return STRATEGY_LABELS[strategyId] ?? fallback ?? strategyId;
}

export function reportStrategyLabel(id: string): string {
  if (id === 'dense_local') return 'Dense local';
  if (id === 'dense_openai') return 'Dense OpenAI';
  if (id === 'hybrid_rrf') return 'Fusión local — RRF';
  if (id === 'hybrid_rrf_openai') return 'RRF OpenAI';
  return strategyLabel(id);
}

export function strategyExplanation(strategyId: string, fallback: string): string {
  return STRATEGY_EXPLANATIONS[strategyId] ?? fallback;
}

export type PipelineDefinition = {
  strategy_id: string;
  stages: PipelineStage[];
  edges: Array<{ source: string; target: string; feedback?: boolean }>;
};

const local = (id: string, label: string, kind: string, provider?: string): PipelineStage => ({
  id,
  label,
  type: kind,
  location: 'local',
  provider,
});

const external = (id: string, label: string, kind: string, provider: string): PipelineStage => ({
  id,
  label,
  type: kind,
  location: 'external',
  provider,
});

const edge = (source: string, target: string, feedback = false) => ({ source, target, feedback });

export function strategyToPipeline(strategyId: string): PipelineDefinition {
  const question = local('question', 'Question', 'input');
  const topK = local('top-k', 'Top-k', 'output');
  const bm25 = local('bm25', 'BM25', 'retrieval', 'SQLite FTS5');
  const nomic = local('nomic', 'Dense', 'retrieval', 'Nomic AI');
  const rrf = local('rrf', 'RRF', 'fusion');

  if (strategyId === 'lexical_bm25') {
    return { strategy_id: strategyId, stages: [question, bm25, topK], edges: [edge('question', 'bm25'), edge('bm25', 'top-k')] };
  }
  if (strategyId === 'dense_local' || strategyId === 'dense_openai') {
    const dense = strategyId === 'dense_openai'
      ? external('openai_dense', 'Dense', 'retrieval', 'OpenAI · text-embedding-3-small')
      : nomic;
    return { strategy_id: strategyId, stages: [question, dense, topK], edges: [edge('question', dense.id), edge(dense.id, 'top-k')] };
  }
  if (strategyId === 'hybrid_rrf' || strategyId === 'hybrid_rrf_openai') {
    const dense = strategyId === 'hybrid_rrf_openai'
      ? external('openai_dense', 'Dense', 'retrieval', 'OpenAI · text-embedding-3-small')
      : nomic;
    return {
      strategy_id: strategyId,
      stages: [question, bm25, dense, rrf, topK],
      edges: [edge('question', 'bm25'), edge('question', dense.id), edge('bm25', 'rrf'), edge(dense.id, 'rrf'), edge('rrf', 'top-k')],
    };
  }
  if (strategyId === 'hybrid_rrf_bge' || strategyId === 'hybrid_rrf_cohere') {
    const reranker = strategyId === 'hybrid_rrf_cohere'
      ? external('reranker', 'Rerank', 'reranker', 'Cohere')
      : local('reranker', 'Rerank (BGE)', 'reranker', 'BAAI');
    return {
      strategy_id: strategyId,
      stages: [question, bm25, nomic, rrf, reranker, topK],
      edges: [edge('question', 'bm25'), edge('question', 'nomic'), edge('bm25', 'rrf'), edge('nomic', 'rrf'), edge('rrf', 'reranker'), edge('reranker', 'top-k')],
    };
  }
  if (strategyId === 'agentic_search' || strategyId === 'agentic_dense') {
    const dense = strategyId === 'agentic_dense';
    return {
      strategy_id: strategyId,
      stages: [
        question,
        external('agent', 'Agent', 'agent', 'OpenAI'),
        dense
          ? external('documents', 'Documents (Dense)', 'tools', 'OpenAI · text-embedding-3-small')
          : local('documents', 'Documents (SQLite + FTS5)', 'tools', 'SQLite FTS5'),
        local('evidence', 'Evidence', 'evidence'),
        external('answer', 'Answer + citations', 'generation', 'OpenAI'),
      ],
      edges: [edge('question', 'agent'), edge('agent', 'documents'), edge('documents', 'evidence'), edge('evidence', 'agent', true), edge('agent', 'answer')],
    };
  }
  return { strategy_id: strategyId, stages: [question, topK], edges: [edge('question', 'top-k')] };
}
