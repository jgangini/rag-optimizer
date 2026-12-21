import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';

import type {
  ParquetArtifact,
  PipelineSnapshot,
  PipelineStage,
  PipelineStageStatus,
  Project,
  RunStatus,
} from '../types';
import { ragApi } from '../api';
import { strategyToPipeline } from '../ragPipelines';

export { strategyToPipeline } from '../ragPipelines';

function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() =>
    typeof window !== 'undefined' && Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches),
  );

  useEffect(() => {
    const media = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    if (!media) return;
    const update = () => setReduced(media.matches);
    update();
    media.addEventListener?.('change', update);
    return () => media.removeEventListener?.('change', update);
  }, []);

  return reduced;
}

export function shouldAnimateEdge(target: string, activeStageId: string | null | undefined, reducedMotion: boolean): boolean {
  return !reducedMotion && Boolean(activeStageId) && target === activeStageId;
}

type FlowNodeData = Record<string, unknown> & {
  label: string;
  kind: string;
  location: string;
  provider?: string | null;
  modelRevision?: string | null;
  status: PipelineStageStatus;
  detail?: string;
  step: number;
  stageId: string;
  hybrid?: boolean;
  showExecutionBadge?: boolean;
  highlighted?: boolean;
};

type PipelineFlowNode = Node<FlowNodeData, 'pipeline'>;

function PipelineNode({ data }: NodeProps<PipelineFlowNode>) {
  const isQuestion = ['question', 'query'].includes(data.stageId);
  const isAgentic = ['question', 'query', 'agent', 'documents', 'evidence', 'answer'].includes(data.stageId);
  const isTerminal = ['top-k', 'top_k'].includes(data.stageId);
  const isBgeReranker = data.stageId === 'bge';
  const isBranchQuestion = Boolean(data.hybrid && isQuestion);
  const isBm25Branch = Boolean(data.hybrid && data.stageId === 'bm25');
  const isFusion = Boolean(data.hybrid && data.stageId === 'rrf');
  const isLineageEndpoint = data.kind === 'dataset' && data.stageId === 'queries';
  const isLineageTerminal = data.kind === 'dataset' && data.stageId === 'corpus';
  const hideLeft = (isAgentic && (isQuestion || data.stageId === 'evidence')) || isFusion || isLineageEndpoint;
  const hideRight = isTerminal || isBranchQuestion || isBm25Branch || isLineageTerminal || (isAgentic && ['evidence', 'answer'].includes(data.stageId));
  const leftTone = isQuestion ? '!bg-slate-400' : '!bg-emerald-600';
  const stateClasses: Record<PipelineStageStatus, string> = {
    pending: 'border-slate-300 bg-white',
    active: 'flow-node-active border-amber-600 bg-amber-50 ring-4 ring-amber-100',
    completed: 'border-emerald-600 bg-emerald-50',
    failed: 'border-red-600 bg-red-50',
  };
  const isExternal = data.location === 'external' || data.location === 'remote' || data.location === 'mixed';

  return (
    <div className={(isAgentic ? 'min-w-[170px]' : isBgeReranker ? 'w-[220px]' : 'w-[180px]') + ' rounded-xl border-2 px-4 py-3 shadow-sm transition-colors duration-200 ' + (data.highlighted ? 'border-amber-400 bg-amber-50 ring-4 ring-amber-100' : stateClasses[data.status])}>
      {!hideLeft ? <Handle type="target" position={Position.Left} isConnectable={false} className={'!h-2.5 !w-2.5 !border-white ' + leftTone} /> : null}
      <Handle type="target" id="top-target" position={Position.Top} isConnectable={false} className={isFusion ? '!h-2.5 !w-2.5 !border-white !bg-emerald-600' : '!h-2.5 !w-2.5 !opacity-0'} />
      {isFusion ? <Handle type="target" id="hybrid-rrf-bottom" position={Position.Bottom} isConnectable={false} className="!h-2.5 !w-2.5 !border-white !bg-emerald-600" /> : null}
      <Handle type="target" id="feedback-target" position={Position.Bottom} isConnectable={false} className="!h-2.5 !w-2.5 !opacity-0" />
      <div className="flex items-center justify-between gap-2">
        <span className="grid h-7 w-7 shrink-0 place-items-center rounded-lg bg-slate-700 font-mono text-xs font-bold text-white">{data.step}</span>
        <div className="min-w-0">
          <p className={'font-semibold text-ink ' + (isBgeReranker ? 'whitespace-nowrap' : '')}>{data.label}</p>
        </div>
        {data.showExecutionBadge !== false && (isExternal ? (
          <span className="shrink-0 rounded-md border border-emerald-300 bg-emerald-100 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-emerald-800">
            API
          </span>
        ) : <span className="shrink-0 rounded-md border border-blue-300 bg-blue-100 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-blue-800">CPU</span>)}
      </div>
      {!hideRight ? <Handle type="source" position={Position.Right} isConnectable={false} className="!h-2.5 !w-2.5 !border-white !bg-emerald-600" /> : null}
      {isBm25Branch ? <Handle type="source" id="hybrid-bm25-source" position={Position.Right} isConnectable={false} className="!h-2.5 !w-2.5 !border-white !bg-emerald-600" style={{ top: '68%' }} /> : null}
      <Handle type="source" id="top-source" position={Position.Top} isConnectable={false} className={isBranchQuestion ? '!h-2.5 !w-2.5 !border-white !bg-emerald-600' : '!h-2.5 !w-2.5 !opacity-0'} />
      {isBranchQuestion ? <Handle type="source" id="hybrid-bottom-source" position={Position.Bottom} isConnectable={false} className="!h-2.5 !w-2.5 !border-white !bg-emerald-600" /> : null}
      <Handle type="source" id="feedback-source" position={Position.Bottom} isConnectable={false} className={isAgentic && data.stageId === 'evidence' ? '!h-2.5 !w-2.5 !border-white !bg-emerald-600' : '!h-2.5 !w-2.5 !opacity-0'} />
    </div>
  );
}

const nodeTypes = { pipeline: PipelineNode };
const connection = (source: string, target: string) => ({ source, target });
type FlowConnection = { source: string; target: string; feedback?: boolean; label?: string | null };
const isFeedback = (item: FlowConnection) => item.feedback || (item.source === 'evidence' && item.target === 'agent');
const agentToolsEdgeLabel = (
  <>
    <tspan x="0" dy="-1.2em">{'<list_documents>'}</tspan>
    <tspan x="0" dy="1.2em">{'<search_documents>'}</tspan>
    <tspan x="0" dy="1.2em">{'<read_document>'}</tspan>
  </>
);

function layout(stages: PipelineStage[], edges: FlowConnection[], highlightedStageId?: string | null): PipelineFlowNode[] {
  const hasHybridFusion = stages.some((stage) => stage.id === 'rrf');
  const hasReranker = stages.some((stage) => ['bge', 'cohere', 'reranker'].includes(stage.id));
  const agenticPositions = stages.some((stage) => stage.id === 'documents')
    ? {
        question: { x: 0, y: 0 },
        agent: { x: 250, y: 0 },
        answer: { x: 540, y: 0 },
        documents: { x: 520, y: -140 },
        evidence: { x: 880, y: 0 },
      }
    : null;
  const hybridPositions = hasHybridFusion
    ? {
        question: { x: 0, y: 0 },
        query: { x: 0, y: 0 },
        bm25: { x: 280, y: -130 },
        nomic: { x: 280, y: 130 },
        openai_dense: { x: 280, y: 130 },
        rrf: { x: 560, y: 0 },
        bge: { x: 840, y: 0 },
        cohere: { x: 840, y: 0 },
        reranker: { x: 840, y: 0 },
        'top-k': { x: hasReranker ? 1120 : 840, y: 0 },
        top_k: { x: hasReranker ? 1120 : 840, y: 0 },
      }
    : null;
  const depth = new Map(stages.map((stage) => [stage.id, 0]));
  for (let pass = 0; pass < stages.length; pass += 1) {
    let changed = false;
    for (const connection of edges.filter((item) => !isFeedback(item))) {
      const next = Math.min(stages.length - 1, (depth.get(connection.source) ?? 0) + 1);
      if (next > (depth.get(connection.target) ?? 0)) {
        depth.set(connection.target, next);
        changed = true;
      }
    }
    if (!changed) break;
  }
  const groups = new Map<number, PipelineStage[]>();
  for (const stage of stages) {
    const level = depth.get(stage.id) ?? 0;
    groups.set(level, [...(groups.get(level) ?? []), stage]);
  }

  return stages.map((stage) => {
    const level = depth.get(stage.id) ?? 0;
    const siblings = groups.get(level) ?? [stage];
    const row = siblings.findIndex((item) => item.id === stage.id);
    return {
      id: stage.id,
      type: 'pipeline',
      position: agenticPositions?.[stage.id as keyof typeof agenticPositions] ?? hybridPositions?.[stage.id as keyof typeof hybridPositions] ?? { x: level * 250, y: (row - (siblings.length - 1) / 2) * 145 },
      data: {
        label: stage.id === 'reranker' && stage.provider === 'BAAI' ? 'Rerank' : stage.label,
        kind: stage.type ?? stage.kind ?? 'stage',
        location: stage.location,
        provider: stage.provider,
        modelRevision: stage.model_revision,
        status: stage.status ?? 'pending',
        step: stages.findIndex((item) => item.id === stage.id) + 1,
        stageId: stage.id,
        hybrid: hasHybridFusion,
        highlighted: stage.id === highlightedStageId,
      },
      draggable: false,
      selectable: false,
      focusable: false,
    };
  });
}

export function pipelineStageStatuses(
  stages: PipelineStage[],
  edges: FlowConnection[],
  activeStageId: string | null | undefined,
  runStatus?: RunStatus,
): Map<string, PipelineStageStatus> {
  if (runStatus === 'completed') return new Map(stages.map((stage) => [stage.id, 'completed']));

  const completed = new Set<string>();
  if (activeStageId) {
    const forwardEdges = edges.filter((item) => !isFeedback(item));
    const stack = forwardEdges.filter((item) => item.target === activeStageId).map((item) => item.source);
    while (stack.length) {
      const id = stack.pop()!;
      if (completed.has(id)) continue;
      completed.add(id);
      stack.push(...forwardEdges.filter((item) => item.target === id).map((item) => item.source));
    }
  }

  return new Map(stages.map((stage) => {
    if (stage.status) return [stage.id, stage.status];
    if (stage.id === activeStageId) return [stage.id, runStatus === 'failed' ? 'failed' : 'active'];
    return [stage.id, completed.has(stage.id) ? 'completed' : 'pending'];
  }));
}

export function flowEdges(
  edges: FlowConnection[],
  activeStageId: string | null | undefined,
  reducedMotion: boolean,
): Edge[] {
  const isHybrid = edges.some((connection) => connection.target === 'rrf');
  const isQuestion = (stageId: string) => ['question', 'query'].includes(stageId);
  return edges.map((connection, index) => {
    const feedback = isFeedback(connection);
    const agentTools = connection.source === 'agent' && connection.target === 'documents';
    const questionToBm25 = isHybrid && isQuestion(connection.source) && connection.target === 'bm25';
    const questionToDense = isHybrid && isQuestion(connection.source) && ['nomic', 'openai_dense'].includes(connection.target);
    const bm25ToRrf = isHybrid && connection.source === 'bm25' && connection.target === 'rrf';
    const denseToRrf = isHybrid && ['nomic', 'openai_dense'].includes(connection.source) && connection.target === 'rrf';
    return {
      id: connection.source + '-' + connection.target + '-' + index,
      source: connection.source,
      target: connection.target,
      sourceHandle: feedback ? 'feedback-source' : questionToBm25 ? 'top-source' : questionToDense ? 'hybrid-bottom-source' : bm25ToRrf ? 'hybrid-bm25-source' : agentTools ? 'top-source' : undefined,
      targetHandle: feedback ? 'feedback-target' : bm25ToRrf ? 'top-target' : denseToRrf ? 'hybrid-rrf-bottom' : connection.source === 'documents' && connection.target === 'evidence' ? 'top-target' : undefined,
      animated: !feedback && shouldAnimateEdge(connection.target, activeStageId, reducedMotion),
      type: feedback ? 'smoothstep' : isHybrid ? 'step' : connection.source === 'documents' && connection.target === 'evidence' || connection.source === 'agent' && connection.target === 'documents' ? 'smoothstep' : 'straight',
      label: feedback ? 'iteration' : agentTools ? agentToolsEdgeLabel : connection.label,
      labelBgPadding: feedback || agentTools || connection.label ? [5, 3] : undefined,
      labelBgBorderRadius: feedback || agentTools || connection.label ? 4 : undefined,
      labelBgStyle: feedback || agentTools || connection.label ? { fill: '#f8fafc', color: '#334155' } : undefined,
      markerEnd: { type: MarkerType.ArrowClosed, color: '#15803d' },
      style: {
        stroke: connection.target === activeStageId && !feedback ? '#c74634' : '#15803d',
        strokeWidth: connection.target === activeStageId && !feedback ? 2.5 : 1.6,
        strokeDasharray: feedback ? '6 4' : undefined,
      },
    };
  });
}

function stageDescription(stage: PipelineStage, index: number, strategyId: string): string {
  const label = stage.label.toLocaleLowerCase();
  const agentic = strategyId === 'agentic_search' || strategyId === 'agentic_dense';
  const hybrid = strategyId.includes('hybrid') || strategyId === 'hybrid_rrf';
  if (index === 0 || label.includes('pregunta')) {
    if (agentic) return 'Formula el objetivo de investigación. El Agent la usa para decidir qué evidencia falta y qué herramienta del corpus debe consultar; no genera una respuesta todavía.';
    if (strategyId === 'lexical_bm25') return 'Entrega la consulta sin transformarla al recuperador léxico BM25. No hay agente: el resultado depende de los términos y expresiones exactas escritos por la persona usuaria.';
    if (strategyId === 'dense_local') return 'Entrega la consulta al recuperador semántico Nomic. No hay agente: el siguiente nodo la convertirá en una representación numérica para buscar significado relacionado.';
    if (strategyId === 'dense_openai') return 'Entrega la consulta al recuperador semántico de OpenAI. No hay agente: el siguiente nodo la convertirá en una representación numérica para buscar significado relacionado.';
    if (strategyId === 'hybrid_rrf_openai') return 'Envía la misma consulta, sin elegir herramientas ni razonar sobre ella, a BM25 y Dense API de OpenAI en paralelo. Así conserva coincidencias exactas y también cubre paráfrasis.';
    if (hybrid) return 'Envía la misma consulta, sin elegir herramientas ni razonar sobre ella, a BM25 y Nomic en paralelo. Así la estrategia conserva coincidencias exactas y también cubre paráfrasis.';
  }
  if (stage.id === 'agent' || label.includes('agent')) return 'Orquesta la búsqueda de forma iterativa. Decide si debe listar documentos, buscar texto o leer un fragmento, y usa resultados vacíos o errores para elegir el siguiente paso.';
  if (stage.id === 'documents') return strategyId === 'agentic_dense'
    ? 'Documents conserva la misma revisión documental y usa Dense API de OpenAI con text-embedding-3-small para que search_documents encuentre significado relacionado. list_documents y read_document mantienen el control explícito de qué documento se consulta.'
    : 'Documents conserva la misma revisión documental y usa SQLite FTS5 para que search_documents encuentre términos y frases exactas. list_documents y read_document mantienen el control explícito de qué documento se consulta.';
  if (stage.id === 'evidence' || label.includes('evidence')) return 'Agrupa los fragmentos seleccionados con su procedencia para formar evidencia trazable. La devuelve al Agent, que puede continuar investigando si todavía no hay información suficiente.';
  if (stage.id === 'answer' || label.includes('answer')) return 'Redacta únicamente cuando existe evidencia suficiente; sintetiza los hallazgos y adjunta citas estructuradas para que cada afirmación pueda revisarse.';
  if (stage.id === 'bm25' || label.includes('bm25')) return 'BM25 (Best Matching 25) realiza recuperación dispersa: puntúa el solapamiento de términos y prioriza nombres, códigos e identificadores poco frecuentes que deben coincidir exactamente.';
  if (stage.id === 'nomic' || label.includes('nomic')) return 'Nomic codifica consulta y documentos en vectores comparables. La similitud entre vectores permite recuperar paráfrasis y conceptos relacionados aunque no compartan las mismas palabras.';
  if (stage.id === 'openai_dense') return 'OpenAI convierte consulta y documentos en vectores con text-embedding-3-small. La similitud entre vectores permite recuperar paráfrasis y conceptos relacionados aunque no compartan las mismas palabras.';
  if (stage.id === 'rrf' || label.includes('rrf') || label.includes('fusión')) return `RRF (Reciprocal Rank Fusion) combina las posiciones de las listas de BM25 y ${strategyId === 'hybrid_rrf_openai' ? 'Dense API de OpenAI' : 'Nomic'}, no sus puntuaciones incompatibles. El resultado equilibra precisión léxica y cobertura semántica.`;
  if (['bge', 'cohere', 'reranker'].includes(stage.id) || label.includes('rerank')) return strategyId.includes('cohere')
    ? 'Cohere Rerank, ejecutado mediante una API, vuelve a leer la pregunta junto con cada candidato híbrido. Reordena solo los mejores candidatos para aumentar relevancia sin rerankear todo el corpus.'
    : 'BGE Reranker (BAAI General Embedding) vuelve a leer la pregunta junto con cada candidato híbrido. Reordena solo los mejores candidatos para aumentar relevancia sin procesar todo el corpus.';
  if (['top-k', 'top_k'].includes(stage.id) || label.includes('top')) return 'Top-k conserva los k documentos mejor ordenados como evidencia verificable. Limita el contexto que recibirá la respuesta o la siguiente etapa para mantener precisión y latencia controlada.';
  return 'Transforma la evidencia recibida y la entrega ordenada al siguiente nodo de la arquitectura.';
}

export function RagArchitectureFlow({
  strategyId,
  snapshot,
  activeStageId,
  runStatus,
}: {
  strategyId: string;
  snapshot?: PipelineSnapshot | null;
  activeStageId?: string | null;
  runStatus?: RunStatus;
}) {
  const reducedMotion = useReducedMotion();
  const [instance, setInstance] = useState<ReactFlowInstance<PipelineFlowNode, Edge> | null>(null);
  const [highlightedStageId, setHighlightedStageId] = useState<string | null>(null);
  const definition = snapshot?.strategy_id === strategyId ? snapshot : strategyToPipeline(strategyId);
  const statuses = useMemo(
    () => pipelineStageStatuses(definition.stages, definition.edges, activeStageId, runStatus),
    [activeStageId, definition.edges, definition.stages, runStatus],
  );
  const stages = useMemo(
    () => definition.stages.map((stage) => ({ ...stage, status: statuses.get(stage.id) ?? 'pending' })),
    [definition.stages, statuses],
  );
  const nodes = useMemo(() => layout(stages, definition.edges, highlightedStageId), [definition.edges, highlightedStageId, stages]);
  const edges = useMemo(
    () => flowEdges(definition.edges, activeStageId, reducedMotion),
    [activeStageId, definition.edges, reducedMotion],
  );

  useEffect(() => {
    if (!instance || !nodes.length) return;
    const active = nodes.filter((node) => node.id === activeStageId);
    void instance.fitView({
      nodes: active.length ? active : nodes,
      padding: active.length ? 1.5 : 0.25,
      minZoom: 0.35,
      maxZoom: 1.1,
      duration: reducedMotion ? 0 : 250,
    });
  }, [activeStageId, instance, nodes, reducedMotion]);

  return (
    <div data-testid="rag-architecture" data-motion={reducedMotion ? 'reduced' : 'standard'}>
      <div className="h-[22rem] overflow-hidden rounded-xl border border-line bg-slate-100" aria-hidden="true">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          onInit={setInstance}
          fitView
          fitViewOptions={{ padding: 0.25, minZoom: 0.35, maxZoom: 1.1 }}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={false}
          edgesFocusable={false}
          nodesFocusable={false}
          panOnDrag
          zoomOnScroll
          zoomOnPinch
          zoomOnDoubleClick={false}
          minZoom={0.25}
          maxZoom={1.5}
        >
          <Background color="#d6d3d1" gap={20} size={1} />
          <Controls showInteractive={false} position="bottom-right" />
        </ReactFlow>
      </div>
      <ol className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-3" aria-label="Etapas de la arquitectura RAG">
        {stages.map((stage, index) => (
          <li key={stage.id} onMouseEnter={() => setHighlightedStageId(stage.id)} onMouseLeave={() => setHighlightedStageId(null)} className="flex items-start gap-2 rounded-lg border border-line bg-slate-50 px-3 py-2 text-sm transition-colors hover:border-amber-400 hover:bg-amber-50">
            <span className="grid h-7 w-7 shrink-0 place-items-center rounded-lg bg-slate-700 font-mono text-xs font-bold text-white">{index + 1}</span>
            <span className="min-w-0">
              <span className="block truncate font-semibold text-ink">{stage.label}</span>
              <span className="block text-xs text-slate-600">{stageDescription(stage, index, strategyId)}</span>
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

function count(project: Project, name: string): number | undefined {
  const aliases: Record<string, string[]> = {
    queries: ['queries', 'query_count'],
    qrels: ['qrels', 'qrel_count'],
    corpus: ['corpus', 'documents', 'document_count'],
  };
  for (const key of aliases[name] ?? [name]) {
    const value = project.manifest_counts?.[key];
    if (typeof value === 'number') return value;
  }
  return undefined;
}

function abbreviatedHash(project: Project, file: string): string {
  const value = project.manifest_hashes?.[file]
    ?? project.manifest_hashes?.[file.replace('.parquet', '')];
  return value ? value.slice(0, 12) : '—';
}

function previewValue(value: unknown): string {
  if (value === null || value === undefined) return '—';
  return Array.isArray(value) ? value.join(', ') : String(value);
}

function highlightedPreviewValue(value: unknown, search: string) {
  const text = previewValue(value);
  const matchStart = search ? text.toLocaleLowerCase().indexOf(search.toLocaleLowerCase()) : -1;
  if (matchStart < 0) return text;
  const matchEnd = matchStart + search.length;
  return <>{text.slice(0, matchStart)}<mark className="rounded bg-amber-200 px-0.5 text-inherit">{text.slice(matchStart, matchEnd)}</mark>{text.slice(matchEnd)}</>;
}

const PREVIEW_PAGE_SIZE = 10;

export function ParquetLineageFlow({ project }: { project: Project }) {
  const [selectedArtifact, setSelectedArtifact] = useState<ParquetArtifact | null>(null);
  const [queryIdDraft, setQueryIdDraft] = useState('');
  const [selectedQueryId, setSelectedQueryId] = useState<string | null>(null);
  const [searchDraft, setSearchDraft] = useState('');
  const [selectedSearch, setSelectedSearch] = useState('');
  const [previewPage, setPreviewPage] = useState(1);
  const preview = useQuery({
    queryKey: ['project-artifact-preview', project.id, selectedArtifact, selectedQueryId, selectedSearch, previewPage],
    queryFn: () => ragApi.previewArtifact(
      project.id,
      selectedArtifact!,
      PREVIEW_PAGE_SIZE,
      selectedQueryId ?? undefined,
      (previewPage - 1) * PREVIEW_PAGE_SIZE,
      selectedSearch,
    ),
    enabled: selectedArtifact !== null,
  });
  useEffect(() => {
    setSelectedArtifact(null);
    setQueryIdDraft('');
    setSelectedQueryId(null);
    setSearchDraft('');
    setSelectedSearch('');
    setPreviewPage(1);
  }, [project.id]);
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setSelectedQueryId(queryIdDraft.trim() || null);
      setSelectedSearch(searchDraft.trim());
      setPreviewPage(1);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [queryIdDraft, searchDraft]);
  const stages: PipelineStage[] = [
    { id: 'queries', label: 'queries.parquet', type: 'dataset', location: 'local' },
    { id: 'qrels', label: 'qrels.parquet', type: 'dataset', location: 'local' },
    { id: 'corpus', label: 'corpus.parquet', type: 'dataset', location: 'local' },
  ];
  const details: Record<string, string> = Object.fromEntries(stages.map((stage) => [
    stage.id,
    (count(project, stage.id)?.toLocaleString('es-ES') ?? '—') + ' filas · ' + abbreviatedHash(project, stage.label),
  ]));
  const lineage: FlowConnection[] = [connection('queries', 'qrels'), connection('qrels', 'corpus')];
  const nodes = layout(stages, lineage).map((node) => ({
    ...node,
    data: {
      ...node.data,
      detail: details[node.id],
      status: project.manifest_valid === true ? 'completed' as const : project.manifest_valid === false ? 'failed' as const : 'pending' as const,
      showExecutionBadge: false,
      highlighted: node.id === selectedArtifact || (selectedQueryId !== null && node.id !== 'queries'),
    },
  }));
  const edges = flowEdges(lineage, undefined, false);
  const applyQueryId = () => {
    setSelectedQueryId(queryIdDraft.trim() || null);
    setSelectedSearch(searchDraft.trim());
    setPreviewPage(1);
  };
  const selectQueryId = (queryId: string) => {
    setQueryIdDraft(queryId);
    setSelectedQueryId(queryId);
    setSelectedSearch(searchDraft.trim());
    setPreviewPage(1);
  };
  const previewTotal = preview.data?.total_rows ?? 0;
  const previewPageCount = Math.max(1, Math.ceil(previewTotal / PREVIEW_PAGE_SIZE));
  const previewStart = previewTotal === 0 ? 0 : (previewPage - 1) * PREVIEW_PAGE_SIZE + 1;
  const previewEnd = Math.min((previewPage - 1) * PREVIEW_PAGE_SIZE + (preview.data?.rows.length ?? 0), previewTotal);
  return (
    <div>
      <div className="h-64 overflow-hidden rounded-xl border border-line bg-slate-50" aria-label="Linaje del bundle Parquet">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          fitView
          fitViewOptions={{ padding: 0.35, minZoom: 0.45, maxZoom: 1 }}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={false}
          edgesFocusable={false}
          nodesFocusable={false}
          panOnDrag
          onNodeClick={(_, node) => {
            if (node.id === 'queries' || node.id === 'qrels' || node.id === 'corpus') {
              setSelectedArtifact(node.id);
              setPreviewPage(1);
            }
          }}
          zoomOnScroll
          zoomOnPinch
          zoomOnDoubleClick={false}
        >
          <Background color="#d6d3d1" gap={20} size={1} />
          <Controls showInteractive={false} position="bottom-right" />
        </ReactFlow>
      </div>
      {!selectedArtifact ? <p className="mt-3 text-sm text-slate-600">Seleccione <span className="font-mono">queries.parquet</span>, <span className="font-mono">qrels.parquet</span> o <span className="font-mono">corpus.parquet</span> para inspeccionar el recorrido de los datos.</p> : (
        <section className="mt-4 overflow-hidden rounded-xl border border-line bg-white" aria-live="polite">
          <header className="flex flex-col gap-3 border-b border-line p-5 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <h3 className="font-semibold text-ink">Muestra de <span className="font-mono">{selectedArtifact}.parquet</span></h3>
              <p className="mt-1 text-sm text-slate-600">{preview.data ? <>{selectedQueryId ? <>Resultados vinculados a <span className="font-mono">{selectedQueryId}</span>. </> : null}{selectedSearch ? <>Coincidencias con <mark className="rounded bg-amber-200 px-0.5 text-inherit">{selectedSearch}</mark>. </> : null}Filas {previewStart.toLocaleString('es-ES')}–{previewEnd.toLocaleString('es-ES')} de {previewTotal.toLocaleString('es-ES')} registros.</> : 'Cargando resultados…'}</p>
            </div>
            <form className="flex flex-col gap-2 sm:flex-row sm:items-end" onSubmit={(event) => { event.preventDefault(); applyQueryId(); }}>
              <label className="min-w-56 sm:order-2">
                <span className="sr-only">query_id</span>
                <input aria-label="Filtrar por query_id" className="field" value={queryIdDraft} onChange={(event) => setQueryIdDraft(event.target.value)} placeholder="Escriba un query_id" />
              </label>
              <label className="min-w-56 sm:order-1">
                <span className="sr-only">Buscar en el contenido</span>
                <input aria-label="Buscar en el contenido" className="field" value={searchDraft} onChange={(event) => setSearchDraft(event.target.value)} placeholder="Buscar contenido" />
              </label>
              <button type="submit" className="inline-flex h-11 w-11 shrink-0 sm:order-3 items-center justify-center rounded-lg border border-[#c74634] bg-white text-[#c74634] transition-colors hover:bg-red-50" aria-label="Aplicar filtro por query_id" title="Aplicar filtro">
                <svg aria-hidden="true" viewBox="0 0 210.68 210.68" className="h-4 w-4 fill-current"><path d="M205.613 30.693c0-10.405-10.746-18.149-32.854-23.676C154.659 2.492 130.716 0 105.34 0S56.021 2.492 37.921 7.017C15.813 12.544 5.066 20.288 5.066 30.693c0 3.85 1.476 7.335 4.45 10.479l68.245 82.777v79.23c0 2.595 1.341 5.005 3.546 6.373a7.505 7.505 0 0 0 7.285.347l40.075-19.863a7.516 7.516 0 0 0 4.169-6.71l.077-59.372 68.254-82.787c2.927-3.142 4.401-6.624 4.401-10.473ZM44.94 20.767C61.467 17.048 82.917 15 105.34 15s43.874 2.048 60.399 5.767c18.25 4.107 23.38 8.521 24.607 9.926-1.228 1.405-6.357 5.819-24.607 9.926-16.525 3.719-37.977 5.767-60.399 5.767S61.467 44.338 44.94 40.62c-18.249-4.107-23.38-8.521-24.607-9.926 1.227-1.406 6.358-5.82 24.607-9.927Zm74.691 95.719a7.512 7.512 0 0 0-1.713 4.761l-.075 57.413-25.081 12.432v-69.835a7.52 7.52 0 0 0-1.713-4.771L40.306 54.938c17.794 4.162 40.752 6.449 65.034 6.449 24.283 0 47.24-2.287 65.034-6.449l-50.743 61.548Z" /></svg>
              </button>
            </form>
          </header>
          {preview.isLoading ? <p className="p-4 text-sm text-slate-600">Cargando muestra…</p> : null}
          {preview.isError ? <p role="alert" className="p-4 text-sm text-red-700">{preview.error instanceof Error ? preview.error.message : 'No se pudo cargar la muestra.'}</p> : null}
          {preview.data ? <>
            <div className="overflow-x-auto"><table className="w-full min-w-[980px] border-collapse text-left text-sm"><thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-600"><tr>{preview.data.columns.map((column) => <th key={column.name} scope="col" className="px-5 py-3 font-semibold"><span className="block text-ink">{column.name}</span><span className="font-mono normal-case text-slate-500">{column.type}</span></th>)}</tr></thead><tbody className="divide-y divide-line bg-white">{preview.data.rows.map((row, index) => <tr key={selectedArtifact + '-' + ((previewPage - 1) * PREVIEW_PAGE_SIZE + index)} className="hover:bg-amber-50">{preview.data.columns.map((column) => <td key={column.name} className="max-w-xs truncate px-5 py-4 text-slate-700" title={previewValue(row[column.name])}>{column.name === 'query_id' ? <button type="button" className="font-mono text-left text-primary underline decoration-primary/30 underline-offset-2 hover:text-[#c74634]" onClick={() => selectQueryId(String(row[column.name]))}>{highlightedPreviewValue(row[column.name], selectedSearch)}</button> : highlightedPreviewValue(row[column.name], selectedSearch)}</td>)}</tr>)}</tbody></table></div>
            <nav className="flex items-center justify-between gap-3 border-t border-line px-5 py-3" aria-label="Pagination">
              <p className="text-sm text-slate-600">Rows {previewStart}–{previewEnd} Of {previewTotal} Records · Page {previewPage} Of {previewPageCount}</p>
              <div className="flex gap-2"><button type="button" className="btn-quiet min-h-9 px-3 py-1" disabled={previewPage === 1} onClick={() => setPreviewPage((current) => current - 1)}>Previous</button><button type="button" className="btn-quiet min-h-9 px-3 py-1" disabled={previewPage === previewPageCount} onClick={() => setPreviewPage((current) => current + 1)}>Next</button></div>
            </nav>
          </> : null}
        </section>
      )}
      <p className="sr-only">Linaje: queries.parquet se relaciona con qrels.parquet mediante query_id; qrels.parquet se relaciona con corpus.parquet mediante doc_id.</p>
    </div>
  );
}
