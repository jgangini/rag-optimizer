import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link, Navigate } from 'react-router-dom';

import { ragApi } from '../api';
import { WEIGHT_KEYS, WEIGHT_LABELS } from '../calibrationWeights';
import { Modal } from '../components/Modal';
import { Toast, useToast } from '../components/Toast';
import { strategyExplanation, strategyLabel } from '../ragPipelines';
import type {
  CalibrationRequest,
  CalibrationExperiment,
  CalibrationResult,
  CalibrationWeights,
  JobRun,
  Project,
  StrategyProfile,
  StrategyRunConfig,
  UseCaseAnalysis,
  UseCaseContext,
  UseCaseSuggestion,
} from '../types';

const WEIGHT_DESCRIPTIONS: Record<keyof CalibrationWeights, string> = {
  quality: 'No es un porcentaje de calidad: es su prioridad relativa de 0 a 100. A mayor valor, más favorece respuestas correctas, completas y respaldadas por evidencia.',
  latency: 'No son milisegundos: es su prioridad relativa de 0 a 100. A mayor valor, más favorece estrategias con menor latencia p95.',
  cost: 'No son dólares: es su prioridad relativa de 0 a 100. A mayor valor, más favorece estrategias con menor consumo de cómputo y servicios.',
  privacy: 'No es una puntuación de privacidad: es su prioridad relativa de 0 a 100. A mayor valor, más favorece recorridos que exponen menos texto a proveedores externos.',
  stability: 'Es la prioridad relativa de la fiabilidad operativa: favorece estrategias que completan más preguntas sin error. La métrica medida es 1 menos la tasa de fallos.',
};

const OPENAI_DENSE_STRATEGY_IDS = new Set(['dense_openai', 'hybrid_rrf_openai', 'agentic_dense']);
type PostIndexAction = 'approve-experiment';

function ParameterHelp({ label, description, id, align = 'start' }: { label: string; description: string; id: string; align?: 'start' | 'end' }) {
  return (
    <span className="group relative inline-flex shrink-0 items-center self-center leading-none">
      <button type="button" aria-label={`Ayuda sobre ${label}`} aria-describedby={id} className="inline-flex h-5 w-5 items-center justify-center rounded-full border border-slate-300 text-[11px] font-bold text-slate-500 transition-colors hover:border-primary hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40">
        <span aria-hidden="true">?</span>
      </button>
      <span id={id} className="sr-only">{description}</span>
      <span aria-hidden="true" className={'pointer-events-none absolute top-full z-30 mt-2 w-72 rounded-lg bg-slate-900 px-3 py-2 text-xs font-normal leading-5 text-white opacity-0 shadow-lg transition-opacity group-hover:opacity-100 group-focus-within:opacity-100 ' + (align === 'end' ? 'right-0' : 'left-0')}>{description}</span>
    </span>
  );
}

function suggestionValue(field: UseCaseSuggestion['field'], value: number | null): string {
  if (value === null) return 'Sin límite';
  if (field === 'max_p95_ms') return `${value.toLocaleString('es-ES')} ms`;
  return `${(value * 100).toLocaleString('es-ES', { maximumFractionDigits: 2 })} %`;
}

function weightPoints(value: number): number {
  return Math.round(value * 100);
}

function totalWeightPoints(weights: CalibrationWeights): number {
  return WEIGHT_KEYS.reduce((total, key) => total + weightPoints(weights[key]), 0);
}

function availableWeightPoints(weights: CalibrationWeights, key: keyof CalibrationWeights): number {
  return Math.max(0, 100 - WEIGHT_KEYS.reduce(
    (total, candidate) => total + (candidate === key ? 0 : weightPoints(weights[candidate])),
    0,
  ));
}

function withWeightPoints(
  weights: CalibrationWeights,
  key: keyof CalibrationWeights,
  requested: number,
): CalibrationWeights {
  const points = Math.min(
    availableWeightPoints(weights, key),
    Math.max(0, Math.round(Number.isFinite(requested) ? requested : 0)),
  );
  return { ...weights, [key]: points / 100 };
}

function usesOpenAiDenseIndex(strategyId: string): boolean {
  return OPENAI_DENSE_STRATEGY_IDS.has(strategyId);
}

function errorMessage(error: unknown): string {
  return typeof error === 'string' && error.trim() ? error : error instanceof Error ? error.message : 'No se pudo completar la calibración.';
}

function strategyUnavailableReason(
  project: Project | undefined,
  strategy: StrategyProfile,
  allowIndexBuild = false,
): string | null {
  if (strategy.available === false) return strategy.unavailable_reason || 'La estrategia no está disponible en este entorno.';
  if (strategy.agentic && strategy.available !== true) return strategy.unavailable_reason || 'Requiere un proveedor OpenAI disponible.';
  if (!project?.lexical_ready && !allowIndexBuild) return 'Requiere un índice léxico.';
  const usesOpenAiDense = usesOpenAiDenseIndex(strategy.id);
  if (usesOpenAiDense && !project?.openai_dense_ready && !allowIndexBuild) return 'Requiere el índice Dense de OpenAI.';
  if (strategy.requires_dense && !usesOpenAiDense && !project?.dense_ready && !allowIndexBuild) return 'Requiere un índice denso.';
  return null;
}

function strategyDescription(strategy: StrategyProfile, reason: string | null): string {
  return (reason ?? strategy.description)
    .replace(/\blocal\b/gi, '')
    .replace(/\bexterno\b/gi, '')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function runStatusLabel(status: JobRun['status'] | undefined): string {
  if (!status) return 'Consultando';
  return {
    pending: 'En cola',
    running: 'En ejecución',
    cancel_requested: 'Cancelación solicitada',
    cancelled: 'Cancelada',
    incomplete: 'Incompleta',
    completed: 'Completada',
    failed: 'Falló',
  }[status];
}

function indexStageLabel(stageId: string | null | undefined): string {
  return {
    lexical: 'Índice léxico',
    dense: 'Índice Dense local',
    dense_openai: 'Índice Dense de OpenAI',
  }[stageId ?? ''] ?? 'Preparando índices';
}

function ResultPanel({ result, strategies }: { result: CalibrationResult; strategies: Map<string, StrategyProfile> }) {
  const recommendation = result.recommendation;

  return (
    <div className="space-y-5">
      {result.cancelled ? (
        <section role="status" className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-amber-950">
          <h2 className="font-bold">Calibración cancelada: resultados parciales</h2>
          <p className="mt-1 text-sm leading-6">Solo se muestran las {result.metrics.length} estrategias medidas antes de la cancelación; no interprete este ranking como una comparación completa.</p>
        </section>
      ) : null}
      {recommendation ? (
        <section className="grid gap-4 lg:grid-cols-[1.2fr_0.8fr]">
          <div className="rounded-xl border border-amber-200 bg-amber-50 p-5">
            <p className="eyebrow text-amber-800">Recomendación del proyecto</p>
            <h2 className="mt-2 text-2xl font-bold text-amber-950">{recommendation.recommended_strategy ? strategyLabel(recommendation.recommended_strategy, strategies.get(recommendation.recommended_strategy)?.label) : 'Sin estrategia factible'}</h2>
            <p className="mt-2 text-sm leading-6 text-amber-900">{recommendation.rationale}</p>
          </div>
          <div className="metric-card"><p className="text-sm text-slate-600">Muestra evaluada</p><p className="mt-2 font-mono text-3xl font-bold text-primary">{result.sample_size}</p><p className="mt-2 text-sm text-slate-600">Alternativa: {recommendation.alternative_strategy ? strategyLabel(recommendation.alternative_strategy, strategies.get(recommendation.alternative_strategy)?.label) : '—'}</p></div>
        </section>
      ) : null}

      {recommendation && Object.keys(recommendation.excluded).length ? <section className="rounded-xl border border-red-200 bg-red-50 p-4"><h3 className="font-bold text-red-900">Estrategias excluidas</h3><ul className="mt-2 space-y-1 text-sm text-red-800">{Object.entries(recommendation.excluded).map(([id, reasons]) => <li key={id}><strong>{strategyLabel(id, strategies.get(id)?.label)}:</strong> {reasons.join('; ')}</li>)}</ul></section> : null}
    </div>
  );
}

function LegacyCalibrationWorkbench({
  embedded = false,
  corpusId,
}: {
  embedded?: boolean;
  corpusId?: string;
}) {
  const projectsQuery = useQuery({ queryKey: ['projects'], queryFn: ragApi.listProjects });
  const strategiesQuery = useQuery({ queryKey: ['strategies'], queryFn: ragApi.listStrategies });
  const [modalOpen, setModalOpen] = useState(false);
  const [projectId, setProjectId] = useState('');
  const [selected, setSelected] = useState<string[]>([]);
  const [sampleSize, setSampleSize] = useState(500);
  const [evaluationFile, setEvaluationFile] = useState('');
  const [maxP95, setMaxP95] = useState('');
  const [weights, setWeights] = useState<CalibrationWeights>({ quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 });
  const [strategyConfigs, setStrategyConfigs] = useState<Record<string, StrategyRunConfig>>({});
  const [activeRun, setActiveRun] = useState<{ projectId: string; runId: string } | null>(null);
  const loadedProject = useRef<string | null>(null);

  const projects = projectsQuery.data ?? [];
  const strategies = strategiesQuery.data ?? [];
  const strategyMap = useMemo(() => new Map(strategies.map((strategy) => [strategy.id, strategy])), [strategies]);
  const project = projects.find((item) => item.id === projectId);
  const availableQueries = Number(project?.manifest_counts?.queries ?? 0);
  const assignedWeightPoints = totalWeightPoints(weights);
  const weightsComplete = assignedWeightPoints === 100;

  useEffect(() => {
    if (!projects.length) return;
    const preferred = [...projects]
      .filter((item) => item.lexical_ready && item.benchmark_status !== 'exploratory')
      .sort((left, right) => Number(right.manifest_counts?.queries ?? 0) - Number(left.manifest_counts?.queries ?? 0))[0];
    const nextProjectId = corpusId && projects.some((item) => item.id === corpusId)
      ? corpusId
      : projectId || (preferred ?? projects[0]).id;
    if (nextProjectId !== projectId) {
      loadedProject.current = null;
      setProjectId(nextProjectId);
      setActiveRun(null);
    }
  }, [corpusId, projectId, projects]);

  const configQuery = useQuery({
    queryKey: ['calibration-config', projectId],
    queryFn: () => ragApi.getCalibrationConfig(projectId),
    enabled: Boolean(projectId),
  });

  useEffect(() => {
    if (!projectId || !strategies.length || loadedProject.current === projectId) return;
    const saved = configQuery.data;
    if (!saved && configQuery.isPending) return;
    loadedProject.current = projectId;
    const defaults = Object.fromEntries(strategies.map((strategy) => [
      strategy.id,
      {
        top_k: 10,
        candidate_k: strategy.id.includes('hybrid') ? 50 : 10,
        ...(strategy.agentic ? {
          agentic_max_tool_calls: 20,
          agentic_timeout_seconds: 60,
          agentic_token_budget: 32_000,
        } : {}),
      },
    ]));
    setStrategyConfigs({ ...defaults, ...(saved?.strategy_configs ?? {}) });
    setSelected(saved?.strategies?.length
      ? saved.strategies
      : strategies.filter((strategy) => strategy.available !== false).map((strategy) => strategy.id));
    setSampleSize(saved?.sample_size ?? 500);
    setEvaluationFile(saved?.evaluation_file ?? '');
    setMaxP95(saved?.max_p95_ms ? String(saved.max_p95_ms) : '');
    setWeights(saved?.weights ?? { quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 });
  }, [configQuery.data, configQuery.isPending, projectId, strategies]);

  const resolvedConfig = (strategy: StrategyProfile): StrategyRunConfig => strategyConfigs[strategy.id] ?? {
    top_k: 10,
    candidate_k: strategy.id.includes('hybrid') ? 50 : 10,
    ...(strategy.agentic ? {
      agentic_max_tool_calls: 20,
      agentic_timeout_seconds: 60,
      agentic_token_budget: 32_000,
    } : {}),
  };
  const updateStrategyConfig = (strategy: StrategyProfile, change: Partial<StrategyRunConfig>) => {
    setStrategyConfigs((current) => ({ ...current, [strategy.id]: { ...resolvedConfig(strategy), ...change } }));
  };
  const toggleStrategy = (strategyId: string, checked: boolean) => {
    setSelected((current) => checked
      ? [...current.filter((id) => id !== strategyId), strategyId]
      : current.filter((id) => id !== strategyId));
  };

  const requestPayload = (): CalibrationRequest => {
    const agent = selected
      .map((strategyId) => strategyMap.get(strategyId))
      .find((strategy) => strategy?.agentic);
    const agentConfig = agent ? strategyConfigs[agent.id] : undefined;
    const externalReranking = selected.some((id) => strategyMap.get(id)?.reranker === 'cohere');
    const agentic = selected.some((id) => strategyMap.get(id)?.agentic);
    return {
      evaluation_file: evaluationFile.trim() || null,
      strategies: selected,
      sample_size: sampleSize,
      weights,
      max_p95_ms: maxP95 ? Number(maxP95) : null,
      allow_external_reranking: externalReranking,
      allow_agentic_processing: agentic,
      agentic_max_tool_calls: agentConfig?.agentic_max_tool_calls ?? 20,
      agentic_timeout_seconds: agentConfig?.agentic_timeout_seconds ?? 60,
      agentic_token_budget: agentConfig?.agentic_token_budget ?? 32_000,
      strategy_configs: Object.fromEntries(selected.map((id) => [id, strategyConfigs[id] ?? { top_k: 10, candidate_k: id.includes('hybrid') ? 50 : 10 }])),
    };
  };

  const run = useQuery({
    queryKey: ['calibration', activeRun?.projectId, activeRun?.runId],
    queryFn: () => ragApi.getCalibration(activeRun!.projectId, activeRun!.runId),
    enabled: Boolean(activeRun),
    refetchInterval: (query) => {
      const status = (query.state.data as JobRun<CalibrationResult> | undefined)?.status;
      return status && ['completed', 'incomplete', 'failed', 'cancelled'].includes(status) ? false : 1_500;
    },
  });
  const startCalibration = useMutation({
    mutationFn: ({ targetProjectId, request }: { targetProjectId: string; request: CalibrationRequest }) =>
      ragApi.startCalibration(targetProjectId, request),
    onSuccess: (response, variables) => {
      setActiveRun({ projectId: variables.targetProjectId, runId: response.run_id });
      if (!embedded) setModalOpen(false);
    },
  });
  const saveConfig = useMutation({
    mutationFn: ({ targetProjectId, request }: { targetProjectId: string; request: CalibrationRequest }) =>
      ragApi.saveCalibrationConfig(targetProjectId, request),
  });
  const cancel = useMutation({
    mutationFn: () => ragApi.cancelCalibration(activeRun!.projectId, activeRun!.runId),
    onSuccess: () => void run.refetch(),
  });

  const terminal = Boolean(run.data && ['completed', 'incomplete', 'failed', 'cancelled'].includes(run.data.status));
  const runActive = Boolean(activeRun && !terminal);
  const configLocked = startCalibration.isPending || runActive;
  const exploratory = project?.benchmark_status === 'exploratory';
  const sampleUnavailable = availableQueries > 0 && sampleSize > availableQueries;
  const selectedUnavailable = selected
    .map((id) => strategyMap.get(id))
    .filter((strategy): strategy is StrategyProfile => Boolean(strategy))
    .map((strategy) => strategyUnavailableReason(project, strategy))
    .find(Boolean);
  const cannotRun = !project?.lexical_ready || exploratory || !selected.length || sampleUnavailable || Boolean(selectedUnavailable) || !weightsComplete || configLocked;

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!project || cannotRun) return;
    startCalibration.mutate({ targetProjectId: project.id, request: requestPayload() });
  };

  return (
    <div className="space-y-6">
      {!embedded ? <header className="flex flex-col justify-between gap-4 sm:flex-row sm:items-start">
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-ink">Calibración</h1>
          <p className="mt-2 max-w-3xl text-slate-600">Configure cada pipeline, ejecute la misma muestra y compare resultados reproducibles.</p>
        </div>
        <button type="button" className="btn-primary shrink-0" onClick={() => setModalOpen(true)} disabled={!projects.length || configLocked}>
          <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="1.8"><path d="M4 7h10M18 7h2M4 17h2M10 17h10M14 4v6M6 14v6" strokeLinecap="round" /></svg>
          Configurar
        </button>
      </header> : null}

      {exploratory ? <section role="status" className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-amber-950"><h2 className="font-bold">Corpus exploratorio: calibración deshabilitada</h2><p className="mt-1 text-sm leading-6">Puede usar este corpus Markdown en el chat con Agentic RAG. Para compararlo con BM25, Dense, RRF y reranking, agregue queries.parquet, qrels.parquet y gold.parquet desde la página Corpus.</p></section> : null}

      <section className="panel overflow-hidden">
        <div className="grid gap-4 border-b border-line p-5 sm:grid-cols-3">
          <div><p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Corpus</p><p className="mt-1 font-semibold text-ink">{project?.name ?? 'Sin corpus'}</p></div>
          <div><p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Muestra retrieval</p><p className="mt-1 font-mono text-xl font-bold text-primary">{sampleSize.toLocaleString('es-ES')}</p><p className="text-xs text-slate-500">{availableQueries ? availableQueries.toLocaleString('es-ES') + ' disponibles' : 'Sin preguntas registradas'}</p></div>
          <div><p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Estrategias</p><p className="mt-1 font-mono text-xl font-bold text-primary">{selected.length}</p><p className="text-xs text-slate-500">Todas reciben la misma lista ordenada de preguntas</p></div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] border-collapse text-left text-sm">
            <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-600"><tr><th className="px-5 py-3">Pipeline</th><th className="px-5 py-3">Top-k</th><th className="px-5 py-3">Candidatos</th><th className="px-5 py-3">Proveedor</th><th className="px-5 py-3">Tipo</th></tr></thead>
            <tbody className="divide-y divide-line">
              {selected.map((id) => {
                const strategy = strategyMap.get(id);
                if (!strategy) return null;
                const config = resolvedConfig(strategy);
                const execution = strategy.remote_context ? 'API' : 'CPU';
                return <tr key={id} className="hover:bg-red-50/30"><td className="px-5 py-4 font-semibold text-ink">{strategyLabel(id, strategy.label)}</td><td className="px-5 py-4 font-mono">{config.top_k}</td><td className="px-5 py-4 font-mono">{strategy.id.includes('hybrid') ? config.candidate_k : '—'}</td><td className="px-5 py-4 text-slate-600">{strategy.provider ?? 'Integrado'}</td><td className="px-5 py-4"><span className={'rounded-md border px-2 py-1 font-mono text-xs font-semibold ' + (execution === 'API' ? 'border-emerald-300 bg-emerald-100 text-emerald-800' : 'border-blue-300 bg-blue-100 text-blue-800')}>{execution}</span></td></tr>;
              })}
            </tbody>
          </table>
        </div>
        {!selected.length ? <p className="p-6 text-sm text-slate-600">Abra la configuración y seleccione al menos una estrategia.</p> : null}
      </section>

      {activeRun ? (
        <section className="panel p-5" aria-live="polite">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div><p className="eyebrow">Estado de ejecución</p><h2 className="mt-1 text-xl font-bold text-ink">{runStatusLabel(run.data?.status)}</h2></div>
            <div className="flex items-center gap-3">
              {run.data?.progress?.strategy_id ? <span className="text-sm font-semibold text-primary">{strategyLabel(run.data.progress.strategy_id, strategyMap.get(run.data.progress.strategy_id)?.label)}</span> : null}
              {runActive ? <button type="button" className="btn-secondary border-red-600 text-red-700 hover:bg-red-50" onClick={() => cancel.mutate()} disabled={cancel.isPending || run.data?.status === 'cancel_requested'}>{cancel.isPending ? 'Cancelando…' : 'Cancelar'}</button> : null}
            </div>
          </div>
          {runActive ? <div className="mt-4 h-2 overflow-hidden rounded-full bg-blue-100"><div className="h-full rounded-full bg-secondary transition-[width] duration-200" style={{ width: run.data?.progress?.total_queries ? Math.max(4, Math.min(100, ((run.data.progress.completed_queries ?? 0) / run.data.progress.total_queries) * 100)) + '%' : '8%' }} /></div> : null}
          {run.error ? <p role="alert" className="mt-4 rounded-lg bg-red-50 p-3 text-sm text-red-700">{errorMessage(run.error)}</p> : null}
          {run.data?.error ? <p role="alert" className="mt-4 rounded-lg bg-red-50 p-3 text-sm text-red-700">{run.data.error}</p> : null}
        </section>
      ) : null}

      {run.data?.result ? <ResultPanel result={run.data.result} strategies={strategyMap} /> : null}

      <Modal
        open={embedded || modalOpen}
        onClose={() => { if (!configLocked) setModalOpen(false); }}
        title="Configurar calibración"
        description="Los controles solo aparecen donde modifican realmente el pipeline."
        size="xl"
        inline={embedded}
        footer={(
          <div className="flex w-full flex-col gap-3 sm:flex-row sm:items-center">
            {saveConfig.isSuccess ? <span role="status" className="text-sm font-semibold text-emerald-700">Cambios guardados</span> : null}
            <div className="flex flex-1 flex-col-reverse gap-3 sm:flex-row sm:justify-end">
              <button type="button" className="btn-secondary" disabled={!project || !weightsComplete || configLocked || saveConfig.isPending} onClick={() => project && saveConfig.mutate({ targetProjectId: project.id, request: requestPayload() })}>{saveConfig.isPending ? 'Guardando…' : embedded ? 'Guardar Configuración' : 'Guardar configuración'}</button>
              <button type="submit" form="calibration-form" className="btn-primary" disabled={cannotRun}>{startCalibration.isPending || runActive ? 'Calibrando…' : embedded ? 'Ejecutar Evaluación' : 'Calibrar'}</button>
            </div>
          </div>
        )}
      >
        <form id="calibration-form" onSubmit={submit} className="space-y-6">
          <div className="space-y-5">
            <div className="space-y-4">
              {projects.length === 1 && project ? (
                <div className="rounded-lg border border-line bg-slate-50 p-3"><span className="field-label">Corpus</span><p className="font-semibold text-ink">{project.name}</p><p className="mt-1 text-xs text-slate-600">{availableQueries.toLocaleString('es-ES')} preguntas · índice léxico y denso</p></div>
              ) : (
                <label><span className="field-label">Corpus</span><select className="field" value={projectId} disabled={configLocked} onChange={(event) => { loadedProject.current = null; setProjectId(event.target.value); setActiveRun(null); }}><option value="">Seleccione</option>{projects.map((item) => <option key={item.id} value={item.id}>{item.name}{item.benchmark_status === 'exploratory' ? ' · exploratorio' : ''}</option>)}</select></label>
              )}
              {exploratory ? <p role="alert" className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-950">Este corpus todavía no tiene contrato de evaluación. Puede guardar la configuración, pero no iniciar la calibración hasta promoverlo desde Corpus.</p> : null}
              <div className="grid gap-3 sm:grid-cols-2">
                <label><span className="field-label">Preguntas del benchmark</span><input className="field" type="number" min="1" max="10000" value={sampleSize} disabled={configLocked} onChange={(event) => setSampleSize(Number(event.target.value))} /><span className="mt-1 block text-xs text-slate-500">La misma muestra se ejecuta una vez en cada estrategia seleccionada.</span></label>
                <label><span className="field-label">Latencia p95 máxima</span><input className="field" type="number" min="1" value={maxP95} disabled={configLocked} onChange={(event) => setMaxP95(event.target.value)} placeholder="Sin límite" /></label>
              </div>
              {sampleUnavailable ? <p role="alert" className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">Este corpus solo contiene {availableQueries.toLocaleString('es-ES')} preguntas. Importe el bundle de 500 preguntas para ejecutar la campaña completa.</p> : null}
              <fieldset>
                <legend className="field-label">Pesos de decisión</legend>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-5 lg:grid-cols-2 xl:grid-cols-5">{WEIGHT_KEYS.map((key) => <label key={key}><span className="mb-1 block text-xs text-slate-600">{WEIGHT_LABELS[key]}</span><span className="relative block"><input className="field px-2 pr-7 font-mono text-sm" aria-label={`${WEIGHT_LABELS[key]}: porcentaje de prioridad`} type="number" min="0" max={availableWeightPoints(weights, key)} step="1" value={weightPoints(weights[key])} disabled={configLocked} onChange={(event) => setWeights((current) => withWeightPoints(current, key, Number(event.target.value)))} /><span aria-hidden="true" className="pointer-events-none absolute inset-y-0 right-2 flex items-center text-sm text-slate-500">%</span></span></label>)}</div>
                <p role="status" className={'mt-2 text-xs ' + (weightsComplete ? 'text-emerald-700' : 'text-amber-800')}>Total asignado: <strong>{assignedWeightPoints} %</strong>. {weightsComplete ? 'Distribución válida.' : assignedWeightPoints < 100 ? `Faltan ${100 - assignedWeightPoints} puntos por distribuir.` : `Reduzca ${assignedWeightPoints - 100} puntos para continuar.`}</p>
              </fieldset>
              <label><span className="field-label">Archivo de evaluación opcional</span><input className="field font-mono text-sm" value={evaluationFile} disabled={configLocked} onChange={(event) => setEvaluationFile(event.target.value)} placeholder="D:\\evaluacion\\queries.jsonl" /></label>
            </div>

            <fieldset>
              <legend className="field-label">Estrategias y parámetros</legend>
              <div className="grid gap-3 lg:grid-cols-2">
                {strategies.map((strategy) => {
                  const reason = strategyUnavailableReason(project, strategy);
                  const checked = selected.includes(strategy.id);
                  const config = resolvedConfig(strategy);
                  const hybrid = strategy.id.includes('hybrid');
                  const execution = strategy.remote_context ? 'API' : 'CPU';
                  return (
                    <div key={strategy.id} className={'rounded-xl border p-4 ' + (reason ? 'border-slate-200 bg-slate-50 opacity-65' : 'border-slate-300 bg-slate-100')}>
                      <label className={'flex items-start gap-3 ' + (reason || configLocked ? 'cursor-not-allowed' : 'cursor-pointer')}>
                        <input type="checkbox" className="mt-1 h-4 w-4 accent-[#c74634]" checked={checked} disabled={Boolean(reason) || configLocked} onChange={(event) => toggleStrategy(strategy.id, event.target.checked)} />
                        <span className="min-w-0 flex-1"><span className="flex items-start justify-between gap-3"><span className="font-semibold text-ink">{strategyLabel(strategy.id, strategy.label)}</span><span className={'rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold ' + (execution === 'API' ? 'border-emerald-300 bg-emerald-100 text-emerald-800' : 'border-blue-300 bg-blue-100 text-blue-800')}>{execution}</span></span><span className="mt-1 block text-xs leading-5 text-slate-600">{strategyDescription(strategy, reason)}</span></span>
                      </label>
                      {checked && !reason ? (
                        <div className="mt-3 grid gap-3 border-t border-line pt-3 sm:grid-cols-2">
                          {!strategy.agentic ? <label><span className="mb-1 block text-xs font-semibold text-slate-700">Top-k</span><input className="field" type="number" min="1" max="50" value={config.top_k} disabled={configLocked} onChange={(event) => updateStrategyConfig(strategy, { top_k: Number(event.target.value) })} /></label> : null}
                          {hybrid ? <label><span className="mb-1 block text-xs font-semibold text-slate-700">Candidatos a fusionar/rerankear</span><input className="field" type="number" min={config.top_k} max="200" value={config.candidate_k} disabled={configLocked} onChange={(event) => updateStrategyConfig(strategy, { candidate_k: Number(event.target.value) })} /></label> : <div />}
                          {strategy.agentic ? (
                            <div className="sm:col-span-2">
                              <p className="text-xs font-semibold text-slate-700">Herramientas disponibles</p>
                              <div className="mt-2 flex flex-wrap gap-2">{['Listar documentos', 'Buscar texto', 'Leer documento'].map((tool) => <span key={tool} className="rounded-md border border-line bg-white px-2 py-1 text-xs text-slate-700">{tool}</span>)}</div>
                              <div className="mt-3 grid gap-3 sm:grid-cols-3">
                                <label><span className="mb-1 block text-xs text-slate-600">Llamadas</span><input className="field" type="number" min="1" max="100" value={config.agentic_max_tool_calls ?? 20} onChange={(event) => updateStrategyConfig(strategy, { agentic_max_tool_calls: Number(event.target.value) })} /></label>
                                <label><span className="mb-1 block text-xs text-slate-600">Timeout (s)</span><input className="field" type="number" min="1" max="600" value={config.agentic_timeout_seconds ?? 60} onChange={(event) => updateStrategyConfig(strategy, { agentic_timeout_seconds: Number(event.target.value) })} /></label>
                                <label><span className="mb-1 block text-xs text-slate-600">Tokens</span><input className="field" type="number" min="1000" max="1000000" step="1000" value={config.agentic_token_budget ?? 32000} onChange={(event) => updateStrategyConfig(strategy, { agentic_token_budget: Number(event.target.value) })} /></label>
                              </div>
                            </div>
                          ) : null}
                        </div>
                      ) : null}
                    </div>
                  );
                })}
              </div>
            </fieldset>
          </div>
          {selectedUnavailable ? <p role="alert" className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">{selectedUnavailable}</p> : null}
          {saveConfig.error ? <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{errorMessage(saveConfig.error)}</p> : null}
          {startCalibration.error ? <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{errorMessage(startCalibration.error)}</p> : null}
        </form>
      </Modal>
    </div>
  );
}

export function CalibrationWorkbench({
  corpusId,
  onCorpusChange,
  appliedCalibration,
  onExperimentCompleted,
}: {
  corpusId?: string;
  onCorpusChange?: (corpusId: string) => void;
  appliedCalibration?: { projectId: string; calibration: CalibrationRequest; revision: number } | null;
  onExperimentCompleted?: (experimentId: string) => void;
}) {
  const queryClient = useQueryClient();
  const projectsQuery = useQuery({ queryKey: ['projects'], queryFn: ragApi.listProjects });
  const strategiesQuery = useQuery({ queryKey: ['strategies'], queryFn: ragApi.listStrategies });
  const providerSettingsQuery = useQuery({ queryKey: ['provider-settings'], queryFn: ragApi.getProviderSettings, retry: false });
  const [projectId, setProjectId] = useState('');
  const [selected, setSelected] = useState<string[]>([]);
  const [expandedStrategyId, setExpandedStrategyId] = useState<string | null>(null);
  const [sampleSize, setSampleSize] = useState(500);
  const [maxP95, setMaxP95] = useState('');
  const [weights, setWeights] = useState<CalibrationWeights>({
    quality: 0.5,
    latency: 0.2,
    cost: 0.15,
    privacy: 0.1,
    stability: 0.05,
  });
  const [strategyConfigs, setStrategyConfigs] = useState<Record<string, StrategyRunConfig>>({});
  const [runDialogOpen, setRunDialogOpen] = useState(false);
  const [runDialogStep, setRunDialogStep] = useState<'context' | 'plan'>('context');
  const [useCaseDescription, setUseCaseDescription] = useState('');
  const [useCaseAnalysis, setUseCaseAnalysis] = useState<UseCaseAnalysis | null>(null);
  const [acceptedSuggestionIds, setAcceptedSuggestionIds] = useState<string[]>([]);
  const [reviewedWeightOverrides, setReviewedWeightOverrides] = useState<Partial<CalibrationWeights>>({});
  const [plannedCalibration, setPlannedCalibration] = useState<CalibrationRequest | null>(null);
  const [pendingExperiment, setPendingExperiment] = useState<CalibrationExperiment | null>(null);
  const [autoStartPendingExperiment, setAutoStartPendingExperiment] = useState(false);
  const [activeExperimentId, setActiveExperimentId] = useState<string | null>(null);
  const [analyticsNavigationCompleteFor, setAnalyticsNavigationCompleteFor] = useState<string | null>(null);
  const [calibrationWorkflowActive, setCalibrationWorkflowActive] = useState(false);
  const [indexJobId, setIndexJobId] = useState<string | null>(null);
  const [runAfterIndex, setRunAfterIndex] = useState<PostIndexAction | null>(null);
  const { toast, showToast, dismissToast } = useToast();
  const runAfterIndexRef = useRef<PostIndexAction | null>(null);
  const pendingApprovalRef = useRef<CalibrationExperiment | null>(null);
  const terminalToastKey = useRef<string | null>(null);
  const loadedProject = useRef<string | null>(null);
  const appliedExternalCorpus = useRef<string | undefined>(undefined);
  const corpusSelect = useRef<HTMLSelectElement>(null);
  const weightInputs = useRef<Record<string, HTMLInputElement | null>>({});
  const strategyInputs = useRef<Record<string, HTMLInputElement | null>>({});
  const activeStrategyProgressItem = useRef<HTMLLIElement>(null);
  const appliedCalibrationRevision = useRef<number | null>(null);

  const projects = projectsQuery.data ?? [];
  const strategies = strategiesQuery.data ?? [];
  const strategyMap = useMemo(
    () => new Map(strategies.map((strategy) => [strategy.id, strategy])),
    [strategies],
  );
  const project = projects.find((item) => item.id === projectId);
  const availableQueries = Number(project?.manifest_counts?.queries ?? 0);
  const advisorSettings = providerSettingsQuery.data?.calibration_advisor;
  const advisorModel = advisorSettings?.model ?? '';
  const advisorAvailable = Boolean(
    advisorModel && advisorSettings?.available_models.includes(advisorModel),
  );
  const maxSampleSize = Math.max(1, availableQueries);
  const assignedWeightPoints = totalWeightPoints(weights);
  const weightsComplete = assignedWeightPoints === 100;

  useEffect(() => {
    const hasExternalCorpus = Boolean(corpusId && projects.some((item) => item.id === corpusId));
    if (hasExternalCorpus && corpusId !== appliedExternalCorpus.current) {
      appliedExternalCorpus.current = corpusId;
      if (corpusId === projectId) return;
      loadedProject.current = null;
      setProjectId(corpusId ?? '');
      setPendingExperiment(null);
      setActiveExperimentId(null);
      return;
    }
    if (!projectId && projects[0]) {
      loadedProject.current = null;
      setProjectId(projects[0].id);
      setPendingExperiment(null);
      setActiveExperimentId(null);
    }
  }, [corpusId, projectId, projects]);

  const configQuery = useQuery({
    queryKey: ['calibration-config', projectId],
    queryFn: () => ragApi.getCalibrationConfig(projectId),
    enabled: Boolean(projectId),
  });

  useEffect(() => {
    if (!projectId || !strategies.length || loadedProject.current === projectId) return;
    if (!configQuery.data && configQuery.isPending) return;
    loadedProject.current = projectId;
    const saved = configQuery.data;
    const defaults = Object.fromEntries(strategies.map((strategy) => [
      strategy.id,
      {
        top_k: 10,
        candidate_k: strategy.id.includes('hybrid') ? 50 : 10,
        ...(strategy.agentic ? {
          agentic_max_tool_calls: 20,
          agentic_timeout_seconds: 60,
          agentic_token_budget: 32_000,
        } : {}),
      },
    ]));
    setStrategyConfigs({ ...defaults, ...(saved?.strategy_configs ?? {}) });
    setSelected(
      saved?.strategies?.length
        ? saved.strategies
        : strategies.filter((strategy) => strategy.available !== false).map((strategy) => strategy.id),
    );
    const savedSampleSize = saved?.sample_size ?? Math.min(500, availableQueries || 500);
    setSampleSize(availableQueries ? Math.min(savedSampleSize, availableQueries) : savedSampleSize);
    setMaxP95(saved?.max_p95_ms ? String(saved.max_p95_ms) : '');
    setWeights(saved?.weights ?? weights);
  }, [availableQueries, configQuery.data, configQuery.isPending, projectId, strategies]);

  useEffect(() => {
    if (sampleSize > maxSampleSize) setSampleSize(maxSampleSize);
  }, [maxSampleSize, sampleSize]);

  useEffect(() => {
    if (
      !appliedCalibration
      || appliedCalibration.projectId !== projectId
      || appliedCalibration.revision === appliedCalibrationRevision.current
    ) return;
    appliedCalibrationRevision.current = appliedCalibration.revision;
    const appliedConfigs = appliedCalibration.calibration.strategy_configs ?? {};
    setStrategyConfigs((current) => ({ ...current, ...appliedConfigs }));
  }, [appliedCalibration, projectId]);

  const resolvedConfig = (strategy: StrategyProfile): StrategyRunConfig =>
    strategyConfigs[strategy.id] ?? {
      top_k: 10,
      candidate_k: strategy.id.includes('hybrid') ? 50 : 10,
      ...(strategy.agentic ? {
        agentic_max_tool_calls: 20,
        agentic_timeout_seconds: 60,
        agentic_token_budget: 32_000,
      } : {}),
    };
  const updateStrategyConfig = (strategy: StrategyProfile, change: Partial<StrategyRunConfig>) => {
    setStrategyConfigs((current) => ({
      ...current,
      [strategy.id]: { ...resolvedConfig(strategy), ...change },
    }));
  };
  const toggleStrategy = (strategyId: string, checked: boolean) => {
    setSelected((current) => checked
      ? [...current.filter((id) => id !== strategyId), strategyId]
      : current.filter((id) => id !== strategyId));
    if (!checked) setExpandedStrategyId((current) => current === strategyId ? null : current);
  };
  const requestPayload = (): CalibrationRequest => {
    const selectedStrategies = selected.filter((id) => strategyMap.has(id));
    const agent = selectedStrategies.map((id) => strategyMap.get(id)).find((item) => item?.agentic);
    const agentConfig = agent ? resolvedConfig(agent) : undefined;
    return {
      evaluation_file: null,
      strategies: selectedStrategies,
      sample_size: sampleSize,
      weights,
      max_p95_ms: maxP95 ? Number(maxP95) : null,
      allow_external_reranking: selectedStrategies.some((id) => strategyMap.get(id)?.reranker === 'cohere'),
      allow_agentic_processing: selectedStrategies.some((id) => strategyMap.get(id)?.agentic),
      agentic_max_tool_calls: agentConfig?.agentic_max_tool_calls ?? 20,
      agentic_timeout_seconds: agentConfig?.agentic_timeout_seconds ?? 60,
      agentic_token_budget: agentConfig?.agentic_token_budget ?? 32_000,
      strategy_configs: Object.fromEntries(selectedStrategies.map((id) => [
        id,
        strategyConfigs[id] ?? {
          top_k: 10,
          candidate_k: id.includes('hybrid') ? 50 : 10,
          ...(strategyMap.get(id)?.agentic ? {
            agentic_max_tool_calls: 20,
            agentic_timeout_seconds: 60,
            agentic_token_budget: 32_000,
          } : {}),
        },
      ])),
    };
  };
  const requestWithSuggestions = (context: UseCaseContext | null): CalibrationRequest => {
    const request = requestPayload();
    if (!context) return request;
    const accepted = new Set(context.accepted_suggestion_ids);
    context.suggestions.forEach((suggestion) => {
      if (!accepted.has(suggestion.suggestion_id)) return;
      if (suggestion.field === 'max_p95_ms') {
        request.max_p95_ms = suggestion.proposed_value;
        return;
      }
      const weight = suggestion.field.replace('weights.', '') as keyof CalibrationWeights;
      if (weight in request.weights && suggestion.proposed_value !== null) {
        request.weights = { ...request.weights, [weight]: suggestion.proposed_value };
      }
    });
    return request;
  };

  const selectedProfiles = selected
    .map((id) => strategyMap.get(id))
    .filter((strategy): strategy is StrategyProfile => Boolean(strategy));
  const needsLexicalIndex = !project?.lexical_ready;
  const needsLocalDenseIndex = selectedProfiles.some((strategy) => strategy.requires_dense && !usesOpenAiDenseIndex(strategy.id))
    && !project?.dense_ready;
  const needsOpenAiIndex = selected.some(usesOpenAiDenseIndex)
    && !project?.openai_dense_ready;
  const needsIndexPreparation = needsLexicalIndex || needsLocalDenseIndex || needsOpenAiIndex;

  const analyzeUseCase = useMutation({
    mutationFn: (description: string) => ragApi.analyzeCalibrationExperimentContext(projectId, {
      calibration: requestPayload(),
      advisor_model: advisorModel,
      description,
    }),
    onSuccess: (analysis) => {
      setUseCaseAnalysis(analysis);
      setAcceptedSuggestionIds([]);
      setReviewedWeightOverrides({});
      setRunDialogStep('plan');
    },
  });
  const createExperiment = useMutation({
    mutationFn: async ({ context, calibration }: { context: UseCaseContext | null; calibration: CalibrationRequest }) => {
      const created = await ragApi.createCalibrationExperiment(projectId, {
        calibration,
        optimization_mode: 'auto',
        advisor_model: advisorModel,
        use_case_context: context,
      });
      const experimentId = created.id || created.experiment_id;
      if (!experimentId) throw new Error('El backend no devolvió el identificador del experimento.');
      return created;
    },
    onSuccess: (experiment, variables) => {
      setPendingExperiment(experiment);
      setPlannedCalibration(variables.calibration);
      setRunDialogStep('plan');
      setAutoStartPendingExperiment(true);
    },
    onError: () => {
      setCalibrationWorkflowActive(false);
      setRunDialogOpen(true);
    },
  });
  const approveExperiment = useMutation({
    mutationFn: (experiment: CalibrationExperiment) => {
      const experimentId = experiment.id || experiment.experiment_id;
      const planHash = experiment.plan?.plan_hash;
      if (!experimentId || !planHash) throw new Error('The plan did not provide an approvable confirmation.');
      return ragApi.approveCalibrationExperiment(experimentId, planHash);
    },
    onSuccess: (experiment) => {
      const experimentId = experiment.id || experiment.experiment_id;
      if (!experimentId) throw new Error('The backend did not return an experiment identifier.');
      pendingApprovalRef.current = null;
      setPendingExperiment(null);
      setRunDialogOpen(false);
      if (plannedCalibration) {
        setWeights(plannedCalibration.weights);
        setMaxP95(plannedCalibration.max_p95_ms === null || plannedCalibration.max_p95_ms === undefined
          ? ''
          : String(plannedCalibration.max_p95_ms));
      }
      setActiveExperimentId(experimentId);
      setAnalyticsNavigationCompleteFor(null);
      void queryClient.invalidateQueries({ queryKey: ['calibration-experiments'] });
    },
    onError: () => {
      setCalibrationWorkflowActive(false);
      setRunDialogOpen(true);
    },
  });
  const discardExperiment = useMutation({
    mutationFn: (experimentId: string) => ragApi.deleteCalibrationExperiment(experimentId),
    onSettled: () => {
      pendingApprovalRef.current = null;
      setPendingExperiment(null);
    },
  });
  const buildIndex = useMutation({
    mutationFn: () => ragApi.startIndex(projectId, needsLocalDenseIndex, false, needsOpenAiIndex),
    onSuccess: (response) => setIndexJobId(response.job_id),
    onError: () => {
      runAfterIndexRef.current = null;
      setRunAfterIndex(null);
      setCalibrationWorkflowActive(false);
    },
  });
  const indexJob = useQuery({
    queryKey: ['jobs', indexJobId],
    queryFn: () => ragApi.getJob(indexJobId!),
    enabled: Boolean(indexJobId),
    refetchInterval: (query) => {
      const status = (query.state.data as JobRun | undefined)?.status;
      return status && ['completed', 'failed', 'cancelled'].includes(status) ? false : 1_500;
    },
  });
  useEffect(() => {
    if (indexJob.data?.status === 'completed') {
      void queryClient.invalidateQueries({ queryKey: ['projects'] });
      const nextAction = runAfterIndexRef.current;
      if (nextAction) {
        runAfterIndexRef.current = null;
        setRunAfterIndex(null);
        if (nextAction === 'approve-experiment' && pendingApprovalRef.current) approveExperiment.mutate(pendingApprovalRef.current);
        else setCalibrationWorkflowActive(false);
      }
      return;
    }
    if (indexJob.data?.status === 'failed' || indexJob.data?.status === 'cancelled' || indexJob.isError) {
      runAfterIndexRef.current = null;
      setRunAfterIndex(null);
      setCalibrationWorkflowActive(false);
    }
  }, [approveExperiment, indexJob.data?.status, indexJob.isError, queryClient]);
  const experimentRun = useQuery({
    queryKey: ['calibration-experiment', activeExperimentId],
    queryFn: () => ragApi.getCalibrationExperiment(activeExperimentId!),
    enabled: Boolean(activeExperimentId),
    refetchInterval: (query) => {
      const status = (query.state.data as CalibrationExperiment | undefined)?.status;
      return status && ['completed', 'incomplete', 'failed', 'cancelled'].includes(status) ? false : 1_500;
    },
  });
  const terminalRun = Boolean(experimentRun.data && ['completed', 'incomplete', 'failed', 'cancelled'].includes(experimentRun.data.status));
  const terminalStatus = terminalRun ? experimentRun.data?.status : undefined;
  useEffect(() => {
    if (!terminalStatus || !activeExperimentId) return;
    const key = `${activeExperimentId}:${terminalStatus}`;
    if (terminalToastKey.current === key) return;
    terminalToastKey.current = key;
    showToast(
      terminalStatus === 'completed'
        ? { tone: 'success', message: 'Calibración finalizada correctamente.' }
        : terminalStatus === 'incomplete'
          ? { tone: 'error', message: 'La calibración finalizó con resultados incompletos.' }
          : terminalStatus === 'cancelled'
            ? { tone: 'error', message: 'La calibración fue cancelada.' }
            : { tone: 'error', message: 'La calibración no pudo completarse.' },
    );
    if (terminalStatus === 'completed' || terminalStatus === 'incomplete') onExperimentCompleted?.(activeExperimentId);
  }, [activeExperimentId, onExperimentCompleted, showToast, terminalStatus]);
  useEffect(() => {
    if (!terminalRun || !activeExperimentId) return;
    void queryClient.invalidateQueries({ queryKey: ['calibration-experiments'] });
  }, [activeExperimentId, queryClient, terminalRun]);
  const completedCalibration = experimentRun.data?.status === 'completed' || experimentRun.data?.status === 'incomplete';
  const analyticsTransitioning = Boolean(
    completedCalibration && activeExperimentId && analyticsNavigationCompleteFor !== activeExperimentId,
  );
  useEffect(() => {
    if (!analyticsTransitioning || !activeExperimentId) return;

    let attempts = 0;
    let timeoutId: ReturnType<typeof window.setTimeout> | undefined;
    const runId = activeExperimentId;
    const finishTransition = () => {
      setAnalyticsNavigationCompleteFor(runId);
      setCalibrationWorkflowActive(false);
    };
    const scrollToAnalytics = () => {
      const analytics = document.getElementById('agentic-analytics');
      if (analytics && typeof analytics.scrollIntoView === 'function') {
        const reducedMotion = typeof window.matchMedia === 'function'
          && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        analytics.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'start' });
        timeoutId = window.setTimeout(finishTransition, reducedMotion ? 0 : 550);
        return;
      }
      // ponytail: wait at most two seconds for a first-run Analytics render; replace with an explicit ready signal if history loading grows beyond this bound.
      if (attempts++ < 20) timeoutId = window.setTimeout(scrollToAnalytics, 100);
      else finishTransition();
    };

    timeoutId = window.setTimeout(scrollToAnalytics, 0);
    return () => {
      if (timeoutId !== undefined) window.clearTimeout(timeoutId);
    };
  }, [activeExperimentId, analyticsTransitioning]);
  useEffect(() => {
    if (terminalRun && !completedCalibration) setCalibrationWorkflowActive(false);
  }, [completedCalibration, terminalRun]);

  const selectedReasons = selectedProfiles
    .map((strategy) => strategyUnavailableReason(project, strategy, true))
    .filter((reason): reason is string => Boolean(reason));
  const blockingRequirements = [
    project?.benchmark_status === 'exploratory' ? 'El corpus requiere queries, qrels y gold para calibrarse.' : null,
    !selected.length ? 'Seleccione al menos una estrategia.' : null,
    !weightsComplete ? `Distribuya exactamente 100 % entre los cinco criterios; el total actual es ${assignedWeightPoints} %.` : null,
    ...selectedReasons,
  ].filter((value): value is string => Boolean(value));
  const preparingIndexes = buildIndex.isPending || Boolean(runAfterIndex);
  const calibrationActive = Boolean(activeExperimentId && !terminalRun);
  const runBusy = calibrationWorkflowActive || createExperiment.isPending || approveExperiment.isPending || preparingIndexes || calibrationActive || analyticsTransitioning;
  const configLocked = runBusy || Boolean(pendingExperiment);
  const indexProgress = indexJob.data?.progress;
  const indexFailure = indexJob.isError
    ? indexJob.error
    : indexJob.data?.status === 'failed'
      ? indexJob.data.error ?? 'No se pudo preparar los índices requeridos.'
      : indexJob.data?.status === 'cancelled'
        ? 'La preparación de índices fue cancelada.'
        : null;
  const indexProgressPercent = indexJob.data?.status === 'completed'
    ? 100
    : indexProgress?.total_steps
      ? Math.round((indexProgress.completed_steps ?? 0) / indexProgress.total_steps * 100)
      : 0;
  const calibrationProgress = experimentRun.data?.progress;
  const strategyProgress = calibrationProgress?.strategy_progress ?? [];
  const activeStrategyProgress = strategyProgress.find(
    (item) => item.strategy_id === calibrationProgress?.active_strategy_id,
  ) ?? strategyProgress.find((item) => item.status === 'running');
  const activeTrialProgress = activeStrategyProgress?.latest_trial;
  const activeStrategy = activeStrategyProgress
    ? strategyMap.get(activeStrategyProgress.strategy_id)
    : undefined;
  const currentStrategyLabel = activeStrategy
    ? strategyLabel(activeStrategy.id, activeStrategy.label)
    : activeStrategyProgress?.strategy_id ?? 'Ejecutando la campaña';
  const completedQueryEvaluations = Math.max(0, calibrationProgress?.completed_query_evaluations ?? 0);
  const maxQueryEvaluations = Math.max(0, calibrationProgress?.max_query_evaluations ?? 0);
  const legacyCompletedTrials = Math.max(0, calibrationProgress?.completed_trials ?? 0);
  const legacyTotalTrials = Math.max(0, calibrationProgress?.total_trials ?? 0);
  const rawCalibrationProgressPercent = maxQueryEvaluations > 0
    ? Math.round(Math.min(completedQueryEvaluations, maxQueryEvaluations) / maxQueryEvaluations * 100)
    : legacyTotalTrials > 0
      ? Math.round(Math.min(legacyCompletedTrials, legacyTotalTrials) / legacyTotalTrials * 100)
      : 0;
  const calibrationProgressPercent = calibrationActive
    ? Math.max(1, Math.min(99, rawCalibrationProgressPercent))
    : 0;
  const loadingProgressPercent = analyticsTransitioning ? 100 : preparingIndexes ? indexProgressPercent : calibrationProgressPercent;
  const loadingProgressLabel = analyticsTransitioning
    ? 'Progreso de navegación hacia Analytics'
    : preparingIndexes ? 'Progreso de preparación de índices' : 'Progreso de optimización';
  const loadingStageLabel = analyticsTransitioning
    ? 'Preparando el informe de Analytics…'
    : preparingIndexes
    ? indexStageLabel(indexProgress?.stage_id)
    : calibrationActive ? calibrationProgress?.message ?? currentStrategyLabel : 'Creando la campaña';

  useEffect(() => {
    if (!calibrationProgress?.active_strategy_id) return;
    const item = activeStrategyProgressItem.current;
    if (item && typeof item.scrollIntoView === 'function') {
      item.scrollIntoView({ block: 'nearest' });
    }
  }, [calibrationProgress?.active_strategy_id, calibrationProgress?.active_trial_id, strategyProgress.length]);

  const focusFirstBlockingRequirement = () => {
    const invalidStrategy = selectedProfiles.find((strategy) => strategyUnavailableReason(project, strategy, true));
    const target = project?.benchmark_status === 'exploratory'
      ? corpusSelect.current
      : !selected.length
        ? strategyInputs.current[strategies[0]?.id ?? '']
        : !weightsComplete
          ? weightInputs.current.quality
          : strategyInputs.current[invalidStrategy?.id ?? ''];
    if (typeof target?.scrollIntoView === 'function') target.scrollIntoView({ behavior: 'smooth', block: 'center' });
    target?.focus();
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (runBusy) return;
    if (blockingRequirements.length) {
      focusFirstBlockingRequirement();
      return;
    }
    if (!advisorAvailable) return;
    setUseCaseDescription('');
    setUseCaseAnalysis(null);
    setAcceptedSuggestionIds([]);
    setReviewedWeightOverrides({});
    setPlannedCalibration(null);
    setRunDialogStep('context');
    setRunDialogOpen(true);
  };

  const contextForPlan = (): UseCaseContext | null => useCaseAnalysis
    ? { ...useCaseAnalysis.context, accepted_suggestion_ids: acceptedSuggestionIds }
    : null;
  const reviewedContext = contextForPlan();
  const suggestedCalibration = requestWithSuggestions(reviewedContext);
  const reviewedCalibration: CalibrationRequest = {
    ...suggestedCalibration,
    weights: { ...suggestedCalibration.weights, ...reviewedWeightOverrides },
  };
  const reviewedWeightPoints = totalWeightPoints(reviewedCalibration.weights);
  const reviewedWeightsComplete = reviewedWeightPoints === 100;

  const toggleSuggestion = (suggestion: UseCaseSuggestion, checked: boolean) => {
    setAcceptedSuggestionIds((current) => checked
      ? [...current, suggestion.suggestion_id]
      : current.filter((id) => id !== suggestion.suggestion_id));
    if (!suggestion.field.startsWith('weights.')) return;
    const key = suggestion.field.replace('weights.', '') as keyof CalibrationWeights;
    setReviewedWeightOverrides((current) => {
      const next = { ...current };
      delete next[key];
      return next;
    });
  };

  const updateReviewedWeight = (key: keyof CalibrationWeights, requested: number) => {
    const max = Math.max(
      weightPoints(reviewedCalibration.weights[key]),
      availableWeightPoints(reviewedCalibration.weights, key),
    );
    const points = Math.min(max, Math.max(0, Math.round(Number.isFinite(requested) ? requested : 0)));
    setReviewedWeightOverrides((current) => ({ ...current, [key]: points / 100 }));
    setAcceptedSuggestionIds((current) => current.filter((id) => !useCaseAnalysis?.context.suggestions.some(
      (suggestion) => suggestion.suggestion_id === id && suggestion.field === `weights.${key}`,
    )));
  };

  const createReviewedExperiment = () => {
    if (!reviewedWeightsComplete) return;
    setCalibrationWorkflowActive(true);
    setRunDialogOpen(false);
    createExperiment.mutate({ context: reviewedContext, calibration: reviewedCalibration });
  };

  const prepareAndReview = () => {
    const description = useCaseDescription.trim();
    if (!description) {
      setCalibrationWorkflowActive(true);
      setRunDialogOpen(false);
      createExperiment.mutate({ context: null, calibration: requestPayload() });
      return;
    }
    if (useCaseAnalysis) createReviewedExperiment();
    else analyzeUseCase.mutate(description);
  };

  const closeRunDialog = () => {
    if (createExperiment.isPending || analyzeUseCase.isPending || approveExperiment.isPending || discardExperiment.isPending) return;
    const experimentId = pendingExperiment?.id || pendingExperiment?.experiment_id;
    if (experimentId) discardExperiment.mutate(experimentId);
    setRunDialogOpen(false);
  };

  const returnToContext = () => {
    const experimentId = pendingExperiment?.id || pendingExperiment?.experiment_id;
    if (experimentId) discardExperiment.mutate(experimentId);
    setRunDialogStep('context');
  };

  const approvePendingExperiment = () => {
    if (!pendingExperiment) return;
    setCalibrationWorkflowActive(true);
    setRunDialogOpen(false);
    if (needsIndexPreparation) {
      pendingApprovalRef.current = pendingExperiment;
      runAfterIndexRef.current = 'approve-experiment';
      setRunAfterIndex('approve-experiment');
      buildIndex.mutate();
      return;
    }
    approveExperiment.mutate(pendingExperiment);
  };

  useEffect(() => {
    if (!autoStartPendingExperiment || !pendingExperiment) return;
    setAutoStartPendingExperiment(false);
    approvePendingExperiment();
  }, [autoStartPendingExperiment, pendingExperiment, approvePendingExperiment]);

  return (
    <>
      {toast ? <Toast toast={toast} onDismiss={dismissToast} /> : null}
      <div className="space-y-6" aria-busy={runBusy}>
        <section className="panel p-5 sm:p-6" aria-labelledby="calibration-title">
        <header>
          <p className="eyebrow">Configuración de estrategias</p>
          <h2 id="calibration-title" className="mt-1 text-2xl font-bold text-ink">RAG Optimizer</h2>
          <p className="mt-2 text-sm leading-6 text-slate-600">
            Use este módulo para medir qué estrategia RAG funciona mejor sobre el mismo corpus, las mismas preguntas y los mismos criterios. La configuración se guarda por corpus; al ejecutar, todas las estrategias seleccionadas reciben la misma muestra y sus resultados se comparan por calidad, latencia, coste, privacidad y estabilidad.
          </p>
        </header>
        <form className="mt-6 space-y-6" onSubmit={submit}>
          <section className="space-y-4 rounded-xl border border-line bg-slate-50/50 p-4" aria-labelledby="calibration-context-title">
            <div>
              <h3 id="calibration-context-title" className="field-label">Corpus y muestra de calibración</h3>
              <p className="text-sm leading-6 text-slate-600">Este bloque fija la evidencia y las restricciones que todas las estrategias recibirán por igual; así, el ranking compara resultados bajo las mismas condiciones y no configuraciones distintas.</p>
          </div>
          <div className="grid gap-4 lg:grid-cols-3">
            <div className="block">
              <div className="flex items-center gap-1"><label htmlFor="calibration-project" className="field-label mb-0">Corpus</label><ParameterHelp label="Corpus" id="calibration-project-help" description="El corpus aporta consultas, juicios y documentos; la configuración específica se ajusta en cada tarjeta de estrategia." /></div>
              <select id="calibration-project" ref={corpusSelect} aria-label="Corpus de calibración" aria-describedby="calibration-project-help" className="field mt-1.5" value={projectId} disabled={configLocked} onChange={(event) => { loadedProject.current = null; setPendingExperiment(null); setActiveExperimentId(null); setProjectId(event.target.value); onCorpusChange?.(event.target.value); }}>
                {projects.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select>
            </div>
            <div>
              <div className="flex items-center gap-1"><label htmlFor="calibration-sample-size" className="field-label mb-0">Preguntas Del Benchmark</label><ParameterHelp label="Preguntas del benchmark" id="calibration-sample-size-help" description="Define el tamaño de una muestra estratificada que se ejecuta exactamente una vez en cada estrategia seleccionada." /></div>
              <input id="calibration-sample-size" aria-describedby="calibration-sample-size-help" className="field mt-1.5" type="number" min="1" max={maxSampleSize} value={sampleSize} disabled={configLocked} onChange={(event) => setSampleSize(Math.min(Math.max(1, Number(event.target.value)), maxSampleSize))} />
            </div>
            <div>
              <div className="flex items-center gap-1"><label htmlFor="calibration-max-p95" className="field-label mb-0">Latencia p95 Máxima</label><ParameterHelp label="Latencia p95 máxima" id="calibration-max-p95-help" align="end" description="Es opcional: las estrategias que la superen se excluyen de la recomendación, aunque sus métricas sigan disponibles." /></div>
              <input id="calibration-max-p95" aria-describedby="calibration-max-p95-help" className="field mt-1.5" type="number" min="1" value={maxP95} disabled={configLocked} onChange={(event) => setMaxP95(event.target.value)} placeholder="Sin límite" />
            </div>
          </div>

          </section>

          <section className="rounded-xl border border-line bg-slate-50/50 p-4" aria-labelledby="decision-weights-title">
            <fieldset>
            <legend id="decision-weights-title" className="field-label">Parámetros Generales</legend>
            <p className="text-sm leading-6 text-slate-600">Son porcentajes de prioridad para calcular el ranking final, no porcentajes de precisión ni montos en dinero. Los cinco criterios deben sumar <strong>100 %</strong>; para aumentar uno, reduzca primero otro y libere esos puntos.</p>
            <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {WEIGHT_KEYS.map((key) => (
                <div key={key} className="flex h-full flex-col rounded-xl border border-line bg-slate-50 p-3">
                  <div className="flex items-center gap-1"><label htmlFor={`weight-${key}`} className="font-semibold text-ink">{WEIGHT_LABELS[key]}</label><ParameterHelp label={WEIGHT_LABELS[key]} id={`weight-${key}-help`} align={key === 'privacy' || key === 'stability' ? 'end' : 'start'} description={WEIGHT_DESCRIPTIONS[key]} /></div>
                  <p className="mt-1 text-xs leading-4 text-slate-500">Asignado: {weightPoints(weights[key])} % · máximo disponible: {availableWeightPoints(weights, key)} %</p>
                  <div className="relative mt-2">
                    <input id={`weight-${key}`} ref={(node) => { weightInputs.current[key] = node; }} aria-describedby={`weight-${key}-help decision-weight-budget`} aria-label={`${WEIGHT_LABELS[key]}: porcentaje de prioridad`} className="field pr-8 font-mono" type="number" min="0" max={availableWeightPoints(weights, key)} step="1" value={weightPoints(weights[key])} disabled={configLocked} onChange={(event) => setWeights((current) => withWeightPoints(current, key, Number(event.target.value)))} />
                    <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-sm text-slate-500">%</span>
                  </div>
                </div>
              ))}
            </div>
            <p id="decision-weight-budget" role="status" className={'mt-3 rounded-lg border p-3 text-sm ' + (weightsComplete ? 'border-emerald-200 bg-emerald-50 text-emerald-800' : 'border-amber-300 bg-amber-50 text-amber-950')}>Total asignado: <strong>{assignedWeightPoints} %</strong>. {weightsComplete ? 'Distribución válida.' : assignedWeightPoints < 100 ? `Faltan ${100 - assignedWeightPoints} puntos por distribuir antes de ejecutar.` : `Reduzca ${assignedWeightPoints - 100} puntos antes de ejecutar.`}</p>
          </fieldset>
          </section>

          <section className="rounded-xl border border-line bg-slate-50/50 p-4" aria-labelledby="strategies-parameters-title">
            <fieldset>
            <legend id="strategies-parameters-title" className="field-label">Estrategias y parámetros iniciales</legend>
            <p className="text-sm leading-6 text-slate-600">Seleccione las estrategias y defina su configuración de partida. RUN conservará estos valores como baseline y probará variaciones válidas para encontrar un mejor ajuste sobre la misma muestra.</p>
            <div className="mt-4 grid gap-3 lg:grid-cols-2">
              {strategies.map((strategy, strategyIndex) => {
                const checked = selected.includes(strategy.id);
                const config = resolvedConfig(strategy);
                const hybrid = strategy.id.includes('hybrid');
                const execution = strategy.remote_context ? 'API' : 'CPU';
                const expanded = checked && expandedStrategyId === strategy.id;
                return (
                  <div key={strategy.id} className="flex h-full flex-col rounded-xl border border-line bg-slate-50 p-4">
                    <div className="flex items-start gap-3">
                      <input id={`${strategy.id}-enabled`} ref={(node) => { strategyInputs.current[strategy.id] = node; }} aria-label={`Seleccionar ${strategyLabel(strategy.id, strategy.label)}`} type="checkbox" className="mt-3 h-4 w-4 accent-[#c74634]" checked={checked} disabled={configLocked} onChange={(event) => toggleStrategy(strategy.id, event.target.checked)} />
                      <div className="flex min-w-0 flex-1 items-center gap-1">
                        <button type="button" aria-controls={`${strategy.id}-parameters`} aria-expanded={expanded} disabled={!checked} onClick={() => setExpandedStrategyId((current) => current === strategy.id ? null : strategy.id)} className="flex min-h-11 min-w-0 items-center gap-2 text-left font-semibold text-ink transition-colors hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40 disabled:cursor-not-allowed disabled:opacity-60">
                          <span className="min-w-0">{strategyLabel(strategy.id, strategy.label)}</span>
                          <svg aria-hidden="true" viewBox="0 0 16 16" className={'h-4 w-4 shrink-0 transition-transform ' + (expanded ? 'rotate-180' : '')}><path d="m4 6 4 4 4-4" fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" /></svg>
                        </button>
                        <ParameterHelp label={strategyLabel(strategy.id, strategy.label)} id={`${strategy.id}-description-help`} align={strategyIndex % 2 ? 'end' : 'start'} description={strategyExplanation(strategy.id, strategy.description)} />
                        <span className={'ml-auto shrink-0 rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold ' + (execution === 'API' ? 'border-emerald-300 bg-emerald-100 text-emerald-800' : 'border-blue-300 bg-blue-100 text-blue-800')}>{execution}</span>
                      </div>
                    </div>
                    {expanded ? <div id={`${strategy.id}-parameters`} role="region" aria-label={`Parámetros de ${strategyLabel(strategy.id, strategy.label)}`} className="ml-7 mt-2 grid gap-3 sm:grid-cols-2">
                      {!strategy.agentic ? <div><div className="flex items-center gap-1"><label htmlFor={`${strategy.id}-top-k`} className="field-label mb-0">Top-k</label><ParameterHelp label="Top-k" id={`${strategy.id}-top-k-help`} description="Cantidad máxima de documentos finales que cada estrategia entrega como evidencia por pregunta. Un valor mayor amplía la cobertura, pero también aumenta el contexto procesado y puede introducir evidencia menos relevante." /></div><input id={`${strategy.id}-top-k`} aria-describedby={`${strategy.id}-top-k-help`} className="field mt-2" type="number" min="1" max="50" value={config.top_k} disabled={configLocked} onChange={(event) => updateStrategyConfig(strategy, { top_k: Number(event.target.value) })} /></div> : null}
                      {hybrid ? <div><div className="flex items-center gap-1"><label htmlFor={`${strategy.id}-candidates`} className="field-label mb-0">Candidatos</label><ParameterHelp label="Candidatos" id={`${strategy.id}-candidates-help`} align="end" description="Resultados iniciales que una estrategia híbrida fusiona o reordena antes de elegir el Top-k. Debe ser igual o mayor que Top-k." /></div><input id={`${strategy.id}-candidates`} aria-describedby={`${strategy.id}-candidates-help`} className="field mt-2" type="number" min={config.top_k} max="200" value={config.candidate_k} disabled={configLocked} onChange={(event) => updateStrategyConfig(strategy, { candidate_k: Number(event.target.value) })} /></div> : null}
                      {strategy.agentic ? <div className="sm:col-span-2"><div className="grid gap-3 sm:grid-cols-3"><div><div className="flex items-center gap-1"><label htmlFor={`${strategy.id}-calls`} className="field-label mb-0">Llamadas</label><ParameterHelp label="Llamadas" id={`${strategy.id}-calls-help`} description="Número máximo de llamadas o herramientas que la estrategia agéntica puede realizar por consulta. Un límite mayor puede resolver casos complejos, pero eleva la latencia y el coste." /></div><input id={`${strategy.id}-calls`} aria-describedby={`${strategy.id}-calls-help`} className="field mt-2" type="number" min="1" max="100" value={config.agentic_max_tool_calls ?? 20} disabled={configLocked} onChange={(event) => updateStrategyConfig(strategy, { agentic_max_tool_calls: Number(event.target.value) })} /></div><div><div className="flex items-center gap-1"><label htmlFor={`${strategy.id}-timeout`} className="field-label mb-0">Timeout (s)</label><ParameterHelp label="Timeout (s)" id={`${strategy.id}-timeout-help`} align="end" description="Tiempo máximo permitido para una consulta agéntica, en segundos. Protege la experiencia y evita que una ejecución lenta consuma el presupuesto." /></div><input id={`${strategy.id}-timeout`} aria-describedby={`${strategy.id}-timeout-help`} className="field mt-2" type="number" min="1" max="600" value={config.agentic_timeout_seconds ?? 60} disabled={configLocked} onChange={(event) => updateStrategyConfig(strategy, { agentic_timeout_seconds: Number(event.target.value) })} /></div><div><div className="flex items-center gap-1"><label htmlFor={`${strategy.id}-tokens`} className="field-label mb-0">Tokens</label><ParameterHelp label="Tokens" id={`${strategy.id}-tokens-help`} align="end" description="Presupuesto máximo de tokens que el agente puede procesar por consulta. Un valor mayor permite razonamiento y contexto más amplios, a cambio de mayor coste y latencia." /></div><input id={`${strategy.id}-tokens`} aria-describedby={`${strategy.id}-tokens-help`} className="field mt-2" type="number" min="1000" max="1000000" step="1000" value={config.agentic_token_budget ?? 32000} disabled={configLocked} onChange={(event) => updateStrategyConfig(strategy, { agentic_token_budget: Number(event.target.value) })} /></div></div></div> : null}
                    </div> : null}
                  </div>
                );
              })}
            </div>
            {!providerSettingsQuery.isPending && !advisorAvailable ? <p role="alert" className="mt-4 rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-950">Seleccione en <Link className="font-semibold underline underline-offset-2" to="/settings">Settings</Link> un modelo del asesor que figure entre los modelos accesibles antes de ejecutar.</p> : null}
          </fieldset>
          </section>

          {createExperiment.error ? <p role="alert" className="text-sm text-red-700">{errorMessage(createExperiment.error)}</p> : null}
          <div className="flex flex-wrap justify-end gap-3 border-t border-line pt-4">
            <button type="submit" className="btn-primary" disabled={!project || !weightsComplete || runBusy || providerSettingsQuery.isPending || !advisorAvailable}>{createExperiment.isPending ? 'Preparando confirmación…' : 'RUN'}</button>
          </div>
          {buildIndex.error || indexFailure ? <p role="alert" className="text-sm text-red-700">{errorMessage(buildIndex.error ?? indexFailure)}</p> : null}
          {approveExperiment.error ? <p role="alert" className="text-sm text-red-700">{errorMessage(approveExperiment.error)}</p> : null}
        </form>
        </section>
      </div>
      <Modal
        open={runDialogOpen}
        onClose={closeRunDialog}
        title="RAG Optimizer"
        description={runDialogStep === 'context'
          ? 'Añada contexto para orientar las recomendaciones antes de congelar el plan.'
          : 'Aplique las recomendaciones seleccionadas e inicie la optimización.'}
        footer={<div className="flex w-full flex-col-reverse gap-3 sm:flex-row sm:justify-end">
          <button type="button" className="btn-quiet" disabled={discardExperiment.isPending || approveExperiment.isPending || createExperiment.isPending || analyzeUseCase.isPending} onClick={closeRunDialog}>Cancelar</button>
          {runDialogStep === 'plan' ? <button type="button" className="btn-secondary" disabled={discardExperiment.isPending || approveExperiment.isPending} onClick={returnToContext}>Volver</button> : null}
          {runDialogStep === 'context' ? <button type="button" className={'btn-primary ' + (analyzeUseCase.isPending ? 'w-11 px-0' : '')} aria-busy={analyzeUseCase.isPending} aria-label={analyzeUseCase.isPending ? 'Analizando contexto' : undefined} disabled={analyzeUseCase.isPending || createExperiment.isPending || discardExperiment.isPending} onClick={prepareAndReview}>{analyzeUseCase.isPending ? <span aria-hidden="true" className="h-5 w-5 animate-spin rounded-full border-2 border-white border-t-transparent motion-reduce:animate-none" /> : createExperiment.isPending ? 'Preparando plan…' : 'Aceptar'}</button> : null}
          {runDialogStep === 'plan' ? <button type="button" className="btn-primary" disabled={pendingExperiment ? !pendingExperiment.plan?.plan_hash || approveExperiment.isPending || discardExperiment.isPending : !reviewedWeightsComplete || createExperiment.isPending || discardExperiment.isPending} onClick={pendingExperiment ? approvePendingExperiment : createReviewedExperiment}>{pendingExperiment ? (approveExperiment.isPending ? 'Iniciando…' : 'Reintentar inicio') : createExperiment.isPending ? 'Preparando plan…' : 'Iniciar optimización'}</button> : null}
        </div>}
        size="xl"
      >
        <ol className="mb-5 grid grid-cols-2 gap-2 text-sm" aria-label="Fases de confirmación">
          <li className={'rounded-lg border p-3 font-semibold ' + (runDialogStep === 'context' ? 'border-[#c74634] bg-red-50 text-[#a93427]' : 'border-line bg-slate-50 text-slate-600')}>1. Caso de uso</li>
          <li className={'rounded-lg border p-3 font-semibold ' + (runDialogStep === 'plan' ? 'border-[#c74634] bg-red-50 text-[#a93427]' : 'border-line bg-slate-50 text-slate-600')}>2. Plan</li>
        </ol>
        {runDialogStep === 'context' ? <div className="space-y-4">
          <div className="relative mt-2">
            <textarea
              id="calibration-use-case"
              data-autofocus
              aria-label="Contexto de uso opcional"
              aria-describedby="calibration-use-case-count"
              className="field calibration-use-case min-h-56 resize-y pb-8"
              maxLength={4000}
              value={useCaseDescription}
              disabled={analyzeUseCase.isPending || createExperiment.isPending}
              onChange={(event) => {
                setUseCaseDescription(event.target.value);
                setUseCaseAnalysis(null);
                setAcceptedSuggestionIds([]);
                setReviewedWeightOverrides({});
              }}
              placeholder="Ej.: Asistente interno para soporte técnico; priorizamos precisión y respuestas menores a 3 segundos."
            />
            <span id="calibration-use-case-count" aria-live="polite" className="pointer-events-none absolute bottom-3 right-8 text-xs text-slate-500">{useCaseDescription.length} / 4.000</span>
          </div>
          {analyzeUseCase.error ? <p role="alert" className="text-sm text-red-700">{errorMessage(analyzeUseCase.error)}</p> : null}
        </div> : null}
        {runDialogStep === 'plan' && !pendingExperiment && useCaseAnalysis ? <>
        <section className="space-y-4 rounded-xl border border-line bg-slate-50 p-4" aria-labelledby="context-analysis-title">
          <div>
            <h3 id="context-analysis-title" className="font-semibold text-ink">Contexto preparado</h3>
            <p className="mt-2 text-sm leading-6 text-slate-700">{useCaseAnalysis.context.normalized_summary}</p>
            {useCaseAnalysis.context.objectives.length ? <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-slate-700">{useCaseAnalysis.context.objectives.map((objective) => <li key={objective}>{objective}</li>)}</ul> : null}
          </div>
          {useCaseAnalysis.context.suggestions.length ? <fieldset className="space-y-2">
            <legend className="field-label">Sugerencias opcionales</legend>
            <p className="text-sm leading-6 text-slate-700">Marque las sugerencias que desea aplicar al plan; las que deje sin marcar conservarán su valor actual. <strong>Cómo interpretar los pesos:</strong> usan la misma escala porcentual 0–100 de <strong>Parámetros Generales</strong> y la distribución final debe sumar 100 %. Una prioridad de 55 % o 90 % no equivale a ese porcentaje de precisión ni mejora por sí sola las respuestas: solo cambia la influencia de cada criterio. Puede ajustar los cinco valores debajo antes de continuar. <strong>Estabilidad</strong> prioriza ejecuciones completadas sin error y se mide como 1 menos la tasa de fallos.</p>
            {useCaseAnalysis.context.suggestions.map((suggestion) => <label key={suggestion.suggestion_id} className="flex items-start gap-3 rounded-lg border border-line bg-white p-3">
              <input type="checkbox" className="mt-1 h-4 w-4 accent-[#c74634]" checked={acceptedSuggestionIds.includes(suggestion.suggestion_id)} disabled={createExperiment.isPending} onChange={(event) => toggleSuggestion(suggestion, event.target.checked)} />
              <span className="min-w-0 text-sm leading-6 text-slate-700"><strong className="text-ink">{suggestion.field === 'max_p95_ms' ? 'Latencia p95 máxima' : WEIGHT_LABELS[suggestion.field.replace('weights.', '') as keyof CalibrationWeights]}</strong>: {suggestionValue(suggestion.field, suggestion.current_value)} → {suggestionValue(suggestion.field, suggestion.proposed_value)}. {suggestion.rationale}</span>
            </label>)}
            <div role="group" aria-labelledby="reviewed-weights-title" className="pt-2">
              <p id="reviewed-weights-title" className="text-xs font-semibold text-ink">Distribución final</p>
              <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-5">
                {WEIGHT_KEYS.map((key) => <label key={key} className="min-w-0">
                  <span className="mb-1 block text-xs text-slate-600">{WEIGHT_LABELS[key]}</span>
                  <span className="relative block">
                    <input aria-label={`${WEIGHT_LABELS[key]}: porcentaje final`} aria-describedby="reviewed-weight-budget" className="field px-2 pr-7 font-mono text-sm" type="number" min="0" max={Math.max(weightPoints(reviewedCalibration.weights[key]), availableWeightPoints(reviewedCalibration.weights, key))} step="1" value={weightPoints(reviewedCalibration.weights[key])} disabled={createExperiment.isPending} onChange={(event) => updateReviewedWeight(key, Number(event.target.value))} />
                    <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 right-2 flex items-center text-sm text-slate-500">%</span>
                  </span>
                </label>)}
              </div>
            </div>
          </fieldset> : <p className="text-sm text-slate-600">El contexto no requiere modificar pesos ni latencia p95.</p>}
        </section>
        {useCaseAnalysis.fallback ? <p role="alert" className="mt-3 rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm leading-6 text-amber-950"><strong>Revisión recomendada:</strong> El asesor no pudo generar recomendaciones verificables para este contexto. Para mantener la ejecución segura, se conservó el texto que ingresó y no se cambiaron los pesos ni la latencia automáticamente. Revíselo antes de continuar.</p> : null}
        {useCaseAnalysis.context.suggestions.length ? <p id="reviewed-weight-budget" role="status" className={'mt-3 rounded-lg border p-3 text-xs ' + (reviewedWeightsComplete ? 'border-emerald-200 bg-emerald-50 text-emerald-800' : 'border-amber-300 bg-amber-50 text-amber-950')}>Total de la distribución: <strong>{reviewedWeightPoints} %</strong>. {reviewedWeightsComplete ? 'Lista para aplicar.' : reviewedWeightPoints < 100 ? `Faltan ${100 - reviewedWeightPoints} puntos; ajuste los valores.` : `Sobran ${reviewedWeightPoints - 100} puntos; reduzca uno o más criterios.`}</p> : null}
        </> : null}
        {runDialogStep === 'plan' && pendingExperiment ? <p role="status" className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm leading-6 text-amber-950">El plan se preparó, pero no se pudo iniciar. Revise la conexión y reintente.</p> : null}
        {createExperiment.error ? <p role="alert" className="mt-3 text-sm text-red-700">{errorMessage(createExperiment.error)}</p> : null}
        {discardExperiment.error ? <p role="alert" className="mt-3 text-sm text-red-700">{errorMessage(discardExperiment.error)}</p> : null}
      </Modal>
      <Modal
        open={runBusy}
        onClose={() => undefined}
        title="RAG Optimizer"
        description={analyticsTransitioning
          ? 'Preparando Analytics con los resultados de la optimización.'
          : preparingIndexes
            ? 'Preparando los índices requeridos antes de ejecutar la optimización.'
            : calibrationActive
              ? 'Ejecutando baseline y exploración acotada.'
              : 'Preparando y confirmando el plan de optimización.'}
        size="lg"
        dismissible={false}
      >
        <section data-testid="calibration-loading-overlay" className="text-center" aria-busy="true">
          <span aria-hidden="true" className="mx-auto block h-12 w-12 animate-spin rounded-full border-4 border-[#c74634] border-t-transparent motion-reduce:animate-none" />
          <div className="mt-4" role="status" aria-live="polite" aria-atomic="true">
            <p className="font-semibold text-ink">Procesando optimización…</p>
            <p className="mt-1 text-sm text-slate-600">{loadingStageLabel}</p>
            <p className="mt-2 text-sm font-semibold text-ink">{loadingProgressPercent}% completado</p>
            {analyticsTransitioning ? <p className="mt-1 text-xs text-slate-600">Informe listo. Actualizando Analytics…</p> : preparingIndexes ? <p className="mt-1 text-xs text-slate-600">Aproximadamente {100 - indexProgressPercent}% restante{indexProgress?.total_steps ? ` · ${indexProgress.completed_steps ?? 0} de ${indexProgress.total_steps} índices preparados` : ''} · después se ejecutará la campaña.</p> : calibrationActive && activeTrialProgress ? <p className="mt-1 text-xs text-slate-600">Trial {activeTrialProgress.ordinal} de hasta {calibrationProgress?.total_trials ?? '—'} · pregunta {activeTrialProgress.completed_queries} de {activeTrialProgress.total_queries}</p> : calibrationActive && maxQueryEvaluations > 0 ? <p className="mt-1 text-xs text-slate-600">{completedQueryEvaluations} de hasta {maxQueryEvaluations} evaluaciones completadas.</p> : calibrationActive ? <p className="mt-1 text-xs text-slate-600">El servidor aún no informó el detalle de la estrategia activa.</p> : <p className="mt-1 text-xs text-slate-600">Esperando la confirmación del servidor…</p>}
          </div>
          <div className="mt-4 h-2 overflow-hidden rounded-full bg-slate-200" role="progressbar" aria-label={loadingProgressLabel} aria-valuemin={0} aria-valuemax={100} aria-valuenow={loadingProgressPercent} aria-valuetext={`${loadingProgressPercent}% completado`}>
            <div className="h-full rounded-full bg-[#c74634] transition-[width] duration-200 motion-reduce:transition-none" style={{ width: `${loadingProgressPercent}%` }} />
          </div>
          {calibrationActive && strategyProgress.length ? <ol data-testid="calibration-strategy-progress" className="mt-5 max-h-64 space-y-2 overflow-y-auto overscroll-contain rounded-xl border border-line bg-slate-50 p-2 text-left text-xs" aria-label="Progreso por estrategia">
            {strategyProgress.map((progressItem, index) => {
              const strategy = strategyMap.get(progressItem.strategy_id);
              const label = strategy ? strategyLabel(strategy.id, strategy.label) : progressItem.strategy_id;
              const current = progressItem.strategy_id === calibrationProgress?.active_strategy_id || (!calibrationProgress?.active_strategy_id && progressItem.status === 'running');
              const status = progressItem.status === 'completed'
                ? progressItem.is_final ? 'Completada' : 'Etapa completada'
                : progressItem.status === 'failed'
                  ? 'Fallida'
                  : progressItem.status === 'cancelled'
                    ? 'Cancelada'
                    : progressItem.status === 'running'
                      ? progressItem.latest_trial
                        ? `Procesando · ${progressItem.latest_trial.completed_queries} de ${progressItem.latest_trial.total_queries} preguntas`
                        : 'Procesando'
                      : 'Pendiente';
              const statusClassName = progressItem.status === 'failed' || progressItem.status === 'cancelled'
                ? 'text-red-700'
                : progressItem.status === 'completed'
                  ? 'text-emerald-700'
                  : progressItem.status === 'running'
                    ? 'font-semibold text-[#c74634]'
                    : 'text-slate-500';
              return <li key={progressItem.strategy_id} ref={current ? activeStrategyProgressItem : undefined} aria-current={current ? 'step' : undefined} data-status={progressItem.status} className={'rounded-lg border px-3 py-2 ' + (current ? 'border-[#c74634] bg-white shadow-sm' : 'border-transparent')}>
                <div className="flex flex-col gap-1 sm:flex-row sm:items-start sm:justify-between sm:gap-3">
                  <span className="min-w-0 font-medium leading-5 text-ink">{index + 1}. {label}</span>
                  <span className={'self-start leading-5 sm:shrink-0 sm:text-right ' + statusClassName}>{status}</span>
                </div>
                {progressItem.latest_trial?.error ? <p className="mt-1 text-[11px] leading-4 text-red-700">{progressItem.latest_trial.error}</p> : null}
              </li>;
            })}
          </ol> : calibrationActive ? <p className="mt-5 rounded-lg border border-line bg-slate-50 p-3 text-left text-xs leading-5 text-slate-600">Esta ejecución no incluye el detalle por estrategia. Se mantendrá el progreso general sin atribuir actividad a una estrategia concreta.</p> : null}
        </section>
      </Modal>
    </>
  );
}

export function CalibrationPage() {
  return <Navigate to="/home#calibration" replace />;
}
