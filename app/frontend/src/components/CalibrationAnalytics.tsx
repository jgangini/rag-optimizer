import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';

import { ragApi } from '../api';
import { strategyLabel } from '../ragPipelines';
import type { CalibrationRun, Project, StrategyMetrics, StrategyProfile } from '../types';

const RUN_COLORS = ['#1d4ed8', '#b45309', '#0f766e', '#9333ea', '#be123c', '#0369a1'];
const STRATEGY_COLORS = ['#1d4ed8', '#b45309', '#0f766e', '#9333ea', '#be123c', '#0369a1', '#4f46e5', '#15803d'];
const SHAPES = ['circle', 'square', 'diamond', 'triangle'] as const;

type MetricRow = {
  run: CalibrationRun;
  metric: StrategyMetrics;
  score: number | null;
  color: string;
  shape: (typeof SHAPES)[number];
};

function percentage(value: number | null | undefined): string {
  return value == null ? '—' : `${(value * 100).toFixed(1)}%`;
}

function milliseconds(value: number | null | undefined): string {
  return value == null ? '—' : `${Math.round(value).toLocaleString('es-ES')} ms`;
}

function formatDate(value: string): string {
  return new Intl.DateTimeFormat('es-ES', { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value));
}

function statusLabel(status: CalibrationRun['status']): string {
  return status === 'incomplete' ? 'Incompleta' : 'Completada';
}

function runLabel(run: CalibrationRun): string {
  return `${formatDate(run.updated_at)} · ${run.id.slice(-8)} · ${statusLabel(run.status)}`;
}

function metricsFor(run: CalibrationRun): StrategyMetrics[] {
  const byStrategy = new Map<string, StrategyMetrics>();
  for (const metric of [...(run.result?.metrics ?? []), ...(run.result?.agentic_metrics ?? [])]) {
    byStrategy.set(metric.strategy_id, metric);
  }
  return [...byStrategy.values()];
}

function quality(metric: StrategyMetrics): number {
  return metric.ndcg_at_10 ?? metric.recall_at_10 ?? metric.correctness ?? metric.completeness ?? 0;
}

function qualityLabel(metric: StrategyMetrics): string {
  if (metric.ndcg_at_10 != null) return 'NDCG@10';
  if (metric.recall_at_10 != null) return 'Recall@10';
  return 'Calidad';
}

function comparisonReasons(runs: CalibrationRun[]): string[] {
  if (runs.length < 2) return [];
  const baseline = runs[0].result;
  const fields: Array<[string, string | number | null | undefined, (run: CalibrationRun) => string | number | null | undefined]> = [
    ['la revisión del corpus', baseline?.benchmark?.corpus_revision ?? baseline?.corpus_revision, (run) => run.result?.benchmark?.corpus_revision ?? run.result?.corpus_revision],
    ['la muestra de preguntas', baseline?.benchmark?.query_ids_hash, (run) => run.result?.benchmark?.query_ids_hash],
    ['el modelo evaluador', baseline?.benchmark?.evaluation_model, (run) => run.result?.benchmark?.evaluation_model],
    ['la rúbrica', baseline?.benchmark?.rubric_version, (run) => run.result?.benchmark?.rubric_version],
    ['el tamaño de muestra', baseline?.sample_size, (run) => run.result?.sample_size],
  ];
  return fields
    .filter(([, baselineValue, value]) => runs.some((run) => value(run) !== baselineValue))
    .map(([label]) => `No coincide ${label}.`);
}

function marker(shape: MetricRow['shape'], x: number, y: number, color: string, key: string) {
  if (shape === 'square') return <rect key={key} x={x - 5} y={y - 5} width="10" height="10" rx="1" fill={color} stroke="white" strokeWidth="2" />;
  if (shape === 'diamond') return <path key={key} d={`M ${x} ${y - 6} L ${x + 6} ${y} L ${x} ${y + 6} L ${x - 6} ${y} Z`} fill={color} stroke="white" strokeWidth="2" />;
  if (shape === 'triangle') return <path key={key} d={`M ${x} ${y - 6} L ${x + 6} ${y + 5} L ${x - 6} ${y + 5} Z`} fill={color} stroke="white" strokeWidth="2" />;
  return <circle key={key} cx={x} cy={y} r="5" fill={color} stroke="white" strokeWidth="2" />;
}

function paretoFront(rows: MetricRow[]): MetricRow[] {
  return rows
    .filter((candidate) => !rows.some((other) => other !== candidate
      && quality(other.metric) >= quality(candidate.metric)
      && other.metric.latency_p95_ms <= candidate.metric.latency_p95_ms
      && (quality(other.metric) > quality(candidate.metric)
        || other.metric.latency_p95_ms < candidate.metric.latency_p95_ms)))
    .sort((left, right) => left.metric.latency_p95_ms - right.metric.latency_p95_ms);
}

function ScatterPlot({ rows, strategies }: { rows: MetricRow[]; strategies: Map<string, StrategyProfile> }) {
  const width = 760;
  const height = 300;
  const pad = 44;
  const maximumLatency = Math.max(...rows.map((row) => row.metric.latency_p95_ms), 1);
  const frontier = paretoFront(rows);
  return (
    <section className="panel overflow-hidden" aria-labelledby="analytics-scatter-title">
      <div className="border-b border-line p-4">
        <p className="eyebrow">Trade-off principal</p>
        <h3 id="analytics-scatter-title" className="mt-1 text-xl font-bold text-ink">Calidad frente a latencia p95</h3>
        <p className="mt-1 text-sm text-slate-600">Más a la derecha es mejor calidad; más arriba es menor latencia.</p>
      </div>
      <ul className="flex flex-wrap gap-x-4 gap-y-1 px-4 pt-3 text-xs text-slate-600" aria-label="Leyenda del grÃ¡fico">
        {rows.map((row) => <li key={`${row.run.id}-${row.metric.strategy_id}-scatter-legend`} className="flex items-center gap-2"><span className="inline-block h-3 w-3 rounded-full" style={{ backgroundColor: row.color }} aria-hidden="true" />{row.shape === 'circle' ? 'CÃ­rculo' : row.shape === 'square' ? 'Cuadrado' : row.shape === 'diamond' ? 'Rombo' : 'TriÃ¡ngulo'}: {runLabel(row.run)} Â· {strategyLabel(row.metric.strategy_id, strategies.get(row.metric.strategy_id)?.label)}</li>)}
      </ul>
      <div className="overflow-x-auto p-4">
        <svg role="img" aria-label="Gráfico de calidad frente a latencia" viewBox={`0 0 ${width} ${height}`} className="h-auto min-w-[620px] w-full">
          <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#94a3b8" />
          <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="#94a3b8" />
          {frontier.length > 1 ? <polyline points={frontier.map((row) => `${pad + quality(row.metric) * (width - pad * 2)},${pad + (row.metric.latency_p95_ms / maximumLatency) * (height - pad * 2)}`).join(' ')} fill="none" stroke="#475569" strokeDasharray="5 4" strokeWidth="2"><title>Frontera de Pareto: mejor equilibrio observado entre calidad y latencia.</title></polyline> : null}
          <text x={width / 2} y={height - 10} textAnchor="middle" className="fill-slate-600 text-[12px]">Calidad (NDCG@10, Recall@10 o corrección)</text>
          <text x="15" y={height / 2} textAnchor="middle" transform={`rotate(-90 15 ${height / 2})`} className="fill-slate-600 text-[12px]">Latencia p95</text>
          {rows.map((row) => {
            const x = pad + quality(row.metric) * (width - pad * 2);
            const y = pad + (row.metric.latency_p95_ms / maximumLatency) * (height - pad * 2);
            const label = `${runLabel(row.run)} · ${strategyLabel(row.metric.strategy_id, strategies.get(row.metric.strategy_id)?.label)} · ${qualityLabel(row.metric)} ${percentage(quality(row.metric))} · ${milliseconds(row.metric.latency_p95_ms)}`;
            return <g key={`${row.run.id}-${row.metric.strategy_id}`}><title>{label}</title>{marker(row.shape, x, y, row.color, `${row.run.id}-${row.metric.strategy_id}-marker`)}</g>;
          })}
        </svg>
      </div>
    </section>
  );
}

function QualityBars({ rows, strategies }: { rows: MetricRow[]; strategies: Map<string, StrategyProfile> }) {
  const width = 760;
  const rowHeight = 34;
  const height = Math.max(140, rows.length * rowHeight + 52);
  return (
    <section className="panel overflow-hidden" aria-labelledby="analytics-quality-title">
      <div className="border-b border-line p-4">
        <p className="eyebrow">Eficacia de recuperación</p>
        <h3 id="analytics-quality-title" className="mt-1 text-xl font-bold text-ink">Calidad por estrategia y ejecución</h3>
      </div>
      <div className="overflow-x-auto p-4">
        <svg role="img" aria-label="Barras comparativas de calidad" viewBox={`0 0 ${width} ${height}`} className="h-auto min-w-[620px] w-full">
          {rows.map((row, index) => {
            const value = Math.max(0, Math.min(1, quality(row.metric)));
            const y = 24 + index * rowHeight;
            const label = `${row.run.id.slice(-8)} · ${strategyLabel(row.metric.strategy_id, strategies.get(row.metric.strategy_id)?.label)}`;
            return <g key={`${row.run.id}-${row.metric.strategy_id}-bar`}><title>{`${label}: ${qualityLabel(row.metric)} ${percentage(value)}`}</title><text x="0" y={y + 12} className="fill-slate-700 text-[11px]">{label}</text><rect x="300" y={y} width="410" height="16" rx="4" fill="#e2e8f0" /><rect x="300" y={y} width={410 * value} height="16" rx="4" fill={row.color} /><text x="720" y={y + 12} className="fill-slate-700 text-[11px]">{percentage(value)}</text></g>;
          })}
        </svg>
      </div>
    </section>
  );
}

function downloadAnalytics(project: Project | undefined, runs: CalibrationRun[], rows: MetricRow[], comparable: boolean, reasons: string[]) {
  const payload = {
    version: 1,
    generated_at: new Date().toISOString(),
    corpus: project ? { id: project.id, name: project.name, corpus_revision: project.corpus_revision ?? null } : null,
    comparability: { comparable, reasons },
    runs,
    metrics: rows.map((row) => ({ run_id: row.run.id, status: row.run.status, score: row.score, metric: row.metric })),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  const corpusName = (project?.name ?? project?.id ?? 'corpus').replace(/[^a-z0-9_-]+/gi, '-').replace(/^-+|-+$/g, '');
  anchor.download = `analytics-${corpusName || 'corpus'}-${new Date().toISOString().slice(0, 10)}.json`;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL?.(url), 0);
}

export function CalibrationAnalytics({ corpusId }: { corpusId?: string }) {
  const projectsQuery = useQuery({ queryKey: ['projects'], queryFn: ragApi.listProjects });
  const strategiesQuery = useQuery({ queryKey: ['strategies'], queryFn: ragApi.listStrategies });
  const projects = projectsQuery.data ?? [];
  const strategies = strategiesQuery.data ?? [];
  const [projectId, setProjectId] = useState('');
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);
  const runsQuery = useQuery({
    queryKey: ['calibration-history', projectId],
    queryFn: () => ragApi.listCalibrations(projectId),
    enabled: Boolean(projectId),
  });
  const runs = runsQuery.data ?? [];
  const project = projects.find((item) => item.id === projectId);
  const strategyMap = useMemo(() => new Map(strategies.map((strategy) => [strategy.id, strategy])), [strategies]);

  useEffect(() => {
    if (corpusId && projects.some((project) => project.id === corpusId)) setProjectId(corpusId);
    else if (!projectId && projects[0]) setProjectId(projects[0].id);
  }, [corpusId, projectId, projects]);

  useEffect(() => {
    setSelectedRunIds((current) => {
      const valid = current.filter((id) => runs.some((run) => run.id === id));
      return valid.length || !runs.length ? valid : [runs[0].id];
    });
  }, [runs]);

  const selectedRuns = useMemo(() => runs.filter((run) => selectedRunIds.includes(run.id)), [runs, selectedRunIds]);
  const rows = useMemo<MetricRow[]>(() => {
    const strategyIds = [...new Set(selectedRuns.flatMap((run) => metricsFor(run).map((metric) => metric.strategy_id)))];
    return selectedRuns.flatMap((run, runIndex) => metricsFor(run).map((metric) => ({
      run,
      metric,
      score: run.result?.recommendation?.scores[metric.strategy_id] ?? null,
      color: selectedRuns.length === 1
        ? STRATEGY_COLORS[strategyIds.indexOf(metric.strategy_id) % STRATEGY_COLORS.length]
        : RUN_COLORS[runIndex % RUN_COLORS.length],
      shape: SHAPES[strategyIds.indexOf(metric.strategy_id) % SHAPES.length],
    })));
  }, [selectedRuns]);
  const reasons = useMemo(() => comparisonReasons(selectedRuns), [selectedRuns]);
  const comparable = reasons.length === 0;
  const recommendations = useMemo(() => selectedRuns.reduce<Record<string, number>>((totals, run) => {
    const strategyId = run.result?.recommendation?.recommended_strategy;
    if (strategyId) totals[strategyId] = (totals[strategyId] ?? 0) + 1;
    return totals;
  }, {}), [selectedRuns]);

  const toggleRun = (runId: string) => setSelectedRunIds((current) => current.includes(runId)
    ? current.filter((id) => id !== runId)
    : [...current, runId]);

  if (!projectId || runsQuery.isPending || !runs.length) return null;

  return (
    <section id="analytics" className="panel p-5 sm:p-6" aria-labelledby="analytics-title">
      <p className="eyebrow">Analytics de calibración</p>
      <div className="mt-1 flex flex-wrap items-center justify-between gap-3">
        <div><h2 id="analytics-title" className="text-2xl font-bold text-ink">Reportes para decidir la estrategia RAG</h2><p className="mt-2 max-w-3xl text-sm leading-6 text-slate-600">Compare únicamente calibraciones terminales sobre un mismo corpus. NDCG@10 y Recall@10 muestran la eficacia de recuperación; la latencia, coste proxy y exposición externa ayudan a elegir el equilibrio adecuado.</p></div>
        <button type="button" className="btn-quiet" disabled={!selectedRuns.length} onClick={() => downloadAnalytics(project, selectedRuns, rows, comparable, reasons)}>Descargar JSON</button>
      </div>

      <div className="mt-5 grid gap-3 lg:grid-cols-[minmax(0,0.8fr)_minmax(0,1.2fr)]">
        <label><span className="field-label">Corpus</span><select aria-label="Corpus para analytics" className="field" value={projectId} onChange={(event) => setProjectId(event.target.value)}>{projects.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
        <details className="relative min-w-0 [&:not([open])>fieldset]:hidden">
          <span className="field-label">Ejecuciones</span>
          <summary aria-label="Ejecuciones para comparar" className="field flex min-h-11 cursor-pointer list-none items-center justify-between gap-3 [&::-webkit-details-marker]:hidden">
            <span className="truncate">{selectedRuns.length ? `${selectedRuns.length} ejecuci${selectedRuns.length === 1 ? 'ón' : 'ones'} seleccionada${selectedRuns.length === 1 ? '' : 's'}` : 'Seleccione ejecuciones'}</span>
            <svg aria-hidden="true" viewBox="0 0 24 24" className="h-4 w-4 shrink-0 fill-none stroke-current" strokeWidth="2"><path d="m6 9 6 6 6-6" strokeLinecap="round" strokeLinejoin="round" /></svg>
          </summary>
          <fieldset className="absolute z-20 mt-2 max-h-72 w-full overflow-y-auto rounded-xl border border-line bg-white p-3 shadow-xl" aria-label="Ejecuciones terminales">
            <legend className="sr-only">Ejecuciones terminales</legend>
            {runs.map((run) => <label key={run.id} className="flex min-h-11 cursor-pointer items-center gap-3 rounded-lg px-2 hover:bg-slate-50"><input type="checkbox" checked={selectedRunIds.includes(run.id)} onChange={() => toggleRun(run.id)} /><span className="min-w-0 flex-1"><span className="block truncate font-medium text-ink">{runLabel(run)}</span><span className="block truncate text-xs text-slate-500">{run.result?.recommendation?.recommended_strategy ? `Recomendada: ${strategyLabel(run.result.recommendation.recommended_strategy, strategyMap.get(run.result.recommendation.recommended_strategy)?.label)}` : 'Sin recomendación definitiva'}</span></span></label>)}
          </fieldset>
        </details>
      </div>
      {selectedRuns.length ? <div className="mt-6 space-y-6" data-color-mode={selectedRuns.length === 1 ? 'strategy' : 'run'}>
        <section className={'rounded-xl border p-4 ' + (comparable ? 'border-emerald-200 bg-emerald-50' : 'border-amber-300 bg-amber-50')} role={comparable ? 'status' : 'alert'}><h3 className="font-bold text-ink">{comparable ? 'Comparación compatible' : 'Comparación direccional'}</h3><p className="mt-1 text-sm leading-6 text-slate-700">{comparable ? 'Las ejecuciones comparten revisión, muestra, modelo evaluador, rúbrica y tamaño de muestra.' : reasons.join(' ')}</p></section>

        <section className="grid gap-3 md:grid-cols-2 xl:grid-cols-3" aria-label="Resumen de decisión">{selectedRuns.map((run) => <article key={run.id} className="metric-card"><p className="text-xs font-semibold uppercase tracking-wide text-slate-500">{runLabel(run)}</p><p className="mt-2 font-bold text-ink">{run.result?.recommendation?.recommended_strategy ? strategyLabel(run.result.recommendation.recommended_strategy, strategyMap.get(run.result.recommendation.recommended_strategy)?.label) : 'Sin recomendación definitiva'}</p><p className="mt-1 text-sm text-slate-600">Alternativa: {run.result?.recommendation?.alternative_strategy ? strategyLabel(run.result.recommendation.alternative_strategy, strategyMap.get(run.result.recommendation.alternative_strategy)?.label) : '—'} · muestra {run.result?.sample_size ?? '—'}</p>{run.status === 'incomplete' ? <p className="mt-2 text-xs font-semibold text-amber-800">Resultado incompleto: no usar como ranking definitivo.</p> : null}</article>)}</section>

        {Object.keys(recommendations).length ? <section className="panel p-4"><p className="eyebrow">Consenso</p><h3 className="mt-1 text-xl font-bold text-ink">Estrategias recomendadas por ejecución</h3><div className="mt-3 flex flex-wrap gap-2">{Object.entries(recommendations).map(([strategyId, count]) => <span key={strategyId} className="rounded-lg border border-line bg-slate-50 px-3 py-2 text-sm"><strong>{strategyLabel(strategyId, strategyMap.get(strategyId)?.label)}</strong>: {count} recomendación{count === 1 ? '' : 'es'}</span>)}</div></section> : null}

        {rows.length ? <><ScatterPlot rows={rows} strategies={strategyMap} /><QualityBars rows={rows} strategies={strategyMap} /><section className="panel overflow-hidden" aria-labelledby="analytics-table-title"><div className="border-b border-line p-4"><p className="eyebrow">Matriz de evaluación</p><h3 id="analytics-table-title" className="mt-1 text-xl font-bold text-ink">Resultados completos por estrategia</h3><p className="mt-1 text-sm text-slate-600">La privacidad se aproxima por llamadas remotas y texto externo; el coste es un proxy reproducible, no facturación.</p></div><div className="overflow-x-auto"><table className="min-w-[1500px] w-full text-left text-sm"><thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-600"><tr><th className="px-4 py-3">Ejecución</th><th className="px-4 py-3">Estrategia</th><th className="px-4 py-3">Score</th><th className="px-4 py-3">Corrección</th><th className="px-4 py-3">Completitud</th><th className="px-4 py-3">Recall@10</th><th className="px-4 py-3">NDCG@10</th><th className="px-4 py-3">p50</th><th className="px-4 py-3">p95</th><th className="px-4 py-3">Fallos</th><th className="px-4 py-3">Estabilidad</th><th className="px-4 py-3">Coste proxy</th><th className="px-4 py-3">Llamadas</th><th className="px-4 py-3">Tokens</th><th className="px-4 py-3">Texto externo</th></tr></thead><tbody className="divide-y divide-line">{rows.map((row) => <tr key={`${row.run.id}-${row.metric.strategy_id}`} className="hover:bg-slate-50"><td className="px-4 py-3 font-mono text-xs">{row.run.id.slice(-8)}<br /><span className="font-sans text-slate-500">{statusLabel(row.run.status)}</span></td><td className="px-4 py-3 font-semibold text-ink"><span className="mr-2 inline-block h-3 w-3 rounded-full align-middle" style={{ backgroundColor: row.color }} aria-hidden="true" />{strategyLabel(row.metric.strategy_id, strategyMap.get(row.metric.strategy_id)?.label)}</td><td className="px-4 py-3 font-mono">{row.score?.toFixed(3) ?? '—'}</td><td className="px-4 py-3 font-mono">{percentage(row.metric.correctness)}</td><td className="px-4 py-3 font-mono">{percentage(row.metric.completeness)}</td><td className="px-4 py-3 font-mono">{percentage(row.metric.recall_at_10)}</td><td className="px-4 py-3 font-mono">{percentage(row.metric.ndcg_at_10)}</td><td className="px-4 py-3 font-mono">{milliseconds(row.metric.latency_p50_ms)}</td><td className="px-4 py-3 font-mono">{milliseconds(row.metric.latency_p95_ms)}</td><td className="px-4 py-3 font-mono">{percentage(row.metric.failure_rate)}</td><td className="px-4 py-3 font-mono">{percentage(row.metric.stability)}</td><td className="px-4 py-3 font-mono">{row.metric.cost_proxy?.toFixed(3) ?? '—'}</td><td className="px-4 py-3 font-mono">{row.metric.average_remote_calls?.toFixed(1) ?? '0.0'}</td><td className="px-4 py-3 font-mono">{Math.round(row.metric.average_tokens).toLocaleString('es-ES')}</td><td className="px-4 py-3 font-mono">{Math.round(row.metric.external_context_chars).toLocaleString('es-ES')}</td></tr>)}</tbody></table></div></section></> : <p role="status" className="rounded-xl border border-dashed border-line p-4 text-sm text-slate-600">Las ejecuciones seleccionadas no contienen métricas agregadas para comparar.</p>}

        <section className="panel p-4" aria-labelledby="analytics-reproducibility-title"><p className="eyebrow">Reproducibilidad</p><h3 id="analytics-reproducibility-title" className="mt-1 text-xl font-bold text-ink">Contrato de cada ejecución</h3><div className="mt-4 grid gap-3 lg:grid-cols-2">{selectedRuns.map((run) => <details key={`${run.id}-config`} className="rounded-lg border border-line bg-slate-50 p-3"><summary className="min-h-11 cursor-pointer font-semibold text-ink">{runLabel(run)}</summary><dl className="mt-3 grid gap-3 text-sm sm:grid-cols-2"><div><dt className="text-xs uppercase text-slate-500">Revisión</dt><dd className="break-all font-mono">{run.result?.benchmark?.corpus_revision ?? run.result?.corpus_revision ?? '—'}</dd></div><div><dt className="text-xs uppercase text-slate-500">Preguntas</dt><dd className="break-all font-mono">{run.result?.benchmark?.query_ids_hash ?? '—'}</dd></div><div><dt className="text-xs uppercase text-slate-500">Generación</dt><dd className="font-mono">{run.result?.benchmark?.generation_model ?? '—'}</dd></div><div><dt className="text-xs uppercase text-slate-500">Evaluador / rúbrica</dt><dd className="font-mono">{run.result?.benchmark?.evaluation_model ?? '—'} · {run.result?.benchmark?.rubric_version ?? '—'}</dd></div></dl><pre className="mt-3 max-h-44 overflow-auto rounded-md bg-slate-950 p-3 text-xs text-slate-100">{JSON.stringify(run.config, null, 2)}</pre></details>)}</div></section>
      </div> : null}
    </section>
  );
}
