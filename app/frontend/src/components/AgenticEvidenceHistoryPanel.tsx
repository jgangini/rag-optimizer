import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';

import { ragApi } from '../api';
import { strategyLabel } from '../ragPipelines';
import type { CalibrationResult, CalibrationRun, StrategyProfile } from '../types';

type Evidence = NonNullable<CalibrationResult['agentic_evidence']>[number];
type EvidenceRow = { run: CalibrationRun; evidence: Evidence };
type SortKey = 'run' | 'strategy' | 'query' | 'latency' | 'tokens' | 'calls' | 'context' | 'citations';

const COLUMNS: Array<{ key: SortKey; label: string }> = [
  { key: 'run', label: 'Ejecución' },
  { key: 'strategy', label: 'Estrategia' },
  { key: 'query', label: 'Consulta' },
  { key: 'latency', label: 'Latencia' },
  { key: 'tokens', label: 'Tokens' },
  { key: 'calls', label: 'Llamadas' },
  { key: 'context', label: 'Texto externo' },
  { key: 'citations', label: 'Citas' },
];

function runCode(run: CalibrationRun): string {
  return run.id.slice(-8);
}

function statusLabel(status: CalibrationRun['status']): string {
  return status === 'incomplete' ? 'Incompleta' : 'Completada';
}

function toolNames(trace: Array<Record<string, unknown>>): string[] {
  return [...new Set(trace.flatMap((entry) => [entry.tool, entry.name, entry.function_name])
    .filter((value): value is string => typeof value === 'string' && Boolean(value.trim())))];
}

function toolsFor(trace: Array<Record<string, unknown>>): string {
  const tools = toolNames(trace);
  return tools.length ? tools.join(', ') : 'Sin herramientas';
}

function ToolIcon({ tool }: { tool: string | null }) {
  if (tool === 'search_documents') return <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className="h-3 w-3 shrink-0 fill-none stroke-current" strokeWidth="2"><circle cx="11" cy="11" r="7" /><path d="m20 20-4-4" strokeLinecap="round" /></svg>;
  if (tool === 'read_document') return <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className="h-3 w-3 shrink-0 fill-none stroke-current" strokeWidth="2"><path d="M6 3h8l4 4v14H6z" strokeLinejoin="round" /><path d="M14 3v5h4M9 13h6M9 17h6" strokeLinecap="round" /></svg>;
  if (tool === 'list_documents') return <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className="h-3 w-3 shrink-0 fill-none stroke-current" strokeWidth="2"><path d="M9 6h11M9 12h11M9 18h11M4 6h.01M4 12h.01M4 18h.01" strokeLinecap="round" /></svg>;
  if (tool) return <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className="h-3 w-3 shrink-0 fill-none stroke-current" strokeWidth="2"><rect x="3" y="5" width="18" height="14" rx="2" /><path d="m8 9 3 3-3 3M14 15h2" strokeLinecap="round" strokeLinejoin="round" /></svg>;
  return <svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" className="h-3 w-3 shrink-0 fill-none stroke-current" strokeWidth="2"><circle cx="12" cy="12" r="9" /><path d="m8.5 8.5 7 7" strokeLinecap="round" /></svg>;
}

function ToolTags({ trace }: { trace: Array<Record<string, unknown>> }) {
  const tools = toolNames(trace);
  const items: Array<string | null> = tools.length ? tools : [null];
  return <div className="flex flex-wrap gap-1.5">{items.map((tool) => {
    const label = tool || 'Sin herramientas';
    const tone = tool === 'search_documents'
      ? 'border-blue-200 bg-blue-50 text-blue-800'
      : tool === 'read_document'
        ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
        : tool === 'list_documents'
          ? 'border-amber-200 bg-amber-50 text-amber-800'
          : tool
            ? 'border-violet-200 bg-violet-50 text-violet-800'
            : 'border-slate-200 bg-slate-100 text-slate-600';
    return <span key={label} className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold ${tone}`}><ToolIcon tool={tool} />{label}</span>;
  })}</div>;
}

function strategyId(evidence: Evidence): string {
  return evidence.strategy_id || 'agentic_search';
}

function sortValue(run: CalibrationRun, evidence: Evidence, key: SortKey, strategies: Map<string, StrategyProfile>): string | number {
  switch (key) {
    case 'run': return run.id;
    case 'strategy': return strategyLabel(strategyId(evidence), strategies.get(strategyId(evidence))?.label);
    case 'query': return evidence.query_id;
    case 'latency': return evidence.latency_ms;
    case 'tokens': return evidence.input_tokens + evidence.output_tokens;
    case 'calls': return evidence.remote_calls;
    case 'context': return evidence.external_context_chars;
    case 'citations': return evidence.citations.length;
  }
}

function EvidenceColumnGuide() {
  return <section className="mt-4 w-full border-t border-line pt-4" aria-labelledby="evidence-column-guide-title">
    <h4 id="evidence-column-guide-title" className="text-sm font-semibold text-ink">Cómo leer las columnas</h4>
    <dl className="mt-2 grid w-full gap-x-8 gap-y-3 text-xs leading-5 text-slate-600 md:grid-cols-2">
      <div className="space-y-2">
        <div><dt className="font-semibold text-ink">Ejecución, estrategia y consulta</dt><dd>Ubican la corrida, el método agéntico y la pregunta que generó el registro.</dd></div>
        <div><dt className="font-semibold text-ink">Texto externo y citas</dt><dd>Muestran los caracteres procesados externamente y las fuentes verificables vinculadas a la respuesta.</dd></div>
      </div>
      <div className="space-y-2">
        <div><dt className="font-semibold text-ink">Latencia, tokens y llamadas</dt><dd>Indican el tiempo de esta consulta en milisegundos, los tokens usados y las llamadas remotas realizadas.</dd></div>
        <div><dt className="font-semibold text-ink">Herramientas y respuesta</dt><dd>Enumeran las operaciones ejecutadas por el agente y el texto final que devolvió.</dd></div>
      </div>
    </dl>
  </section>;
}

export function AgenticEvidenceHistoryPanel() {
  const runsQuery = useQuery({ queryKey: ['calibration-history'], queryFn: ragApi.listCalibrationHistory });
  const strategiesQuery = useQuery({ queryKey: ['strategies'], queryFn: ragApi.listStrategies });
  const [runId, setRunId] = useState('');
  const [queryId, setQueryId] = useState('');
  const [search, setSearch] = useState('');
  const [sort, setSort] = useState<{ key: SortKey; direction: 'asc' | 'desc' }>({ key: 'query', direction: 'asc' });
  const runs = useMemo(() => (runsQuery.data ?? []).filter((run) => Boolean(run.result?.agentic_evidence?.length)), [runsQuery.data]);
  const strategyMap = useMemo(() => new Map((strategiesQuery.data ?? []).map((strategy) => [strategy.id, strategy])), [strategiesQuery.data]);

  useEffect(() => {
    setRunId((current) => current === '' || runs.some((run) => run.id === current) ? current : '');
  }, [runs]);

  const queryOptions = useMemo(() => [...new Set(runs
    .filter((run) => !runId || run.id === runId)
    .flatMap((run) => (run.result?.agentic_evidence ?? []).map((evidence) => evidence.query_id)))].sort((left, right) => left.localeCompare(right, 'es')), [runId, runs]);

  useEffect(() => {
    setQueryId((current) => current === '' || queryOptions.includes(current) ? current : '');
  }, [queryOptions]);

  const rows = useMemo<EvidenceRow[]>(() => {
    const term = search.trim().toLocaleLowerCase('es');
    return runs.flatMap((run) => (run.result?.agentic_evidence ?? []).map((evidence) => ({ run, evidence }))).filter(({ run, evidence }) => {
      if (runId && run.id !== runId) return false;
      if (queryId && evidence.query_id !== queryId) return false;
      if (!term) return true;
      const label = strategyLabel(strategyId(evidence), strategyMap.get(strategyId(evidence))?.label);
      return [evidence.query_id, label, evidence.answer, toolsFor(evidence.trace)].some((value) => value.toLocaleLowerCase('es').includes(term));
    }).sort((left, right) => {
      const leftValue = sortValue(left.run, left.evidence, sort.key, strategyMap);
      const rightValue = sortValue(right.run, right.evidence, sort.key, strategyMap);
      const comparison = typeof leftValue === 'string' && typeof rightValue === 'string'
        ? leftValue.localeCompare(rightValue, 'es')
        : Number(leftValue) - Number(rightValue);
      return sort.direction === 'asc' ? comparison : -comparison;
    });
  }, [queryId, runId, runs, search, sort, strategyMap]);

  const setSortKey = (key: SortKey) => {
    setSort((current) => {
      if (current.key === key) return { key, direction: current.direction === 'asc' ? 'desc' : 'asc' };
      return { key, direction: key === 'run' || key === 'strategy' || key === 'query' ? 'asc' : 'desc' };
    });
  };

  if (runsQuery.isPending || !runs.length) return null;

  return <section className="panel overflow-hidden" aria-labelledby="agentic-evidence-title">
    <div className="border-b border-line p-4">
      <h3 id="agentic-evidence-title" className="text-base font-semibold text-ink">Evidencia por pregunta</h3>
      <p className="mt-1 text-sm leading-6 text-slate-600">Revise las respuestas, citas y uso de herramientas de las estrategias agénticas. Este detalle complementa la matriz de evaluación.</p>
      <EvidenceColumnGuide />
      <div data-testid="agentic-evidence-filters" className="mt-4 flex flex-wrap gap-3">
        <label className="min-w-[16rem] flex-1">
          <span className="sr-only">Buscar en evidencia</span>
          <input aria-label="Buscar en evidencia" className="field min-h-10 text-sm" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Buscar código, estrategia o consulta…" />
        </label>
        <label className="w-full sm:w-72">
          <span className="sr-only">Filtrar evidencia por ejecución</span>
          <select aria-label="Filtrar evidencia por ejecución" className="field min-h-10 text-sm" value={runId} onChange={(event) => setRunId(event.target.value)}>
            <option value="">Todas las ejecuciones</option>
            {runs.map((run) => <option key={run.id} value={run.id}>{runCode(run)} · {run.corpus_name || run.project_id} · {statusLabel(run.status)}</option>)}
          </select>
        </label>
        <label className="w-full sm:w-56">
          <span className="sr-only">Filtrar evidencia por consulta</span>
          <select aria-label="Filtrar evidencia por consulta" className="field min-h-10 text-sm" value={queryId} onChange={(event) => setQueryId(event.target.value)}>
            <option value="">Todas las consultas</option>
            {queryOptions.map((query) => <option key={query} value={query}>{query}</option>)}
          </select>
        </label>
      </div>
    </div>
    <div className="analytics-table-scroll overflow-x-auto">
      <table className="w-full min-w-[1260px] text-left text-xs">
        <thead className="bg-slate-50 text-[10px] uppercase tracking-wide text-slate-600"><tr>{COLUMNS.map((column) => <th key={column.key} scope="col" aria-sort={sort.key === column.key ? (sort.direction === 'asc' ? 'ascending' : 'descending') : 'none'} className={`px-3 py-2${column.key === 'run' ? ' w-20 max-w-20' : column.key === 'strategy' ? ' min-w-[30rem] whitespace-nowrap' : ''}`}><button type="button" className="inline-flex items-center gap-1 whitespace-nowrap font-semibold hover:text-primary focus:outline-none focus:ring-2 focus:ring-red-200" onClick={() => setSortKey(column.key)}>{column.label}<span aria-hidden="true" className={sort.key === column.key ? 'text-primary' : 'text-slate-400'}>{sort.key === column.key ? sort.direction === 'asc' ? '↑' : '↓' : '↕'}</span></button></th>)}<th scope="col" className="min-w-[20rem] whitespace-nowrap px-3 py-2 font-semibold">Herramientas</th><th scope="col" className="min-w-[40rem] px-3 py-2 font-semibold">Respuesta</th></tr></thead>
        <tbody className="divide-y divide-line">{rows.map(({ run, evidence }) => {
          const id = strategyId(evidence);
          const label = strategyLabel(id, strategyMap.get(id)?.label);
          const answer = evidence.answer || 'Sin respuesta registrada';
          return <tr key={`${run.id}-${id}-${evidence.query_id}`} className="hover:bg-amber-50/60">
            <td className="w-20 max-w-20 whitespace-nowrap px-3 py-2 font-mono text-primary">{runCode(run)}<span className="block text-[10px] text-slate-500">{statusLabel(run.status)}</span></td>
            <td className="min-w-[30rem] whitespace-nowrap px-3 py-2 font-semibold text-ink" title={label}>{label}</td>
            <td className="whitespace-nowrap px-3 py-2 font-mono text-primary">{evidence.query_id}</td>
            <td className="whitespace-nowrap px-3 py-2 font-mono">{Math.round(evidence.latency_ms).toLocaleString('es-ES')} ms</td>
            <td className="whitespace-nowrap px-3 py-2 font-mono">{(evidence.input_tokens + evidence.output_tokens).toLocaleString('es-ES')}</td>
            <td className="whitespace-nowrap px-3 py-2 font-mono">{evidence.remote_calls.toLocaleString('es-ES')}</td>
            <td className="whitespace-nowrap px-3 py-2 font-mono">{evidence.external_context_chars.toLocaleString('es-ES')}</td>
            <td className="whitespace-nowrap px-3 py-2 font-mono">{evidence.citations.length.toLocaleString('es-ES')}</td>
            <td className="min-w-[20rem] px-3 py-2" title={toolsFor(evidence.trace)} aria-label={toolsFor(evidence.trace)}><ToolTags trace={evidence.trace} /></td>
            <td className="min-w-[40rem] px-3 py-2"><span className="block truncate" title={answer}>{answer}</span></td>
          </tr>;
        })}</tbody>
      </table>
      {!rows.length ? <p role="status" className="p-4 text-sm text-slate-600">No hay evidencia que coincida con el filtro.</p> : null}
    </div>
  </section>;
}
