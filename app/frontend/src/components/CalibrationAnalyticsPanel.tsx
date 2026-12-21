import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ragApi } from '../api';
import { savedWeightLabels, WEIGHT_KEYS, WEIGHT_LABELS } from '../calibrationWeights';
import { AgenticEvidenceHistoryPanel } from './AgenticEvidenceHistoryPanel';
import { comparisonMetrics, profiles, StrategyComparator } from './StrategyComparator';
import { Modal } from './Modal';
import { Toast, useToast } from './Toast';
import { reportStrategyLabel, strategyLabel } from '../ragPipelines';
import type { CalibrationExperiment, CalibrationRun, ExperimentReport, ExperimentTrialMetrics, Project, StrategyMetrics, StrategyProfile } from '../types';
const RUN_COLORS = ['#1d4ed8', '#b45309', '#0f766e', '#9333ea', '#be123c', '#0369a1'];
const STRATEGY_COLORS = ['#1d4ed8', '#b45309', '#0f766e', '#9333ea', '#be123c', '#0369a1', '#4f46e5', '#15803d', '#9d174d'];
const SHAPES = ['circle', 'square', 'diamond', 'triangle'] as const;
type Shape = (typeof SHAPES)[number];
type SortKey = 'run' | 'strategy' | 'score' | 'correctness' | 'completeness' | 'recall_at_10' | 'ndcg_at_10' | 'latency_p50_ms' | 'latency_p95_ms' | 'failure_rate' | 'stability' | 'cost_proxy' | 'average_remote_calls' | 'average_tokens' | 'external_context_chars';
type MetricRow = {
    run: CalibrationRun;
    metric: StrategyMetrics;
    meanQuality?: number;
    score: number | null;
    color: string;
    shape: Shape;
};
const EMPTY_RUNS: CalibrationRun[] = [];
const TABLE_COLUMNS: Array<{
    key: SortKey;
    label: string;
}> = [
    { key: 'run', label: 'Ejecución' },
    { key: 'strategy', label: 'Estrategia' },
    { key: 'score', label: 'Score' },
    { key: 'correctness', label: 'Corrección' },
    { key: 'completeness', label: 'Completitud' },
    { key: 'recall_at_10', label: 'Recall@10' },
    { key: 'ndcg_at_10', label: 'NDCG@10' },
    { key: 'latency_p50_ms', label: 'P50' },
    { key: 'latency_p95_ms', label: 'P95' },
    { key: 'failure_rate', label: 'Fallos' },
    { key: 'stability', label: 'Estabilidad' },
    { key: 'cost_proxy', label: 'Coste proxy' },
    { key: 'average_remote_calls', label: 'Llamadas' },
    { key: 'average_tokens', label: 'Tokens' },
    { key: 'external_context_chars', label: 'Texto externo' },
];
function percentage(value: number | null | undefined): string {
    return value == null ? '—' : `${(value * 100).toFixed(1)}%`;
}
function milliseconds(value: number | null | undefined): string {
    return value == null ? '—' : `${Math.round(value).toLocaleString('es-ES')} ms`;
}
function formatDate(value: string): string {
    return new Intl.DateTimeFormat('es-ES', { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value));
}
function runCode(run: CalibrationRun): string {
    return run.id.slice(-8);
}
function corpusName(run: CalibrationRun): string {
    return run.corpus_name || run.project_id;
}
function statusLabel(status: CalibrationRun['status']): string {
    return status === 'incomplete' ? 'Incompleta' : 'Completada';
}
function compactStrategyLabel(strategyId: string, strategies: Map<string, StrategyProfile>): string {
    return strategyLabel(strategyId, strategies.get(strategyId)?.label);
}
function tooltipStrategyLines(label: string, maxCharacters = 34): string[] {
    const lines: string[] = [];
    let line = '';
    for (const word of label.split(/\s+/)) {
        const candidate = line ? `${line} ${word}` : word;
        if (candidate.length <= maxCharacters || !line) {
            line = candidate;
            continue;
        }
        lines.push(line);
        line = word;
    }
    if (line) lines.push(line);
    if (lines.length <= 2) return lines;
    return [lines[0], `${lines.slice(1).join(' ').slice(0, maxCharacters - 1)}…`];
}
function ScatterTooltip({ row, strategies, x, y, lines }: {
    row: MetricRow;
    strategies: Map<string, StrategyProfile>;
    x: number;
    y: number;
    lines: string[];
}) {
    const width = 224;
    const dividerOffset = 16 + lines.length * 9;
    const tableY = y + dividerOffset + 10;
    const rows = [
        ['Calidad', `${qualityLabel(row.metric)} ${percentage(quality(row.metric))}`],
        ['Latencia', milliseconds(row.metric.latency_p95_ms)],
        ['Fallos', percentage(row.metric.failure_rate)],
        ['Score', row.score?.toFixed(3) ?? '—'],
    ];
    return <g pointerEvents="none" aria-hidden="true">
        <rect x={x} y={y} width={width} height={dividerOffset + 48} rx="8" fill="#ffffff" stroke="#cbd5e1" filter="url(#analytics-tooltip-shadow)"/>
        <text x={x + 10} y={y + 10} fontSize="6.5" fill="#64748b" fontFamily="monospace">{runCode(row.run)}</text>
        <text x={x + 10} y={y + 20} fontSize="7.5" fill="#0f172a" fontWeight="600">{lines.map((line, index) => <tspan key={line} x={x + 10} dy={index ? 9 : 0}>{line}</tspan>)}</text>
        <line x1={x + 10} x2={x + width - 10} y1={y + dividerOffset} y2={y + dividerOffset} stroke="#e2e8f0"/>
        {rows.map(([label, value], index) => <g key={label}><text x={x + 10} y={tableY + index * 9} fontSize="6.5" fill="#64748b">{label}</text><text x={x + width - 10} y={tableY + index * 9} textAnchor="end" fontSize="6.5" fill="#334155" fontFamily="monospace">{value}</text></g>)}
    </g>;
}
function ScatterLegend({ rows, strategies, activeKey, onActivate, onClear }: {
    rows: MetricRow[];
    strategies: Map<string, StrategyProfile>;
    activeKey: string | null;
    onActivate: (key: string) => void;
    onClear: (key: string) => void;
}) {
    return <ol className="grid gap-x-3 gap-y-1 border-b border-line px-4 py-3 text-[11px] leading-4 md:grid-cols-2 xl:grid-cols-3" aria-label="Leyenda del gráfico">
        {rows.map((row) => {
            const key = rowKey(row);
            const active = key === activeKey;
            const label = `${runCode(row.run)} · ${strategyLabel(row.metric.strategy_id, strategies.get(row.metric.strategy_id)?.label)}`;
            return <li key={`${key}-legend`}><button type="button" aria-label={`Mostrar detalle de ${label}`} className={`flex w-full min-w-0 items-center gap-2 rounded px-1.5 py-1 text-left transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-amber-500 ${active ? 'bg-amber-100 text-amber-950' : 'text-slate-700 hover:bg-amber-50'}`} onPointerEnter={() => onActivate(key)} onPointerLeave={() => onClear(key)} onFocus={() => onActivate(key)} onBlur={() => onClear(key)} onClick={() => onActivate(key)}><ShapeIcon shape={row.shape} color={row.color} className="h-3 w-3 shrink-0"/><span className="min-w-0 truncate"><span className="font-mono font-semibold text-primary">{runCode(row.run)}</span><span className="text-slate-400"> · </span>{strategyLabel(row.metric.strategy_id, strategies.get(row.metric.strategy_id)?.label)}</span></button></li>;
        })}
    </ol>;
}
function metricsFor(run: CalibrationRun): StrategyMetrics[] {
    const byStrategy = new Map<string, StrategyMetrics>();
    for (const metric of [...(run.result?.metrics ?? []), ...(run.result?.agentic_metrics ?? [])]) {
        byStrategy.set(metric.strategy_id, metric);
    }
    return [...byStrategy.values()];
}
// Same component weights and missing-reference rule as calibration.quality_score.
function aggregateQuality(metric: StrategyMetrics): number | null {
    const components = [metric.correctness, metric.completeness, metric.recall_at_10, metric.ndcg_at_10];
    const weights = [4, 3, 2, 1];
    let sum = 0, total = 0;
    components.forEach((value, index) => {
        if (value == null || !Number.isFinite(value)) return;
        sum += value * weights[index];
        total += weights[index];
    });
    return total ? sum / total : null;
}
function quality(metric: StrategyMetrics): number {
    return aggregateQuality(metric) ?? 0;
}
function qualityLabel(_metric: StrategyMetrics): string {
    return 'Compuesta';
}
function rowKey(row: MetricRow): string {
    return `${row.run.id}-${row.metric.strategy_id}`;
}
function ShapeIcon({ shape, color, className = 'h-4 w-4' }: {
    shape: Shape;
    color: string;
    className?: string;
}) {
    const common = { fill: color, stroke: '#ffffff', strokeWidth: 1.5 };
    return <svg aria-hidden="true" viewBox="0 0 20 20" className={className}>{shape === 'square' ? <rect x="4" y="4" width="12" height="12" rx="1" {...common}/> : null}{shape === 'diamond' ? <path d="M10 3 L17 10 L10 17 L3 10 Z" {...common}/> : null}{shape === 'triangle' ? <path d="M10 3 L17 16 L3 16 Z" {...common}/> : null}{shape === 'circle' ? <circle cx="10" cy="10" r="6" {...common}/> : null}</svg>;
}
function marker(shape: Shape, x: number, y: number, color: string) {
    const common = { fill: color, stroke: '#ffffff', strokeWidth: 2 };
    if (shape === 'square')
        return <rect x={x - 5} y={y - 5} width="10" height="10" rx="1" {...common}/>;
    if (shape === 'diamond')
        return <path d={`M ${x} ${y - 6} L ${x + 6} ${y} L ${x} ${y + 6} L ${x - 6} ${y} Z`} {...common}/>;
    if (shape === 'triangle')
        return <path d={`M ${x} ${y - 6} L ${x + 6} ${y + 5} L ${x - 6} ${y + 5} Z`} {...common}/>;
    return <circle cx={x} cy={y} r="5" {...common}/>;
}
function paretoFront(rows: MetricRow[]): MetricRow[] {
    return rows.filter((candidate) => !rows.some((other) => other !== candidate && quality(other.metric) >= quality(candidate.metric) && other.metric.latency_p95_ms <= candidate.metric.latency_p95_ms && (quality(other.metric) > quality(candidate.metric) || other.metric.latency_p95_ms < candidate.metric.latency_p95_ms))).sort((left, right) => left.metric.latency_p95_ms - right.metric.latency_p95_ms);
}
function comparisonReasons(runs: CalibrationRun[]): string[] {
    if (runs.length < 2)
        return [];
    const baseline = runs[0].result;
    const fields: Array<[
        string,
        string | number | null | undefined,
        (run: CalibrationRun) => string | number | null | undefined
    ]> = [
        ['corpus', corpusName(runs[0]), (run) => corpusName(run)],
        ['revisión del corpus', baseline?.benchmark?.corpus_revision ?? baseline?.corpus_revision, (run) => run.result?.benchmark?.corpus_revision ?? run.result?.corpus_revision],
        ['muestra de preguntas', baseline?.benchmark?.query_ids_hash, (run) => run.result?.benchmark?.query_ids_hash],
        ['modelo evaluador', baseline?.benchmark?.evaluation_model, (run) => run.result?.benchmark?.evaluation_model],
        ['rúbrica', baseline?.benchmark?.rubric_version, (run) => run.result?.benchmark?.rubric_version],
        ['tamaño de muestra', baseline?.sample_size, (run) => run.result?.sample_size],
    ];
    return fields.filter(([, baselineValue, value]) => runs.some((run) => value(run) !== baselineValue)).map(([label]) => `No coincide ${label}.`);
}
function Highlight({ value, query }: {
    value: string;
    query: string;
}) {
    const normalizedQuery = query.trim().toLocaleLowerCase('es');
    const index = normalizedQuery ? value.toLocaleLowerCase('es').indexOf(normalizedQuery) : -1;
    if (index < 0)
        return <>{value}</>;
    return <>{value.slice(0, index)}<mark className="rounded bg-amber-200 px-0.5 text-inherit">{value.slice(index, index + normalizedQuery.length)}</mark>{value.slice(index + normalizedQuery.length)}</>;
}
function LegacyScatterPlot({ rows, strategies }: {
    rows: MetricRow[];
    strategies: Map<string, StrategyProfile>;
}) {
    const [activeKey, setActiveKey] = useState<string | null>(null);
    const width = 820;
    const height = 390;
    const pad = { top: 30, right: 32, bottom: 62, left: 72 };
    const plotWidth = width - pad.left - pad.right;
    const plotHeight = height - pad.top - pad.bottom;
    const rawMinLatency = Math.min(...rows.map((row) => row.metric.latency_p95_ms));
    const rawMaxLatency = Math.max(...rows.map((row) => row.metric.latency_p95_ms));
    const latencyPadding = Math.max((rawMaxLatency - rawMinLatency) * 0.1, 1);
    const minLatency = Math.max(0, rawMinLatency - latencyPadding);
    const maxLatency = rawMaxLatency + latencyPadding;
    const x = (value: number) => pad.left + Math.max(0, Math.min(1, value)) * plotWidth;
    const y = (value: number) => pad.top + ((value - minLatency) / Math.max(1, maxLatency - minLatency)) * plotHeight;
    const xTicks = [0, 0.25, 0.5, 0.75, 1];
    const yTicks = [0, 0.25, 0.5, 0.75, 1];
    const frontier = paretoFront(rows);
    const activeRow = rows.find((row) => rowKey(row) === activeKey) ?? null;
    const activeX = activeRow ? x(quality(activeRow.metric)) : 0;
    const activeY = activeRow ? y(activeRow.metric.latency_p95_ms) : 0;
    const tooltipWidth = 258;
    const tooltipX = Math.max(pad.left + 8, Math.min(width - pad.right - tooltipWidth, activeX > width * 0.62 ? activeX - tooltipWidth - 14 : activeX + 14));
    const tooltipY = Math.max(pad.top + 8, activeY - 88);
    return <section className="panel overflow-hidden" aria-labelledby="analytics-scatter-title"><div className="border-b border-line p-4"><p className="eyebrow">Trade-off principal</p><h3 id="analytics-scatter-title" className="mt-1 text-xl font-bold text-ink">Calidad frente a latencia p95</h3><p className="mt-1 text-sm text-slate-600">La calidad aumenta hacia la derecha; una latencia p95 menor queda más arriba. Seleccione o enfoque un punto para ver su detalle.</p></div><ol className="grid gap-2 border-b border-line px-4 py-3 text-xs text-slate-700 sm:grid-cols-2 xl:grid-cols-3" aria-label="Leyenda del gráfico">{rows.map((row) => <li key={`${rowKey(row)}-legend`} className="flex min-w-0 items-center gap-2"><ShapeIcon shape={row.shape} color={row.color}/><span className="min-w-0 truncate"><span className="font-mono font-semibold text-primary">{runCode(row.run)}</span><span className="text-slate-500"> · </span>{strategyLabel(row.metric.strategy_id, strategies.get(row.metric.strategy_id)?.label)}</span></li>)}</ol><div className="overflow-x-auto p-4"><svg role="img" aria-label="Gráfico de calidad frente a latencia" viewBox={`0 0 ${width} ${height}`} className="h-auto min-w-[680px] w-full"><rect x={pad.left} y={pad.top} width={plotWidth} height={plotHeight} fill="#f8fafc"/>{xTicks.map((tick) => <g key={`x-${tick}`}><line x1={x(tick)} x2={x(tick)} y1={pad.top} y2={height - pad.bottom} stroke="#cbd5e1" strokeDasharray="3 5"/><text x={x(tick)} y={height - pad.bottom + 20} textAnchor="middle" className="fill-slate-600 text-[11px]">{Math.round(tick * 100)}%</text></g>)}{yTicks.map((tick) => { const value = minLatency + tick * (maxLatency - minLatency); return <g key={`y-${tick}`}><line x1={pad.left} x2={width - pad.right} y1={y(value)} y2={y(value)} stroke="#cbd5e1" strokeDasharray="3 5"/><text x={pad.left - 10} y={y(value) + 4} textAnchor="end" className="fill-slate-600 text-[11px]">{Math.round(value).toLocaleString('es-ES')} ms</text></g>; })}<line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} stroke="#475569" strokeWidth="1.5"/><line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} stroke="#475569" strokeWidth="1.5"/>{frontier.length > 1 ? <polyline points={frontier.map((row) => `${x(quality(row.metric))},${y(row.metric.latency_p95_ms)}`).join(' ')} fill="none" stroke="#475569" strokeDasharray="6 5" strokeWidth="2"><title>Frontera de Pareto: mejor equilibrio observado entre calidad y latencia.</title></polyline> : null}<text x={width / 2} y={height - 12} textAnchor="middle" className="fill-slate-700 text-[12px]">Calidad de recuperación</text><text x="18" y={height / 2} textAnchor="middle" transform={`rotate(-90 18 ${height / 2})`} className="fill-slate-700 text-[12px]">Latencia p95 (ms)</text>{rows.map((row) => { const key = rowKey(row); const selected = key === activeKey; const label = `${runCode(row.run)} · ${strategyLabel(row.metric.strategy_id, strategies.get(row.metric.strategy_id)?.label)} · ${qualityLabel(row.metric)} ${percentage(quality(row.metric))} · p95 ${milliseconds(row.metric.latency_p95_ms)}`; return <g key={key} role="button" tabIndex={0} aria-label={label} className="cursor-pointer" onPointerEnter={() => setActiveKey(key)} onPointerLeave={() => setActiveKey(null)} onFocus={() => setActiveKey(key)} onBlur={() => setActiveKey(null)} onClick={() => setActiveKey(key)} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        setActiveKey(key);
    } }}><g style={{ transformBox: 'fill-box', transformOrigin: 'center', transform: selected ? 'scale(1.45)' : 'scale(1)', transition: 'transform 180ms cubic-bezier(0.16, 1, 0.3, 1)', willChange: 'transform' }}>{marker(row.shape, x(quality(row.metric)), y(row.metric.latency_p95_ms), row.color)}</g></g>; })}{activeRow ? <g pointerEvents="none" aria-hidden="true"><rect x={tooltipX} y={tooltipY} width={tooltipWidth} height="78" rx="8" fill="#0f172a" opacity="0.96"/><text x={tooltipX + 12} y={tooltipY + 20} className="fill-white text-[11px] font-semibold"><tspan x={tooltipX + 12}>{runCode(activeRow.run)} · {compactStrategyLabel(activeRow.metric.strategy_id, strategies)}</tspan><tspan x={tooltipX + 12} dy="18">{qualityLabel(activeRow.metric)} {percentage(quality(activeRow.metric))} · p95 {milliseconds(activeRow.metric.latency_p95_ms)}</tspan><tspan x={tooltipX + 12} dy="18">Score {activeRow.score?.toFixed(3) ?? '—'} · Fallos {percentage(activeRow.metric.failure_rate)}</tspan></text></g> : null}</svg></div></section>;
}
function LegacyQualityBars({ rows, strategies }: {
    rows: MetricRow[];
    strategies: Map<string, StrategyProfile>;
}) {
    const width = 820;
    const labelWidth = 290;
    const rowHeight = 31;
    const height = Math.max(142, rows.length * rowHeight + 52);
    return <section className="panel overflow-hidden" aria-labelledby="analytics-quality-title"><div className="border-b border-line p-4"><p className="eyebrow">Eficacia de recuperación</p><h3 id="analytics-quality-title" className="mt-1 text-xl font-bold text-ink">Calidad por estrategia y ejecución</h3></div><div className="overflow-x-auto p-4"><svg role="img" aria-label="Barras comparativas de calidad" viewBox={`0 0 ${width} ${height}`} className="h-auto min-w-[680px] w-full">{rows.map((row, index) => { const value = Math.max(0, Math.min(1, quality(row.metric))); const y = 22 + index * rowHeight; return <g key={`${rowKey(row)}-bar`}><title>{`${runCode(row.run)} · ${strategyLabel(row.metric.strategy_id, strategies.get(row.metric.strategy_id)?.label)}: ${qualityLabel(row.metric)} ${percentage(value)}`}</title>{marker(row.shape, 10, y + 7.5, row.color)}<text x="22" y={y + 12} className="fill-[#c74634] text-[9px] font-mono font-semibold">{runCode(row.run)}</text><text x="82" y={y + 12} className="fill-slate-700 text-[9px]">{compactStrategyLabel(row.metric.strategy_id, strategies)}</text><rect x={labelWidth} y={y} width="455" height="15" rx="4" fill="#e2e8f0"/><rect x={labelWidth} y={y} width={455 * value} height="15" rx="4" fill={row.color}/><text x="760" y={y + 12} textAnchor="end" className="fill-slate-700 text-[10px] font-mono">{percentage(value)}</text></g>; })}</svg></div></section>;
}
function ScatterPlot({ rows, strategies, idPrefix = 'analytics' }: {
    rows: MetricRow[];
    strategies: Map<string, StrategyProfile>;
    idPrefix?: string;
}) {
    const [activeKey, setActiveKey] = useState<string | null>(null);
    const width = 820;
    const height = 340;
    const pad = { top: 24, right: 28, bottom: 54, left: 94 };
    const plotWidth = width - pad.left - pad.right;
    const plotHeight = height - pad.top - pad.bottom;
    const rawMinLatency = Math.min(...rows.map((row) => row.metric.latency_p95_ms));
    const rawMaxLatency = Math.max(...rows.map((row) => row.metric.latency_p95_ms));
    const latencyPadding = Math.max((rawMaxLatency - rawMinLatency) * 0.1, 1);
    const minLatency = Math.max(0, rawMinLatency - latencyPadding);
    const maxLatency = rawMaxLatency + latencyPadding;
    const x = (value: number) => pad.left + Math.max(0, Math.min(1, value)) * plotWidth;
    const y = (value: number) => pad.top + ((value - minLatency) / Math.max(1, maxLatency - minLatency)) * plotHeight;
    const ticks = [0, 0.25, 0.5, 0.75, 1];
    const frontier = paretoFront(rows);
    const activeRow = rows.find((row) => rowKey(row) === activeKey) ?? null;
    const activeX = activeRow ? x(quality(activeRow.metric)) : 0;
    const activeY = activeRow ? y(activeRow.metric.latency_p95_ms) : 0;
    const tooltipWidth = 224;
    const activeStrategyLines = activeRow ? tooltipStrategyLines(compactStrategyLabel(activeRow.metric.strategy_id, strategies)) : [];
    const tooltipHeight = 16 + activeStrategyLines.length * 9 + 48;
    const tooltipX = Math.max(pad.left + 8, Math.min(width - pad.right - tooltipWidth, activeX > width * 0.6 ? activeX - tooltipWidth - 12 : activeX + 12));
    const tooltipY = Math.max(pad.top + 8, Math.min(height - pad.bottom - tooltipHeight - 8, activeY - tooltipHeight - 10));
    const titleId = `${idPrefix}-scatter-title`;
    return <section className="panel overflow-hidden" aria-labelledby={titleId}>
        <div className="border-b border-line p-4">
            <h3 id={titleId} className="text-xl font-bold text-ink">Calidad frente a latencia p95</h3>
            <p className="mt-1 text-sm leading-6 text-slate-600">Cada punto representa una estrategia en una ejecución. La calidad compuesta aumenta hacia la derecha y la latencia p95 disminuye hacia arriba.</p>
            <p className="mt-1 text-sm leading-6 text-slate-600">La línea discontinua marca la frontera de Pareto. Seleccione una estrategia para ver sus métricas.</p>
        </div>
        <ScatterLegend rows={rows} strategies={strategies} activeKey={activeKey} onActivate={(key) => setActiveKey(key)} onClear={(key) => setActiveKey((current) => current === key ? null : current)}/>
        <div className="overflow-x-auto p-4"><svg role="img" aria-label="Gráfico de calidad frente a latencia" viewBox={`0 0 ${width} ${height}`} className="h-auto min-w-[680px] w-full"><defs><filter id="analytics-tooltip-shadow" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="2" stdDeviation="2" floodColor="#0f172a" floodOpacity="0.14"/></filter></defs><rect x={pad.left} y={pad.top} width={plotWidth} height={plotHeight} fill="#f8fafc"/>{ticks.map((tick) => <g key={`x-${tick}`}><line x1={x(tick)} x2={x(tick)} y1={pad.top} y2={height - pad.bottom} stroke="#e2e8f0" strokeDasharray="3 5"/><text x={x(tick)} y={height - pad.bottom + 17} textAnchor="middle" fontSize="9" fill="#64748b">{Math.round(tick * 100)}%</text></g>)}{ticks.map((tick) => { const value = minLatency + tick * (maxLatency - minLatency); return <g key={`y-${tick}`}><line x1={pad.left} x2={width - pad.right} y1={y(value)} y2={y(value)} stroke="#e2e8f0" strokeDasharray="3 5"/><text x={pad.left - 12} y={y(value) + 3} textAnchor="end" fontSize="9" fill="#64748b">{Math.round(value).toLocaleString('es-ES')} ms</text></g>; })}<line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} stroke="#64748b" strokeWidth="1.25"/><line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} stroke="#64748b" strokeWidth="1.25"/>{frontier.length > 1 ? <polyline points={frontier.map((row) => `${x(quality(row.metric))},${y(row.metric.latency_p95_ms)}`).join(' ')} fill="none" stroke="#64748b" strokeDasharray="5 4" strokeWidth="1.5"><title>Frontera de Pareto: mejor equilibrio observado entre calidad y latencia.</title></polyline> : null}<text x={width / 2} y={height - 10} textAnchor="middle" fontSize="10" fill="#64748b">Calidad de recuperación</text><text x="16" y={height / 2} textAnchor="middle" transform={`rotate(-90 16 ${height / 2})`} fontSize="10" fill="#64748b">Latencia p95 (ms)</text>{rows.map((row) => { const key = rowKey(row); const selected = key === activeKey; const label = `${runCode(row.run)} · ${strategyLabel(row.metric.strategy_id, strategies.get(row.metric.strategy_id)?.label)} · ${qualityLabel(row.metric)} ${percentage(quality(row.metric))} · p95 ${milliseconds(row.metric.latency_p95_ms)}`; return <g key={key} role="button" tabIndex={0} aria-label={label} className="cursor-pointer" onPointerEnter={() => setActiveKey(key)} onPointerLeave={() => setActiveKey(null)} onFocus={() => setActiveKey(key)} onBlur={() => setActiveKey(null)} onClick={() => setActiveKey(key)} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); setActiveKey(key); } }}><g style={{ transformBox: 'fill-box', transformOrigin: 'center', transform: selected ? 'scale(1.28)' : 'scale(1)', transition: 'transform 180ms cubic-bezier(0.16, 1, 0.3, 1)', willChange: 'transform' }}>{marker(row.shape, x(quality(row.metric)), y(row.metric.latency_p95_ms), row.color)}</g></g>; })}{activeRow ? <ScatterTooltip row={activeRow} strategies={strategies} x={tooltipX} y={tooltipY} lines={activeStrategyLines}/> : null}</svg></div>
    </section>;
}
function QualityBars({ rows, strategies, idPrefix = 'analytics', showFilters = true }: {
    rows: MetricRow[];
    strategies: Map<string, StrategyProfile>;
    idPrefix?: string;
    showFilters?: boolean;
}) {
    const [search, setSearch] = useState('');
    const [runCodeFilter, setRunCodeFilter] = useState('');
    const runs = useMemo(() => [...new Map(rows.map((row) => [row.run.id, row.run])).values()], [rows]);
    useEffect(() => {
        if (runCodeFilter && !runs.some((run) => run.id === runCodeFilter)) setRunCodeFilter('');
    }, [runCodeFilter, runs]);
    const visibleRows = useMemo(() => {
        const term = search.trim().toLocaleLowerCase('es');
        return rows.filter(row => {
            const id = row.metric.strategy_id;
            const label = `${row.run.id} ${reportStrategyLabel(id)} ${strategies.get(id)?.label ?? ''}`;
            return (!runCodeFilter || row.run.id === runCodeFilter) && label.toLocaleLowerCase('es').includes(term);
        });
    }, [rows, runCodeFilter, search, strategies]);
    const titleId = `${idPrefix}-quality-title`;
    const ranked = [...visibleRows].sort((a, b) => (b.score ?? -1) - (a.score ?? -1));
    const byQuestion = rows.length > 0 && rows.every(row => row.meanQuality != null);
    const scale = (value: number | null | undefined, color: string) =>
        <span className="flex min-w-0 items-center gap-2">
            <span aria-hidden="true" className="h-2 flex-1 overflow-hidden rounded-full bg-slate-100">
                {value != null && <span className={`block h-full rounded-full ${color}`} style={{ width: `${100 * value}%` }} />}
            </span>
            <span className="w-12 text-right font-semibold tabular-nums">{value == null ? '—' : (100 * value).toFixed(2).replace('.', ',')}</span>
        </span>;
    return <section className="panel overflow-hidden" aria-labelledby={titleId}>
        <div className="border-b border-line p-4">
            <h3 id={titleId} className="text-base font-semibold text-ink">Calidad por estrategia y ejecución</h3>
            <p className="mt-1 text-sm leading-6 text-slate-600">Valores originales sobre 100. La puntuación global combina calidad, latencia, coste, exposición y estabilidad. {byQuestion
                ? 'La barra de calidad promedia las preguntas individuales. El comparador y la tabla combinan las métricas agregadas del informe.'
                : 'La calidad agregada combina corrección, completitud, Recall@10 y nDCG@10 según los datos disponibles.'}</p>
            {showFilters ? <div className="mt-3 flex flex-wrap gap-3">
                <label className="min-w-[16rem] flex-1"><span className="sr-only">Buscar en barras de calidad</span><input aria-label="Buscar en barras de calidad" className="field min-h-10 text-sm" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Buscar código o estrategia…"/></label>
                <label className="min-w-[14rem]"><span className="sr-only">Filtrar barras por ejecución</span><select aria-label="Filtrar barras por ejecución" className="field min-h-10 text-sm" value={runCodeFilter} onChange={(event) => setRunCodeFilter(event.target.value)}><option value="">Todas las ejecuciones</option>{runs.map((run) => <option key={run.id} value={run.id}>{runCode(run)} · {corpusName(run)} · {statusLabel(run.status)}</option>)}</select></label>
            </div> : null}
        </div>
        <div className="p-4 text-sm">
            {ranked.length ? <div role="img" aria-label="Barras comparativas de calidad" aria-describedby={`${idPrefix}-bar-values`}>
                <div className="grid grid-cols-2 gap-x-5 pb-2 font-semibold text-slate-600 lg:grid-cols-3">
                    <span className="hidden lg:block">Estrategia</span><span>Puntuación global</span><span>{byQuestion ? 'Calidad media' : 'Calidad agregada'}</span>
                </div>
                <div id={`${idPrefix}-bar-values`} className="divide-y divide-line">
                    {ranked.map(row => <div key={rowKey(row)} className="grid grid-cols-2 items-center gap-x-5 gap-y-1 py-2 lg:grid-cols-3">
                        <span className="col-span-2 font-medium text-ink lg:col-span-1">
                            {showFilters && <span className="mr-2 font-mono text-xs text-slate-500">{runCode(row.run)}</span>}
                            {reportStrategyLabel(row.metric.strategy_id)}
                        </span>
                        {scale(row.score, 'bg-blue-700')}
                        {scale(byQuestion ? row.meanQuality : aggregateQuality(row.metric), 'bg-teal-700')}
                    </div>)}
                </div>
            </div> : <p role="status" className="text-sm text-slate-600">No hay barras que coincidan con el filtro.</p>}
        </div>
    </section>;
}
function sortValue(row: MetricRow, key: SortKey, strategies: Map<string, StrategyProfile>): string | number {
    if (key === 'run')
        return row.run.updated_at;
    if (key === 'strategy')
        return strategyLabel(row.metric.strategy_id, strategies.get(row.metric.strategy_id)?.label);
    if (key === 'score')
        return row.score ?? Number.NEGATIVE_INFINITY;
    if (key === 'cost_proxy')
        return row.metric.cost_proxy ?? Number.NEGATIVE_INFINITY;
    if (key === 'average_remote_calls')
        return row.metric.average_remote_calls ?? Number.NEGATIVE_INFINITY;
    return row.metric[key] ?? Number.NEGATIVE_INFINITY;
}
function downloadAnalytics(project: Project | undefined, runs: CalibrationRun[], rows: MetricRow[], reasons: string[]) {
    const payload = { version: 1, generated_at: new Date().toISOString(), corpus: project ? { id: project.id, name: project.name, corpus_revision: project.corpus_revision ?? null } : null, comparability: { comparable: reasons.length === 0, reasons }, runs, metrics: rows.map((row) => ({ run_id: row.run.id, status: row.run.status, score: row.score, metric: row.metric })) };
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
function downloadHistoryAnalytics(runs: CalibrationRun[], rows: MetricRow[], reasons: string[]) {
    const corpora = [...new Map(runs.map((run) => [run.project_id, {
        id: run.project_id,
        name: corpusName(run),
        corpus_revision: run.result?.benchmark?.corpus_revision ?? run.result?.corpus_revision ?? null,
    }])).values()];
    const payload = {
        version: 1,
        generated_at: new Date().toISOString(),
        corpora,
        comparability: { comparable: reasons.length === 0, reasons },
        runs,
        metrics: rows.map((row) => ({ run_id: row.run.id, status: row.run.status, score: row.score, metric: row.metric })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `analytics-historial-${new Date().toISOString().slice(0, 10)}.json`;
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL?.(url), 0);
}
function DownloadIcon() {
    return <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="2"><path d="M3 12.3v7a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7" strokeLinecap="round" strokeLinejoin="round"/><path d="m7.9 12.3 4.1 4 4.1-4M12 2.7v11.5" strokeLinecap="round" strokeLinejoin="round"/></svg>;
}
export function TrashIcon() {
    return <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="1.8"><path d="M5 7h14m-9 4v6m4-6v6M9 7l.7-3h4.6l.7 3m-8.2 0 .7 13h9.2l.7-13" strokeLinecap="round" strokeLinejoin="round"/></svg>;
}
function MetricColumnHelp({ label, description }: { label: string; description: string }) {
    const descriptionId = useId();
    const buttonRef = useRef<HTMLButtonElement>(null);
    const tooltipRef = useRef<HTMLSpanElement>(null);
    const [open, setOpen] = useState(false);
    const [position, setPosition] = useState<{ left: number; top: number } | null>(null);

    useLayoutEffect(() => {
        if (!open) return;
        const updatePosition = () => {
            const button = buttonRef.current;
            const tooltip = tooltipRef.current;
            if (!button || !tooltip) return;
            const anchor = button.getBoundingClientRect();
            const bubble = tooltip.getBoundingClientRect();
            const margin = 8;
            const gap = 8;
            const maxLeft = Math.max(margin, window.innerWidth - bubble.width - margin);
            const left = Math.min(Math.max(anchor.left + anchor.width / 2 - bubble.width / 2, margin), maxLeft);
            const below = anchor.bottom + gap;
            const top = below + bubble.height <= window.innerHeight - margin
                ? below
                : Math.max(margin, anchor.top - bubble.height - gap);
            setPosition({ left, top });
        };
        updatePosition();
        window.addEventListener('resize', updatePosition);
        window.addEventListener('scroll', updatePosition, true);
        return () => {
            window.removeEventListener('resize', updatePosition);
            window.removeEventListener('scroll', updatePosition, true);
        };
    }, [open]);

    const close = () => {
        setOpen(false);
        setPosition(null);
    };
    return <span
        className="relative inline-flex normal-case tracking-normal"
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => { if (document.activeElement !== buttonRef.current) close(); }}
    >
        <button
            ref={buttonRef}
            type="button"
            aria-label={`Ayuda sobre ${label}`}
            aria-describedby={descriptionId}
            className="inline-flex h-5 w-5 items-center justify-center rounded-full border border-slate-300 text-[11px] font-bold text-slate-500 transition-colors hover:border-primary hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40"
            onFocus={() => setOpen(true)}
            onBlur={close}
            onKeyDown={(event) => { if (event.key === 'Escape') close(); }}
        >?</button>
        <span id={descriptionId} className="sr-only">{description}</span>
        {open && typeof document !== 'undefined' ? createPortal(
            <span
                ref={tooltipRef}
                aria-hidden="true"
                data-testid="column-help-tooltip"
                className="pointer-events-none fixed z-[100] w-72 max-w-[calc(100vw-1rem)] whitespace-normal break-words rounded-lg bg-slate-900 px-3 py-2 text-left text-xs font-normal leading-5 text-white shadow-lg"
                style={{ left: position?.left ?? 0, top: position?.top ?? 0, visibility: position ? 'visible' : 'hidden' }}
            >{description}</span>,
            document.body,
        ) : null}
    </span>;
}
function compactCandidateId(candidateId: string) {
    return candidateId.length > 20 ? `${candidateId.slice(0, 11)}…${candidateId.slice(-6)}` : candidateId;
}
function ConfigurationCopyButton({ candidateId, strategyName, configuration }: {
    candidateId: string;
    strategyName: string;
    configuration: Record<string, unknown>;
}) {
    const serialized = JSON.stringify(configuration, null, 2);
    const [state, setState] = useState<'idle' | 'copying' | 'copied' | 'failed'>('idle');
    useEffect(() => {
        if (state !== 'copied') return;
        const timer = window.setTimeout(() => setState('idle'), 2500);
        return () => window.clearTimeout(timer);
    }, [state]);
    const copy = async () => {
        setState('copying');
        try {
            await navigator.clipboard.writeText(serialized);
            setState('copied');
        } catch {
            setState('failed');
        }
    };
    const failed = state === 'failed';
    const label = { idle: 'Copiar', copying: 'Copiando…', copied: 'Copiado', failed: 'Reintentar' }[state];
    return <>
        <button
            type="button"
            aria-label={`${failed ? 'Reintentar copiar' : 'Copiar'} parámetros de ${strategyName}, ID ${candidateId}`}
            title={`Parámetros:\n${serialized}`}
            aria-disabled={state === 'copying'}
            className={`inline-flex min-h-10 w-24 items-center justify-center rounded-lg border font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40 ${state === 'copied'
                ? 'border-emerald-300 bg-emerald-50 text-emerald-900'
                : 'border-line bg-white text-slate-700 hover:border-primary hover:text-primary'}`}
            onClick={() => { if (state !== 'copying') void copy(); }}
        >
            {label}
        </button>
        <span role="status" className="sr-only">{state === 'copied' ? `Parámetros de ${strategyName} copiados al portapapeles.` : ''}</span>
        {failed && <span role="alert" className="mt-1 block text-xs text-red-800">Error de copia</span>}
    </>;
}
function readableEvaluationError(error: string) {
    return error.includes('Answer judge returned invalid JSON')
        ? 'El juez de respuestas devolvió un formato inválido.'
        : error;
}
function LegacyIncompleteNotice({ runs, strategies }: {
    runs: CalibrationRun[];
    strategies: Map<string, StrategyProfile>;
}) {
    const incompleteRuns = runs.filter((run) => run.status === 'incomplete');
    if (!incompleteRuns.length)
        return null;
    return <section className="rounded-xl border border-amber-300 bg-amber-50 p-4" role="status" aria-label="Detalle de resultados incompletos"><h3 className="font-semibold text-amber-950">Resultados incompletos</h3><p className="mt-1 text-sm leading-6 text-amber-900">La recuperación terminó, pero algunas evaluaciones de calidad no se pudieron calificar. Estas métricas no deben usarse como recomendación definitiva.</p>{incompleteRuns.map((run) => { const errors = run.result?.evaluation_errors ?? []; return <div key={run.id} className="mt-3 text-sm text-amber-950"><p><span className="font-mono font-semibold">{runCode(run)}</span>{errors.length ? `: ${errors.length} evaluación(es) no pudieron completarse.` : ': la ejecución terminó antes de completar toda la muestra.'}</p>{errors.length ? <ul className="mt-2 list-disc space-y-1 pl-5 text-xs leading-5">{errors.slice(0, 5).map((error) => <li key={`${error.strategy_id}-${error.query_id}`}><strong>{strategyLabel(error.strategy_id, strategies.get(error.strategy_id)?.label)}</strong> · <span className="font-mono">{error.query_id}</span>: {error.error}</li>)}{errors.length > 5 ? <li>Y {errors.length - 5} error(es) adicional(es).</li> : null}</ul> : null}{run.error ? <p className="mt-2 text-xs">{run.error}</p> : null}</div>; })}</section>;
}
function IncompleteNotice({ runs, strategies }: {
    runs: CalibrationRun[];
    strategies: Map<string, StrategyProfile>;
}) {
    const incompleteRuns = runs.filter((run) => run.status === 'incomplete');
    if (!incompleteRuns.length) return null;
    return <section className="rounded-xl border border-amber-300 bg-amber-50 p-4" role="status" aria-label="Detalle de resultados incompletos">
        <h3 className="font-semibold text-amber-950">Resultados incompletos</h3>
        <p className="mt-1 text-sm leading-6 text-amber-900">La recuperación terminó, pero algunas evaluaciones de calidad no se pudieron calificar. Estas métricas no deben usarse como recomendación definitiva.</p>
        {incompleteRuns.map((run) => {
            const errors = run.result?.evaluation_errors ?? [];
            return <div key={run.id} className="mt-3 text-sm text-amber-950">
                <p><span className="font-mono font-semibold">{runCode(run)}</span>{errors.length ? `: ${errors.length} evaluación(es) no pudieron completarse.` : ': la ejecución terminó antes de completar toda la muestra.'}</p>
                {errors.length ? <ul className="mt-2 list-disc space-y-1 pl-5 text-xs leading-5">{errors.slice(0, 5).map((error) => <li key={`${error.strategy_id}-${error.query_id}`}><strong>{strategyLabel(error.strategy_id, strategies.get(error.strategy_id)?.label)}</strong> · <span className="font-mono">{error.query_id}</span>: {readableEvaluationError(error.error)}</li>)}{errors.length > 5 ? <li>Y {errors.length - 5} error(es) adicional(es).</li> : null}</ul> : null}
                {run.error ? <p className="mt-2 text-xs">{run.error}</p> : null}
            </div>;
        })}
    </section>;
}
function ResultsColumnGuide() {
    return <section className="mt-4 w-full border-t border-line pt-4" aria-labelledby="results-column-guide-title">
        <h4 id="results-column-guide-title" className="text-sm font-semibold text-ink">Cómo leer las columnas</h4>
        <dl className="mt-2 grid w-full gap-x-8 gap-y-3 text-xs leading-5 text-slate-600 md:grid-cols-2">
            <div className="space-y-2">
                <div><dt className="font-semibold text-ink">Ejecución y estrategia</dt><dd>Identifican la corrida guardada y el método RAG evaluado.</dd></div>
                <div><dt className="font-semibold text-ink">Score, corrección y completitud</dt><dd>El score combina los pesos elegidos; corrección mide exactitud y completitud, la cobertura de la respuesta frente al patrón de referencia.</dd></div>
                <div><dt className="font-semibold text-ink">Recall@10 y NDCG@10</dt><dd>Recall@10 indica cuánta evidencia relevante aparece entre los diez primeros resultados; NDCG@10 también valora su orden.</dd></div>
            </div>
            <div className="space-y-2">
                <div><dt className="font-semibold text-ink">P50 y P95</dt><dd>Son la latencia mediana y la latencia alta de la muestra, en milisegundos.</dd></div>
                <div><dt className="font-semibold text-ink">Fallos, estabilidad y coste proxy</dt><dd>Reflejan errores de la muestra, ejecuciones estables y una aproximación reproducible del consumo; no es una factura del proveedor.</dd></div>
                <div><dt className="font-semibold text-ink">Llamadas, tokens y texto externo</dt><dd>Cuantifican llamadas remotas, tokens de entrada y salida, y caracteres procesados fuera del equipo.</dd></div>
            </div>
        </dl>
    </section>;
}

type ExperimentCandidateRow = {
    candidateId: string;
    configuration: Record<string, unknown>;
    measured: ExperimentTrialMetrics;
    visual: MetricRow;
};

function normalizeExperimentMetric(metric: ExperimentTrialMetrics, strategyId: string): StrategyMetrics {
    return {
        strategy_id: strategyId,
        correctness: metric.correctness ?? null,
        completeness: metric.completeness ?? null,
        recall_at_10: metric.recall_at_10 ?? null,
        ndcg_at_10: metric.ndcg_at_10 ?? null,
        latency_p50_ms: metric.latency_p50_ms ?? 0,
        latency_p95_ms: metric.latency_p95_ms ?? 0,
        average_tokens: metric.average_tokens ?? 0,
        average_remote_calls: metric.average_remote_calls ?? 0,
        external_context_chars: metric.external_context_chars ?? 0,
        failure_rate: metric.failure_rate ?? 0,
        stability: metric.stability ?? metric.repeatability ?? 0,
        tools_used: metric.tools_used,
        average_citations: metric.average_citations,
        cost_proxy: metric.cost_proxy,
    };
}

function experimentCandidateRows(experiment: CalibrationExperiment, report: ExperimentReport): ExperimentCandidateRow[] {
    const metrics = report.metrics_by_candidate ?? {};
    const scores = report.scores_by_candidate ?? {};
    const selected = new Map<string, string>();
    const authoritativeStrategies = new Set<string>();
    const scoreFor = (candidateId: string) => scores[candidateId] ?? metrics[candidateId]?.score ?? Number.NEGATIVE_INFINITY;

    Object.entries(report.best_by_strategy ?? {}).forEach(([strategyId, candidateId]) => {
        if (metrics[candidateId]) {
            selected.set(strategyId, candidateId);
            authoritativeStrategies.add(strategyId);
        }
    });
    Object.entries(metrics).forEach(([candidateId, metric]) => {
        const strategyId = metric.strategy_id;
        if (!strategyId || authoritativeStrategies.has(strategyId)) return;
        const current = selected.get(strategyId);
        if (!current || scoreFor(candidateId) > scoreFor(current)) selected.set(strategyId, candidateId);
    });

    const plannedStrategies = experiment.plan?.strategies ?? experiment.plan?.strategy_ids ?? [];
    const orderedStrategies = [...plannedStrategies, ...[...selected.keys()].filter((strategyId) => !plannedStrategies.includes(strategyId))];
    const run: CalibrationRun = {
        id: experiment.id || experiment.experiment_id || 'experiment',
        project_id: experiment.project_id,
        corpus_name: experiment.corpus_name,
        kind: 'calibration',
        status: experiment.status === 'incomplete' ? 'incomplete' : 'completed',
        config: {},
        result: null,
        error: experiment.error ?? null,
        created_at: experiment.created_at ?? experiment.updated_at ?? new Date(0).toISOString(),
        updated_at: experiment.updated_at ?? experiment.created_at ?? new Date(0).toISOString(),
    };

    return orderedStrategies.flatMap((strategyId, index) => {
        const candidateId = selected.get(strategyId);
        const metric = candidateId ? metrics[candidateId] : undefined;
        if (!candidateId || !metric) return [];
        const trial = [...(experiment.trials ?? experiment.result?.trials ?? [])].reverse().find((item) => item.candidate_id === candidateId);
        const configured = report.best_configurations?.[strategyId];
        const details = configured && typeof configured === 'object' && !Array.isArray(configured) ? configured as Record<string, unknown> : {};
        const configuration = trial?.parameters ?? trial?.config
            ?? (details.parameters && typeof details.parameters === 'object' ? details.parameters as Record<string, unknown> : details);
        return [{
            candidateId,
            configuration,
            measured: metric,
            visual: {
                run,
                metric: normalizeExperimentMetric(metric, strategyId),
                meanQuality: typeof details.mean_quality === 'number' ? details.mean_quality : undefined,
                score: Number.isFinite(scoreFor(candidateId)) ? scoreFor(candidateId) : null,
                color: STRATEGY_COLORS[index % STRATEGY_COLORS.length],
                shape: SHAPES[index % SHAPES.length],
            },
        }];
    });
}

const SCORE_COLUMN = ['score', 'Score', 'Valor compuesto calculado por el backend según las prioridades del reporte.'] as const;
const METRIC_GROUPS = {
    quality: [
        ['quality', 'Calidad', 'Combina corrección, completitud, Recall@10 y nDCG@10 con las métricas disponibles.'],
        ['correctness', 'Corrección', 'Porcentaje de respuestas correctas frente a la respuesta de referencia.'],
        ['completeness', 'Completitud', 'Porcentaje de elementos esperados que la respuesta cubre.'],
        ['recall_at_10', 'Recall@10', 'Proporción de evidencia relevante recuperada entre los diez primeros resultados.'],
        ['ndcg_at_10', 'NDCG@10', 'Calidad del orden de la evidencia relevante entre los diez primeros resultados.'],
    ],
    latency: [
        ['latency_p50_ms', 'P50', 'Latencia mediana de la muestra, en milisegundos.'],
        ['latency_p95_ms', 'P95', 'Latencia alta: el 95 % de las consultas tardó este tiempo o menos.'],
    ],
    cost: [
        ['cost_proxy', 'Coste proxy', 'Estimación reproducible de consumo relativo; no representa una factura.'],
        ['average_remote_calls', 'Llamadas', 'Promedio de llamadas remotas por consulta.'],
        ['average_tokens', 'Tokens', 'Promedio de tokens procesados por consulta.'],
    ],
    privacy: [
        ['external_context_chars', 'Texto externo', 'Promedio de caracteres enviados a proveedores externos por consulta.'],
    ],
    stability: [
        ['failure_rate', 'Fallos', 'Porcentaje de consultas que no completaron una respuesta evaluable.'],
        ['stability', 'Estabilidad', 'Porcentaje de ejecuciones que completaron sin error.'],
    ],
} as const;

type GroupMetric = (typeof METRIC_GROUPS)[keyof typeof METRIC_GROUPS][number][0];
type ExperimentSortKey = GroupMetric | 'score' | 'strategy' | 'candidate';
type ExperimentSort = { key: ExperimentSortKey; direction: 'asc' | 'desc' };
const GROUP_ORDER: Record<keyof typeof METRIC_GROUPS, GroupMetric> = {
    quality: 'quality', latency: 'latency_p95_ms', cost: 'cost_proxy',
    privacy: 'external_context_chars', stability: 'stability',
};

function preferredOrder(key: ExperimentSortKey): ExperimentSort {
    const ascending = ['strategy', 'candidate', 'latency_p50_ms', 'latency_p95_ms', 'cost_proxy',
        'average_remote_calls', 'average_tokens', 'external_context_chars', 'failure_rate'].includes(key);
    return { key, direction: ascending ? 'asc' : 'desc' };
}

function candidateValue(row: ExperimentCandidateRow, key: ExperimentSortKey) {
    if (key === 'candidate') return row.candidateId;
    if (key === 'strategy') return reportStrategyLabel(row.visual.metric.strategy_id);
    if (key === 'quality') return aggregateQuality(row.visual.metric);
    if (key === 'score') return row.visual.score;
    const value = row.measured[key];
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function metricText(row: ExperimentCandidateRow, key: 'score' | GroupMetric, points = false) {
    const value = candidateValue(row, key);
    if (typeof value !== 'number') return '—';
    switch (key) {
        case 'latency_p50_ms':
        case 'latency_p95_ms': return milliseconds(value);
        case 'average_remote_calls': return value.toFixed(1);
        case 'score': return points ? (value * 100).toFixed(2).replace('.', ',') : value.toFixed(3);
        case 'cost_proxy': return value.toFixed(3);
        case 'average_tokens':
        case 'external_context_chars': return Math.round(value).toLocaleString('es-ES');
        case 'quality': return (100 * value).toFixed(2).replace('.', ',') + ' %';
        default: return percentage(value);
    }
}

function compareCandidates(a: ExperimentCandidateRow, b: ExperimentCandidateRow, sort: ExperimentSort) {
    const left = candidateValue(a, sort.key);
    const right = candidateValue(b, sort.key);
    if (left === null || right === null) return Number(left === null) - Number(right === null);
    const difference = typeof left === 'string' ? left.localeCompare(String(right), 'es') : left - Number(right);
    return sort.direction === 'asc' ? difference : -difference;
}

function rankCandidates(candidates: ExperimentCandidateRow[], key: ExperimentSortKey) {
    const order = preferredOrder(key);
    const places = new Map<number, number>();
    return [...candidates].sort((a, b) => compareCandidates(a, b, order)).map((candidate, index) => {
        const value = candidateValue(candidate, key);
        if (typeof value === 'number' && !places.has(value)) places.set(value, index + 1);
        return { candidate, place: typeof value === 'number' ? places.get(value) : undefined, missing: value === null };
    });
}

function ExperimentSortableHeader({
    label,
    sortKey,
    sort,
    onSort,
    description,
    className = '',
}: {
    label: string;
    sortKey: ExperimentSortKey;
    sort: ExperimentSort;
    onSort: (key: ExperimentSortKey) => void;
    description?: string;
    className?: string;
}) {
    const active = sort?.key === sortKey;
    const direction = active ? sort.direction : null;
    return <th scope="col" aria-sort={direction === 'asc' ? 'ascending' : direction === 'desc' ? 'descending' : 'none'} className={`px-3 py-2 font-semibold ${className}`}>
        <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <button type="button" className="inline-flex items-center gap-1 font-semibold hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40" onClick={() => onSort(sortKey)} aria-label={`Ordenar por ${label}`}>
                {label}<span aria-hidden="true" className={active ? 'text-primary' : 'text-slate-400'}>{direction === 'asc' ? '↑' : direction === 'desc' ? '↓' : '↕'}</span>
            </button>
            {description ? <MetricColumnHelp label={label} description={description} /> : null}
        </span>
    </th>;
}

export function ExperimentReportComparison({ experiment, report }: {
    experiment: CalibrationExperiment;
    report: ExperimentReport;
}) {
    const candidates = useMemo(() => experimentCandidateRows(experiment, report), [experiment, report]);
    const rows = useMemo(() => candidates.map((item) => item.visual), [candidates]);
    const strategies = useMemo(() => new Map<string, StrategyProfile>(), []);
    const [manualSort, setSort] = useState<ExperimentSort | null>(null);
    const [group, setGroup] = useState<keyof typeof METRIC_GROUPS>('quality');
    const [multiMode, setMultiMode] = useState(false);
    const [customWeights, setCustomWeights] = useState<number[] | null>(null);
    const labels = savedWeightLabels(experiment.plan?.weights) ?? savedWeightLabels(report.provenance?.weights);
    const saved = experiment.plan?.weights;
    const total = saved ? WEIGHT_KEYS.reduce((sum, key) => sum + saved[key], 0) : 0;
    const weights = customWeights ?? WEIGHT_KEYS.map(key => saved && total ? Math.round(saved[key] * 100 / total) : 0);
    const items = experiment.result?.report_label && saved && labels
        ? comparisonMetrics(rows.map(row => ({ ...row, quality: aggregateQuality(row.metric) })), weights, !customWeights)
        : null;
    const multi = Boolean(items && multiMode);
    const remaining = multi && customWeights ? 100 - weights.reduce((sum, value) => sum + value, 0) : 0;
    const pending = remaining !== 0;
    const primary = multi ? 'score' : GROUP_ORDER[group];
    const sort = manualSort ?? preferredOrder(primary);
    const scoreColumn = multi
        ? ['score', customWeights ? 'Simulación' : 'Original', 'Puntuación sobre 100 según los pesos activos del comparador.'] as const
        : SCORE_COLUMN;
    const columns = [scoreColumn, ...METRIC_GROUPS[group]];
    const comparisonRows = multi && items ? candidates.map((row, i) => ({
        ...row, visual: { ...row.visual, score: pending ? null : items[i].score },
    })) : candidates;
    const ranking = rankCandidates(comparisonRows, items ? primary : sort.key);
    // A manual column sort changes the reading order, never the comparator's winners.
    const sortedCandidates = manualSort
        ? [...ranking].sort((a, b) => compareCandidates(a.candidate, b.candidate, sort)) : ranking;
    const tied = sortedCandidates.filter(row => row.place === 1).length > 1;
    const activeMetric = columns.find(([key]) => key === sort.key);
    const setSortKey = (key: ExperimentSortKey) => setSort(sort.key === key
        ? { key, direction: sort.direction === 'asc' ? 'desc' : 'asc' }
        : preferredOrder(key));
    function changeGroup(key: keyof typeof METRIC_GROUPS) {
        setGroup(key);
        if (multi) setCustomWeights(profiles[WEIGHT_KEYS.indexOf(key)]);
        setSort(null);
    }
    if (!Object.keys(report.metrics_by_candidate ?? {}).length) {
        return <p role="status" className="rounded-xl border border-dashed border-line p-4 text-sm text-slate-600">El informe terminó, pero no publicó métricas por candidato para construir la comparación visual.</p>;
    }
    if (!rows.length) {
        return <p role="status" className="rounded-xl border border-dashed border-line p-4 text-sm text-slate-600">Las métricas existen, pero no se pudo identificar el mejor candidato medido de cada estrategia.</p>;
    }

    return <div className="space-y-6" data-testid="agentic-analytics-reports">
        <QualityBars rows={rows} strategies={strategies} idPrefix="agentic-analytics" showFilters={false} />
        {items && experiment.plan &&
            <StrategyComparator plan={experiment.plan} items={items} group={group} multi={multi}
                weights={weights} remaining={remaining} original={!customWeights} onGroup={changeGroup}
                ranked={ranking.map(({ candidate, place }) => ({
                    ...items[comparisonRows.indexOf(candidate)], place,
                    display: metricText(candidate, primary, multi) + (multi ? ' de 100' : ''),
                }))}
                onMode={enabled => {
                    if (enabled !== multi) {
                        setMultiMode(enabled);
                        setCustomWeights(null);
                    }
                    setSort(null);
                }}
                onWeights={values => { setCustomWeights(values); setSort(null); }} />}
        <section className="panel overflow-hidden" aria-labelledby="agentic-analytics-table-title">
            <header className="border-b border-line bg-slate-50/50 px-4 pt-4">
                <h3 id="agentic-analytics-table-title" className="field-label">Mejor candidato medido por estrategia</h3>
                {items ? <p className="text-sm leading-6 text-slate-600">
                    {multi ? pending ? 'Complete el 100 % de los pesos para ver los puestos.'
                        : 'Multicriterio · Los puestos se calculan sobre 100 con los pesos activos. Elija una categoría para aplicar su perfil.'
                        : 'Por criterio · Solo cuenta la métrica elegida. Score conserva su valor global original de 0 a 1.'}
                </p> : <p className="text-sm leading-6 text-slate-600">Score indica la puntuación global de 0 a 1. {labels
                    ? 'Cada porcentaje muestra el peso de esa categoría en la evaluación original.'
                    : 'Este informe no incluye los pesos de la evaluación.'}</p>}
                <div className="mt-2 flex flex-wrap gap-x-4" role="group" aria-label="Métricas de comparación">
                    {WEIGHT_KEYS.map((name, i) => (
                        <button type="button" key={name} aria-pressed={name === group}
                            className="min-h-11 whitespace-nowrap border-b-2 border-transparent px-1 text-sm font-semibold text-slate-600 hover:text-ink aria-pressed:border-primary aria-pressed:text-primary"
                            onClick={() => changeGroup(name)}>
                            {multi ? `${WEIGHT_LABELS[name]} (${weights[i]} %)`
                                : items ? WEIGHT_LABELS[name] : labels?.[name] ?? WEIGHT_LABELS[name]}
                        </button>
                    ))}
                </div>
                {items && manualSort ? <button type="button" className="py-2 text-sm font-semibold text-primary underline" onClick={() => setSort(null)}>
                    Volver al orden del comparador
                </button> : activeMetric && !pending && <p className="pb-3 pt-2 text-xs text-slate-700" aria-live="polite">
                    {activeMetric[1]} · {preferredOrder(sort.key).direction === 'asc' ? 'Menor es mejor' : 'Mayor es mejor'}.
                    {tied && ' Hay un empate en el primer puesto.'}
                </p>}
            </header>
            <div className="candidate-matrix">
                <table className="w-full text-left text-xs" aria-label="Mejor candidato medido por estrategia">
                    <thead className="bg-slate-50 text-[10px] uppercase tracking-wide text-slate-600"><tr>
                        <th scope="col" className="candidate-number bg-slate-50 px-2 py-2 text-right font-semibold" aria-label="Número de fila">#</th>
                        <ExperimentSortableHeader label="Estrategia" sortKey="strategy" sort={sort} onSort={setSortKey} className="candidate-strategy bg-slate-50" />
                        <ExperimentSortableHeader label="ID evaluado" sortKey="candidate" sort={sort} onSort={setSortKey} description="Identificador interno de la configuración concreta que se evaluó. Vincula esta fila con su trial, sus métricas y su evidencia; no es el nombre de la estrategia." className="candidate-id" />
                        {columns.map(([key, label, description]) => <ExperimentSortableHeader key={key} label={label} sortKey={key} sort={sort} onSort={setSortKey} description={description} />)}
                        <th scope="col" className="candidate-action whitespace-nowrap px-2 py-2 font-semibold"><span className="inline-flex items-center gap-1.5">Parámetros <MetricColumnHelp label="Parámetros" description="Pase el cursor sobre Copiar para ver los parámetros. Pulse el botón para copiarlos en formato JSON." /></span></th>
                    </tr></thead>
                    <tbody>{sortedCandidates.map(({ candidate, place, missing }, index) => <tr key={candidate.candidateId} className="hover:bg-amber-50 focus-within:bg-amber-50">
                        <td className="candidate-number px-2 py-2 text-right font-mono tabular-nums text-slate-500" aria-label={`Fila ${index + 1}`}>{missing ? '—' : place ?? index + 1}</td>
                        <td className="candidate-strategy px-3 py-2 font-semibold text-ink">
                            {reportStrategyLabel(candidate.visual.metric.strategy_id)}
                            {place === 1 && <span className="block text-xs font-semibold text-emerald-800">{tied ? 'Primer puesto compartido' : 'Primer puesto'}</span>}
                        </td>
                        <td data-label="ID evaluado" className="candidate-id px-3 py-2 font-mono text-primary"><span title={candidate.candidateId} aria-label={`ID evaluado completo: ${candidate.candidateId}`}>{compactCandidateId(candidate.candidateId)}</span></td>
                        {columns.map(([key, label]) => <td key={key} data-label={label} data-sorted={sort.key === key || undefined}
                            data-best={(items ? primary : sort.key) === key && place === 1 || undefined} className="px-3 py-2 tabular-nums">{metricText(candidate, key, multi)}</td>)}
                        <td data-label="Parámetros" className="relative whitespace-nowrap px-2 py-2"><ConfigurationCopyButton candidateId={candidate.candidateId} strategyName={reportStrategyLabel(candidate.visual.metric.strategy_id)} configuration={candidate.configuration} /></td>
                    </tr>)}</tbody>
                </table>
            </div>
        </section>
    </div>;
}

export function CalibrationAnalyticsPanel({ subordinate = false }: { subordinate?: boolean } = {}) {
    const queryClient = useQueryClient();
    const strategiesQuery = useQuery({ queryKey: ['strategies'], queryFn: ragApi.listStrategies });
    const runsQuery = useQuery({ queryKey: ['calibration-history'], queryFn: ragApi.listCalibrationHistory });
    const strategies = strategiesQuery.data ?? [];
    const runs = runsQuery.data ?? EMPTY_RUNS;
    const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);
    const [runCodeFilter, setRunCodeFilter] = useState('');
    const [search, setSearch] = useState('');
    const [sort, setSort] = useState<{ key: SortKey; direction: 'asc' | 'desc' }>({ key: 'score', direction: 'desc' });
    const [runsToDelete, setRunsToDelete] = useState<string[]>([]);
    const { toast, showToast, dismissToast } = useToast();
    const strategyMap = useMemo(() => new Map(strategies.map((strategy) => [strategy.id, strategy])), [strategies]);
    const deleteRuns = useMutation({
        mutationFn: (runIds: string[]) => Promise.all(runIds.map((runId) => ragApi.deleteCalibrationHistory(runId))),
        onSuccess: async (_result, runIds) => {
            setSelectedRunIds([]);
            setRunsToDelete([]);
            await queryClient.invalidateQueries({ queryKey: ['calibration-history'] });
            showToast({ tone: 'success', message: `${runIds.length === 1 ? 'Ejecución eliminada correctamente.' : 'Ejecuciones eliminadas correctamente.'}` });
        },
        onError: () => showToast({ tone: 'error', message: 'No se pudieron eliminar las ejecuciones.' }),
    });
    useEffect(() => {
        setSelectedRunIds((current) => {
            const valid = current.filter((id) => runs.some((run) => run.id === id));
            return valid.length || !runs.length ? valid : [runs[0].id];
        });
        if (runCodeFilter && !runs.some((run) => run.id === runCodeFilter)) setRunCodeFilter('');
    }, [runCodeFilter, runs]);
    const selectedRuns = useMemo(() => runs.filter((run) => selectedRunIds.includes(run.id)), [runs, selectedRunIds]);
    const rows = useMemo<MetricRow[]>(() => {
        const strategyIds = [...new Set(selectedRuns.flatMap((run) => metricsFor(run).map((metric) => metric.strategy_id)))];
        return selectedRuns.flatMap((run, runIndex) => metricsFor(run).map((metric) => ({
            run,
            metric,
            score: run.result?.recommendation?.scores[metric.strategy_id] ?? null,
            color: selectedRuns.length === 1 ? STRATEGY_COLORS[strategyIds.indexOf(metric.strategy_id) % STRATEGY_COLORS.length] : RUN_COLORS[runIndex % RUN_COLORS.length],
            shape: SHAPES[strategyIds.indexOf(metric.strategy_id) % SHAPES.length],
        })));
    }, [selectedRuns]);
    const reasons = useMemo(() => comparisonReasons(selectedRuns), [selectedRuns]);
    const visibleRows = useMemo(() => {
        const term = search.trim().toLocaleLowerCase('es');
        const filtered = rows.filter((row) => (runCodeFilter ? row.run.id === runCodeFilter : true) && (!term || row.run.id.toLocaleLowerCase('es').includes(term) || strategyLabel(row.metric.strategy_id, strategyMap.get(row.metric.strategy_id)?.label).toLocaleLowerCase('es').includes(term)));
        return [...filtered].sort((left, right) => {
            const leftValue = sortValue(left, sort.key, strategyMap);
            const rightValue = sortValue(right, sort.key, strategyMap);
            const comparison = typeof leftValue === 'string' && typeof rightValue === 'string' ? leftValue.localeCompare(rightValue, 'es') : Number(leftValue) - Number(rightValue);
            return sort.direction === 'asc' ? comparison : -comparison;
        });
    }, [rows, runCodeFilter, search, sort, strategyMap]);
    const toggleRun = (runId: string) => setSelectedRunIds((current) => current.includes(runId) ? current.filter((id) => id !== runId) : [...current, runId]);
    const setSortKey = (key: SortKey) => setSort((current) => current.key === key ? { key, direction: current.direction === 'asc' ? 'desc' : 'asc' } : { key, direction: key === 'strategy' || key === 'run' ? 'asc' : 'desc' });
    const highlightQuery = search || (runCodeFilter ? runCodeFilter.slice(-8) : '');
    const sectionId = subordinate ? 'manual-calibration-analytics' : 'analytics';
    const titleId = subordinate ? 'manual-calibration-analytics-title' : 'analytics-title';
    useEffect(() => {
        document.querySelectorAll<HTMLTableCellElement>(`#${sectionId} table tbody td:nth-child(2)`).forEach((cell) => {
            cell.title = cell.textContent?.trim() ?? '';
        });
    }, [sectionId, visibleRows]);
    if (runsQuery.isPending || !runs.length) return null;
    return <section id={sectionId} className={subordinate ? 'mt-8 border-t border-line pt-6' : 'panel p-5 sm:p-6'} aria-labelledby={titleId}>
        {toast ? <Toast toast={toast} onDismiss={dismissToast} /> : null}
        {subordinate
            ? <header><p className="eyebrow">Historial manual</p><h3 id={titleId} className="mt-1 text-xl font-bold text-ink">Comparaciones guardadas de calibraciones anteriores</h3><p className="mt-2 max-w-3xl text-sm leading-6 text-slate-600">Este historial conserva las ejecuciones manuales anteriores sin mezclarlas con la campaña automática seleccionada.</p></header>
            : <header><p className="eyebrow">Analytics de calibración</p><h2 id={titleId} className="mt-1 text-2xl font-bold text-ink">Reportes para decidir la estrategia RAG</h2><p className="mt-2 max-w-3xl text-sm leading-6 text-slate-600">Consulte y compare ejecuciones guardadas mediante calidad, latencia, coste proxy, estabilidad y fallos.</p></header>}
        <div className="mt-5 flex flex-wrap items-end gap-3">
            <details className="relative min-w-[18rem] flex-1 [&:not([open])>fieldset]:hidden"><span className="field-label">Ejecuciones</span><summary aria-label="Ejecuciones para comparar" className="field flex min-h-11 cursor-pointer list-none items-center justify-between gap-3 [&::-webkit-details-marker]:hidden"><span className="truncate">{selectedRuns.length ? `${selectedRuns.length} ejecuci${selectedRuns.length === 1 ? 'ón' : 'ones'} seleccionada${selectedRuns.length === 1 ? '' : 's'}` : 'Seleccione ejecuciones'}</span><svg aria-hidden="true" viewBox="0 0 24 24" className="h-4 w-4 shrink-0 fill-none stroke-current" strokeWidth="2"><path d="m6 9 6 6 6-6" strokeLinecap="round" strokeLinejoin="round"/></svg></summary><fieldset className="absolute z-20 mt-2 max-h-72 w-full overflow-y-auto rounded-xl border border-line bg-white p-3 shadow-xl" aria-label="Ejecuciones terminales"><legend className="sr-only">Ejecuciones terminales</legend>{runs.map((run) => <label key={run.id} className="flex min-h-12 cursor-pointer items-center gap-3 rounded-lg px-2 hover:bg-slate-50"><input type="checkbox" checked={selectedRunIds.includes(run.id)} onChange={() => toggleRun(run.id)}/><span className="min-w-0 flex-1"><span className="block truncate font-medium text-ink"><span className="font-mono text-primary">{runCode(run)}</span><span className="text-slate-500"> · </span>{statusLabel(run.status)}</span><span className="block truncate text-xs text-slate-500">{corpusName(run)}{run.archived ? ' · historial' : ''} · {formatDate(run.updated_at)}</span></span></label>)}</fieldset></details>
            <div className="flex shrink-0 items-center gap-2" aria-label="Acciones de ejecuciones"><button type="button" className="btn-quiet h-11 w-11 px-0" title="Descargar JSON" aria-label="Descargar JSON de las ejecuciones seleccionadas" disabled={!selectedRuns.length} onClick={() => downloadHistoryAnalytics(selectedRuns, rows, reasons)}><DownloadIcon /></button><button type="button" className="inline-flex h-11 w-11 items-center justify-center rounded-lg border border-red-300 bg-white text-red-700 transition-colors hover:border-red-700 hover:bg-red-50 disabled:cursor-not-allowed disabled:opacity-50" title="Eliminar ejecuciones seleccionadas" aria-label="Eliminar ejecuciones seleccionadas" disabled={!selectedRuns.length || deleteRuns.isPending} onClick={() => setRunsToDelete(selectedRunIds)}><TrashIcon /></button></div>
        </div>
        {selectedRuns.length ? <div className="mt-6 space-y-6" data-testid="analytics-reports" data-color-mode={selectedRuns.length === 1 ? 'strategy' : 'run'}><IncompleteNotice runs={selectedRuns} strategies={strategyMap}/>{rows.length ? <><ScatterPlot rows={rows} strategies={strategyMap}/><QualityBars rows={rows} strategies={strategyMap}/><section className="panel overflow-hidden" aria-labelledby="analytics-table-title"><div className="border-b border-line p-4"><p className="eyebrow">Matriz de evaluación</p><h3 id="analytics-table-title" className="mt-1 text-xl font-bold text-ink">Resultados completos por estrategia</h3><p className="mt-1 text-sm text-slate-600">Filtre por código o estrategia y seleccione una columna para ordenar. La privacidad se aproxima por llamadas remotas y texto externo.</p><ResultsColumnGuide/><div data-testid="analytics-result-filters" className="mt-4 flex flex-wrap gap-3"><label className="min-w-[16rem] flex-1"><span className="sr-only">Buscar en resultados</span><input aria-label="Buscar por código de ejecución o estrategia" className="field min-h-10 text-sm" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Buscar código o estrategia…"/></label><label className="w-full sm:w-72"><span className="sr-only">Filtrar por ejecución</span><select aria-label="Filtrar por código de ejecución" className="field min-h-10 text-sm" value={runCodeFilter} onChange={(event) => setRunCodeFilter(event.target.value)}><option value="">Todas las ejecuciones</option>{selectedRuns.map((run) => <option key={run.id} value={run.id}>{runCode(run)} · {corpusName(run)} · {statusLabel(run.status)}</option>)}</select></label></div></div><div className="analytics-table-scroll overflow-x-auto"><table className="w-full min-w-[1480px] text-left text-xs"><thead className="bg-slate-50 text-[10px] uppercase tracking-wide text-slate-600"><tr>{TABLE_COLUMNS.map((column) => <th key={column.key} scope="col" aria-sort={sort.key === column.key ? (sort.direction === 'asc' ? 'ascending' : 'descending') : 'none'} className={`px-3 py-2${column.key === 'run' ? ' w-20 max-w-20' : column.key === 'strategy' ? ' min-w-[28rem] whitespace-nowrap' : ''}`}><button type="button" className="inline-flex items-center gap-1 whitespace-nowrap font-semibold hover:text-primary focus:outline-none focus:ring-2 focus:ring-red-200" onClick={() => setSortKey(column.key)}>{column.label}<span aria-hidden="true" className={sort.key === column.key ? 'text-primary' : 'text-slate-400'}>{sort.key === column.key ? sort.direction === 'asc' ? '↑' : '↓' : '↕'}</span></button></th>)}</tr></thead><tbody className="divide-y divide-line">{visibleRows.map((row) => <tr key={rowKey(row)} className="hover:bg-amber-50/60"><td className="w-20 max-w-20 whitespace-nowrap px-3 py-2 font-mono text-primary"><Highlight value={runCode(row.run)} query={highlightQuery}/><span className="block text-[10px] text-slate-500">{statusLabel(row.run.status)}</span></td><td className="min-w-[28rem] whitespace-nowrap px-3 py-2 font-semibold text-ink">{strategyLabel(row.metric.strategy_id, strategyMap.get(row.metric.strategy_id)?.label)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{row.score?.toFixed(3) ?? '—'}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.correctness)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.completeness)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.recall_at_10)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.ndcg_at_10)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{milliseconds(row.metric.latency_p50_ms)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{milliseconds(row.metric.latency_p95_ms)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.failure_rate)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.stability)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{row.metric.cost_proxy?.toFixed(3) ?? '—'}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{row.metric.average_remote_calls?.toFixed(1) ?? '0.0'}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{Math.round(row.metric.average_tokens).toLocaleString('es-ES')}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{Math.round(row.metric.external_context_chars).toLocaleString('es-ES')}</td></tr>)}</tbody></table>{!visibleRows.length ? <p role="status" className="p-4 text-sm text-slate-600">No hay resultados que coincidan con el filtro.</p> : null}</div></section></> : <p role="status" className="rounded-xl border border-dashed border-line p-4 text-sm text-slate-600">Las ejecuciones seleccionadas no contienen métricas agregadas para comparar.</p>}</div> : null}
        <Modal open={Boolean(runsToDelete.length)} onClose={() => { if (!deleteRuns.isPending) setRunsToDelete([]); }} title="Eliminar ejecución" description="Esta acción elimina el historial y las métricas de calibración seleccionadas." footer={<div className="flex w-full flex-col-reverse gap-3 sm:flex-row sm:justify-end"><button type="button" className="btn-quiet" onClick={() => setRunsToDelete([])} disabled={deleteRuns.isPending}>Cancelar</button><button type="button" className="inline-flex min-h-11 items-center justify-center rounded-lg bg-red-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-red-800 disabled:opacity-50" onClick={() => deleteRuns.mutate(runsToDelete)} disabled={deleteRuns.isPending}>{deleteRuns.isPending ? 'Eliminando…' : `Eliminar ${runsToDelete.length === 1 ? 'ejecución' : 'ejecuciones'}`}</button></div>}><p className="text-sm leading-6 text-slate-700">Se eliminarán permanentemente {runsToDelete.length === 1 ? 'la ejecución seleccionada' : `${runsToDelete.length} ejecuciones seleccionadas`} y sus métricas. Esta acción no se puede deshacer.</p>{deleteRuns.error ? <p role="alert" className="mt-3 text-sm text-red-700">{deleteRuns.error instanceof Error ? deleteRuns.error.message : 'No se pudieron eliminar las ejecuciones.'}</p> : null}</Modal>
        {selectedRuns.length ? <div className="mt-6"><AgenticEvidenceHistoryPanel /></div> : null}
    </section>;
}

function LegacyCalibrationAnalyticsPanel({ corpusId, onCorpusChange }: {
    corpusId?: string;
    onCorpusChange?: (corpusId: string) => void;
}) {
    const queryClient = useQueryClient();
    const projectsQuery = useQuery({ queryKey: ['projects'], queryFn: ragApi.listProjects });
    const strategiesQuery = useQuery({ queryKey: ['strategies'], queryFn: ragApi.listStrategies });
    const projects = projectsQuery.data ?? [];
    const strategies = strategiesQuery.data ?? [];
    const [projectId, setProjectId] = useState('');
    const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);
    const [runCodeFilter, setRunCodeFilter] = useState('');
    const [search, setSearch] = useState('');
    const [sort, setSort] = useState<{
        key: SortKey;
        direction: 'asc' | 'desc';
    }>({ key: 'score', direction: 'desc' });
    const [runsToDelete, setRunsToDelete] = useState<string[]>([]);
    const appliedExternalCorpus = useRef<string | undefined>(undefined);
    const runsQuery = useQuery({ queryKey: ['calibration-history', projectId], queryFn: () => ragApi.listCalibrations(projectId), enabled: Boolean(projectId) });
    const runs = runsQuery.data ?? EMPTY_RUNS;
    const project = projects.find((item) => item.id === projectId);
    const strategyMap = useMemo(() => new Map(strategies.map((strategy) => [strategy.id, strategy])), [strategies]);
    const deleteRuns = useMutation({ mutationFn: (runIds: string[]) => Promise.all(runIds.map((runId) => ragApi.deleteCalibration(projectId, runId))), onSuccess: async () => { setSelectedRunIds([]); setRunsToDelete([]); await queryClient.invalidateQueries({ queryKey: ['calibration-history', projectId] }); } });
    useEffect(() => {
        const externalCorpusExists = Boolean(corpusId && projects.some((item) => item.id === corpusId));
        if (externalCorpusExists && corpusId !== appliedExternalCorpus.current) {
            appliedExternalCorpus.current = corpusId;
            setProjectId(corpusId ?? '');
            return;
        }
        if (!projectId && projects[0])
            setProjectId(projects[0].id);
    }, [corpusId, projectId, projects]);
    useEffect(() => {
        setSelectedRunIds((current) => { const valid = current.filter((id) => runs.some((run) => run.id === id)); return valid.length || !runs.length ? valid : [runs[0].id]; });
        if (runCodeFilter && !runs.some((run) => run.id === runCodeFilter))
            setRunCodeFilter('');
    }, [runCodeFilter, runs]);
    const selectedRuns = useMemo(() => runs.filter((run) => selectedRunIds.includes(run.id)), [runs, selectedRunIds]);
    const rows = useMemo<MetricRow[]>(() => {
        const strategyIds = [...new Set(selectedRuns.flatMap((run) => metricsFor(run).map((metric) => metric.strategy_id)))];
        return selectedRuns.flatMap((run, runIndex) => metricsFor(run).map((metric) => ({ run, metric, score: run.result?.recommendation?.scores[metric.strategy_id] ?? null, color: selectedRuns.length === 1 ? STRATEGY_COLORS[strategyIds.indexOf(metric.strategy_id) % STRATEGY_COLORS.length] : RUN_COLORS[runIndex % RUN_COLORS.length], shape: SHAPES[strategyIds.indexOf(metric.strategy_id) % SHAPES.length] })));
    }, [selectedRuns]);
    const reasons = useMemo(() => comparisonReasons(selectedRuns), [selectedRuns]);
    const visibleRows = useMemo(() => {
        const term = search.trim().toLocaleLowerCase('es');
        const filtered = rows.filter((row) => (runCodeFilter ? row.run.id === runCodeFilter : true) && (!term || row.run.id.toLocaleLowerCase('es').includes(term) || strategyLabel(row.metric.strategy_id, strategyMap.get(row.metric.strategy_id)?.label).toLocaleLowerCase('es').includes(term)));
        return [...filtered].sort((left, right) => { const leftValue = sortValue(left, sort.key, strategyMap); const rightValue = sortValue(right, sort.key, strategyMap); const comparison = typeof leftValue === 'string' && typeof rightValue === 'string' ? leftValue.localeCompare(rightValue, 'es') : Number(leftValue) - Number(rightValue); return sort.direction === 'asc' ? comparison : -comparison; });
    }, [rows, runCodeFilter, search, sort, strategyMap]);
    const toggleRun = (runId: string) => setSelectedRunIds((current) => current.includes(runId) ? current.filter((id) => id !== runId) : [...current, runId]);
    const setSortKey = (key: SortKey) => setSort((current) => current.key === key ? { key, direction: current.direction === 'asc' ? 'desc' : 'asc' } : { key, direction: key === 'strategy' || key === 'run' ? 'asc' : 'desc' });
    const highlightQuery = search || (runCodeFilter ? runCodeFilter.slice(-8) : '');
    if (!projectId || runsQuery.isPending || !runs.length)
        return null;
    return <section id="analytics" className="panel p-5 sm:p-6" aria-labelledby="analytics-title"><header className="flex flex-wrap items-start justify-between gap-4"><div><p className="eyebrow">Analytics de calibración</p><h2 id="analytics-title" className="mt-1 text-2xl font-bold text-ink">Reportes para decidir la estrategia RAG</h2><p className="mt-2 max-w-3xl text-sm leading-6 text-slate-600">Compare ejecuciones del mismo corpus mediante calidad, latencia, coste proxy, estabilidad y fallos.</p></div><div className="flex shrink-0 items-center gap-2"><button type="button" className="btn-quiet h-11 w-11 px-0" title="Descargar JSON" aria-label="Descargar JSON de las ejecuciones seleccionadas" disabled={!selectedRuns.length} onClick={() => downloadAnalytics(project, selectedRuns, rows, reasons)}><DownloadIcon /></button><button type="button" className="inline-flex h-11 w-11 items-center justify-center rounded-lg border border-red-300 bg-white text-red-700 transition-colors hover:border-red-700 hover:bg-red-50 disabled:cursor-not-allowed disabled:opacity-50" title="Eliminar ejecuciones seleccionadas" aria-label="Eliminar ejecuciones seleccionadas" disabled={!selectedRuns.length || deleteRuns.isPending} onClick={() => setRunsToDelete(selectedRunIds)}><TrashIcon /></button></div></header><div className="mt-5 flex flex-wrap items-end gap-3"><label className="min-w-[14rem] flex-1"><span className="field-label">Corpus</span><select aria-label="Corpus para analytics" className="field" value={projectId} onChange={(event) => { appliedExternalCorpus.current = event.target.value; setProjectId(event.target.value); onCorpusChange?.(event.target.value); }}>{projects.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label><details className="relative min-w-[18rem] flex-1 [&:not([open])>fieldset]:hidden"><span className="field-label">Ejecuciones</span><summary aria-label="Ejecuciones para comparar" className="field flex min-h-11 cursor-pointer list-none items-center justify-between gap-3 [&::-webkit-details-marker]:hidden"><span className="truncate">{selectedRuns.length ? `${selectedRuns.length} ejecuci${selectedRuns.length === 1 ? 'ón' : 'ones'} seleccionada${selectedRuns.length === 1 ? '' : 's'}` : 'Seleccione ejecuciones'}</span><svg aria-hidden="true" viewBox="0 0 24 24" className="h-4 w-4 shrink-0 fill-none stroke-current" strokeWidth="2"><path d="m6 9 6 6 6-6" strokeLinecap="round" strokeLinejoin="round"/></svg></summary><fieldset className="absolute z-20 mt-2 max-h-72 w-full overflow-y-auto rounded-xl border border-line bg-white p-3 shadow-xl" aria-label="Ejecuciones terminales"><legend className="sr-only">Ejecuciones terminales</legend>{runs.map((run) => <label key={run.id} className="flex min-h-11 cursor-pointer items-center gap-3 rounded-lg px-2 hover:bg-slate-50"><input type="checkbox" checked={selectedRunIds.includes(run.id)} onChange={() => toggleRun(run.id)}/><span className="min-w-0 flex-1"><span className="block truncate font-medium text-ink"><span className="font-mono text-primary">{runCode(run)}</span><span className="text-slate-500"> · </span>{statusLabel(run.status)}</span><span className="block truncate text-xs text-slate-500">{formatDate(run.updated_at)}</span></span></label>)}</fieldset></details></div>{selectedRuns.length ? <div className="mt-6 space-y-6" data-testid="analytics-reports" data-color-mode={selectedRuns.length === 1 ? 'strategy' : 'run'}><IncompleteNotice runs={selectedRuns} strategies={strategyMap}/>{rows.length ? <><ScatterPlot rows={rows} strategies={strategyMap}/><QualityBars rows={rows} strategies={strategyMap}/><section className="panel overflow-hidden" aria-labelledby="analytics-table-title"><div className="border-b border-line p-4"><p className="eyebrow">Matriz de evaluación</p><h3 id="analytics-table-title" className="mt-1 text-xl font-bold text-ink">Resultados completos por estrategia</h3><p className="mt-1 text-sm text-slate-600">Filtre por código o estrategia y seleccione una columna para ordenar. La privacidad se aproxima por llamadas remotas y texto externo.</p><div className="mt-4 flex flex-wrap gap-3"><label className="min-w-[16rem] flex-1"><span className="sr-only">Buscar en resultados</span><input aria-label="Buscar por código de ejecución o estrategia" className="field min-h-10 text-sm" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Buscar código o estrategia…"/></label><label className="min-w-[14rem]"><span className="sr-only">Filtrar por ejecución</span><select aria-label="Filtrar por código de ejecución" className="field min-h-10 text-sm" value={runCodeFilter} onChange={(event) => setRunCodeFilter(event.target.value)}><option value="">Todas las ejecuciones</option>{selectedRuns.map((run) => <option key={run.id} value={run.id}>{runCode(run)} · {statusLabel(run.status)}</option>)}</select></label></div></div><div className="overflow-x-auto"><table className="w-full min-w-[1480px] text-left text-xs"><thead className="bg-slate-50 text-[10px] uppercase tracking-wide text-slate-600"><tr>{TABLE_COLUMNS.map((column) => <th key={column.key} scope="col" aria-sort={sort.key === column.key ? (sort.direction === 'asc' ? 'ascending' : 'descending') : 'none'} className="px-3 py-2"><button type="button" className="inline-flex items-center gap-1 whitespace-nowrap font-semibold hover:text-primary focus:outline-none focus:ring-2 focus:ring-red-200" onClick={() => setSortKey(column.key)}>{column.label}<span aria-hidden="true" className={sort.key === column.key ? 'text-primary' : 'text-slate-400'}>{sort.key === column.key ? sort.direction === 'asc' ? '↑' : '↓' : '↕'}</span></button></th>)}</tr></thead><tbody className="divide-y divide-line">{visibleRows.map((row) => <tr key={rowKey(row)} className="hover:bg-amber-50/60"><td className="whitespace-nowrap px-3 py-2 font-mono text-primary"><Highlight value={runCode(row.run)} query={highlightQuery}/><span className="block text-[10px] text-slate-500">{statusLabel(row.run.status)}</span></td><td className="px-3 py-2 font-semibold text-ink">{strategyLabel(row.metric.strategy_id, strategyMap.get(row.metric.strategy_id)?.label)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{row.score?.toFixed(3) ?? '—'}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.correctness)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.completeness)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.recall_at_10)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.ndcg_at_10)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{milliseconds(row.metric.latency_p50_ms)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{milliseconds(row.metric.latency_p95_ms)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.failure_rate)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{percentage(row.metric.stability)}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{row.metric.cost_proxy?.toFixed(3) ?? '—'}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{row.metric.average_remote_calls?.toFixed(1) ?? '0.0'}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{Math.round(row.metric.average_tokens).toLocaleString('es-ES')}</td><td className="whitespace-nowrap px-3 py-2 font-mono">{Math.round(row.metric.external_context_chars).toLocaleString('es-ES')}</td></tr>)}</tbody></table>{!visibleRows.length ? <p role="status" className="p-4 text-sm text-slate-600">No hay resultados que coincidan con el filtro.</p> : null}</div></section></> : <p role="status" className="rounded-xl border border-dashed border-line p-4 text-sm text-slate-600">Las ejecuciones seleccionadas no contienen métricas agregadas para comparar.</p>}</div> : null}<Modal open={Boolean(runsToDelete.length)} onClose={() => { if (!deleteRuns.isPending)
        setRunsToDelete([]); }} title="Eliminar ejecución" description="Esta acción elimina el historial y las métricas de calibración seleccionadas." footer={<div className="flex w-full flex-col-reverse gap-3 sm:flex-row sm:justify-end"><button type="button" className="btn-quiet" onClick={() => setRunsToDelete([])} disabled={deleteRuns.isPending}>Cancelar</button><button type="button" className="inline-flex min-h-11 items-center justify-center rounded-lg bg-red-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-red-800 disabled:opacity-50" onClick={() => deleteRuns.mutate(runsToDelete)} disabled={deleteRuns.isPending}>{deleteRuns.isPending ? 'Eliminando…' : `Eliminar ${runsToDelete.length === 1 ? 'ejecución' : 'ejecuciones'}`}</button></div>}><p className="text-sm leading-6 text-slate-700">Se eliminarán permanentemente {runsToDelete.length === 1 ? 'la ejecución seleccionada' : `${runsToDelete.length} ejecuciones seleccionadas`} y sus métricas. Esta acción no se puede deshacer.</p>{deleteRuns.error ? <p role="alert" className="mt-3 text-sm text-red-700">{deleteRuns.error instanceof Error ? deleteRuns.error.message : 'No se pudieron eliminar las ejecuciones.'}</p> : null}</Modal></section>;
}
