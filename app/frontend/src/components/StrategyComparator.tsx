import { useState } from 'react';
import { WEIGHT_KEYS, WEIGHT_LABELS } from '../calibrationWeights';
import { reportStrategyLabel } from '../ragPipelines';
import type { CalibrationWeights, ExperimentPlan, StrategyMetrics } from '../types';

type Row = { metric: StrategyMetrics; quality: number | null; color: string; score: number | null };
export const profiles = [
  [70, 10, 10, 5, 5], [25, 55, 10, 5, 5], [25, 10, 55, 5, 5],
  [10, 5, 5, 75, 5], [10, 5, 10, 5, 70],
];
const labels = WEIGHT_KEYS.map(key => WEIGHT_LABELS[key]);
const shortNames: Record<string, string> = {
  lexical_bm25: 'BM25', hybrid_rrf: 'RRF local', hybrid_rrf_bge: 'RRF + BGE',
  hybrid_rrf_cohere: 'RRF + Cohere', agentic_search: 'Agente SQLite', agentic_dense: 'Agente Dense',
};
const points = (score: number) => score.toLocaleString('es-ES', {
  minimumFractionDigits: 2, maximumFractionDigits: 2,
});

// Normalize over the entire report, even when the radar shows just two strategies.
function inverse(values: number[]) {
  const low = Math.min(...values), high = Math.max(...values);
  return values.map(value => high === low ? 1 : 1 - (value - low) / (high - low));
}

export function comparisonMetrics(rows: Row[], weights: number[], original: boolean) {
  if (rows.length < 2 || rows.some(row => row.quality == null || !Number.isFinite(row.metric.cost_proxy))) return null;
  const latency = inverse(rows.map(row => row.metric.latency_p95_ms));
  const cost = inverse(rows.map(row => row.metric.cost_proxy!));
  const privacy = inverse(rows.map(row => row.metric.external_context_chars));
  return rows.map(({ metric, quality, color, score: savedScore }, index) => {
    const id = metric.strategy_id;
    const values = [quality!, latency[index], cost[index], privacy[index], metric.stability];
    const score = original && savedScore !== null ? savedScore
      : Number(values.reduce((sum, value, i) => sum + weights[i] * value / 100, 0).toFixed(6));
    return { id, color, values, score, dash: ['', '4 4', '10 4'][index % 3],
      name: shortNames[id] ?? reportStrategyLabel(id) };
  });
}

function position(i: number, value: number) {
  const angle = i * 2 * Math.PI / 5;
  return [240 + 153 * value * Math.sin(angle), 193 - 153 * value * Math.cos(angle)];
}

function polygon(values: number[]) {
  return values.map((v, i) => position(i, v).join(',')).join(' ');
}

type ComparisonItem = NonNullable<ReturnType<typeof comparisonMetrics>>[number];

function Radar({ items }: { items: ComparisonItem[] }) {
  const anchors = [[240, 22], [430, 133], [365, 350], [116, 350], [52, 133]];
  return <svg viewBox="0 0 480 366" role="img" className="mx-auto w-full max-w-[32rem]"
    aria-label={`Radar de estrategias. ${items.map(item => item.name).join(', ')}`}>
    {[1, .75, .5, .25].map(level => <polygon key={level} points={polygon(labels.map(() => level))}
      stroke="#cbd5e1" fill={level === 1 ? '#f8fafc' : 'none'} />)}
    {labels.map((label, i) => {
      const [x, y] = position(i, 1);
      return <g key={label}>
        <line x1="240" y1="193" x2={x} y2={y} stroke="#cbd5e1" />
        <text x={anchors[i][0]} y={anchors[i][1]} textAnchor="middle" fontSize="17" fontWeight="600" fill="#172554">{label}</text>
      </g>;
    })}
    {items.slice().reverse().map(item => <g key={item.id}>
      <polygon points={polygon(item.values)} fill={item.color} fillOpacity={items.length > 3 ? .025 : .08}
        stroke={item.color} strokeWidth="3" strokeDasharray={item.dash} strokeLinejoin="round" />
      {item.values.map((value, i) => {
        const [x, y] = position(i, value);
        return <circle key={i} cx={x} cy={y} r="4" fill={item.color} stroke="white">
          <title>{item.name} · {labels[i]} · {points(value * 100)}</title>
        </circle>;
      })}
    </g>)}
  </svg>;
}

export function StrategyComparator({ items, ranked, plan, group, multi, weights, remaining, original, onMode, onGroup, onWeights }: {
  items: ComparisonItem[];
  ranked: (ComparisonItem & { place?: number; display: string })[];
  plan: ExperimentPlan;
  group: keyof CalibrationWeights;
  multi: boolean;
  weights: number[];
  remaining: number;
  original: boolean;
  onMode: (multi: boolean) => void;
  onGroup: (key: keyof CalibrationWeights) => void;
  onWeights: (weights: number[] | null) => void;
}) {
  const [selection, setSelection] = useState<string[] | null>(null);
  const leaders = ranked.filter(item => item.place === 1);
  const second = ranked[1];
  const visible = selection ?? ranked.slice(0, Math.max(2, leaders.length)).map(item => item.id);
  const selected = ranked.filter(item => visible.includes(item.id));
  const criteria = { quality: 'Calidad agregada', latency: 'Latencia p95', cost: 'Coste proxy',
    privacy: 'Caracteres enviados a terceros', stability: 'Estabilidad' };
  return <section className="panel min-w-0 text-sm [overflow-wrap:anywhere]" aria-labelledby="comparator-title">
    <header className="border-b border-line bg-slate-50/50 p-4">
      <h3 id="comparator-title" className="text-base font-semibold text-ink">Comparador de estrategias</h3>
      <p className="mt-1 text-slate-600">Generador <strong>{plan.generator_model}</strong> · Juez <strong>{plan.judge_model}</strong></p>
    </header>
    <div className="grid gap-6 p-4 xl:grid-cols-2">
      <div className="min-w-0">
        <h4 className="font-semibold text-ink">¿En qué destaca cada estrategia?</h4>
        <p className="mt-1 text-slate-600">Cuanto más lejos del centro, mejor. La selección del radar solo cambia las líneas visibles.</p>
        <Radar items={selected} />
        <div role="group" aria-label="Estrategias visibles en el radar" className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,9.5rem),1fr))] gap-1">
          {items.map(item => {
            const checked = visible.includes(item.id);
            return <button key={item.id} type="button" aria-pressed={checked} disabled={checked && visible.length === 1}
              className="flex min-h-10 items-center gap-2 rounded-md border border-transparent px-2 text-left text-slate-600 hover:bg-slate-50 aria-pressed:border-line aria-pressed:bg-blue-50 aria-pressed:font-semibold aria-pressed:text-ink"
              onClick={() => setSelection(checked ? visible.filter(id => id !== item.id) : [...visible, item.id])}>
              <svg width="20" height="4" aria-hidden="true" className="shrink-0"><path d="M0 2H20" stroke={item.color} strokeWidth="3" strokeDasharray={item.dash} /></svg>
              {item.name}
              {checked && <span className="sr-only">{item.values.map((value, i) => ` ${labels[i]} ${points(value * 100)}`)}</span>}
            </button>;
          })}
        </div>
        {selection && <button type="button" className="mt-2 min-h-10 text-primary underline" onClick={() => setSelection(null)}>Restablecer radar</button>}
      </div>
      <div className="min-w-0">
        <div role="group" aria-label="Modo de comparación" className="grid grid-cols-2 gap-1 rounded-lg bg-slate-100 p-1">
          {['Por criterio', 'Multicriterio'].map((name, i) => <button key={name} type="button" aria-pressed={multi === Boolean(i)}
            className="min-h-11 rounded-md px-1 font-semibold text-slate-600 aria-pressed:bg-white aria-pressed:text-primary aria-pressed:shadow-sm"
            onClick={() => onMode(Boolean(i))}>{name}</button>)}
        </div>
        <p className="mt-3 text-slate-600">{multi
          ? 'Elija un perfil o ajuste los pesos para combinar las cinco métricas.'
          : 'El criterio elegido determina el 100 % de la clasificación.'}</p>
        <div role="group" aria-label="Perfiles de prioridad" className="my-3 flex flex-wrap gap-1">
          {multi && <button type="button" className="btn-quiet aria-pressed:bg-blue-100" aria-pressed={original}
            onClick={() => onWeights(null)}>Original</button>}
          {WEIGHT_KEYS.map((key, i) => <button key={key} type="button"
            aria-pressed={multi ? !original && profiles[i].every((v, j) => v === weights[j]) : group === key}
            className="min-h-10 rounded-md px-3 font-medium text-slate-700 hover:bg-slate-100 aria-pressed:bg-[#b73d2d] aria-pressed:text-white"
            onClick={() => onGroup(key)}>{labels[i]}</button>)}
        </div>
        <div role="status" className="mb-3 rounded-lg bg-slate-50 p-3 tabular-nums text-slate-700">
          {remaining ? <>Total {100 - remaining} %. {remaining > 0 ? 'Añada' : 'Reste'} {Math.abs(remaining)} puntos para calcular la clasificación.</> : !leaders.length ? 'Sin valores medidos para este criterio.' : <>
            <p className="text-xs font-medium">{multi ? original ? 'Pesos originales' : 'Simulación multicriterio' : criteria[group]} · {items.length} estrategias</p>
            {leaders.length === 1 ? <>
              <p className="my-1 text-lg font-bold text-ink">{leaders[0].name} · {leaders[0].display}</p>
              {second.place && <p>Segundo puesto · {second.name} ({second.display})
                {multi && ` · Diferencia de ${points((leaders[0].score - second.score) * 100)} puntos`}</p>}
            </> : <>
              <p className="my-1 text-lg font-bold text-ink">Primer puesto compartido · {leaders[0].display}</p>
              <p>{leaders.map(item => item.name).join(' · ')}</p>
            </>}
          </>}
        </div>
        {multi && labels.map((label, i) => <label key={label} className="grid min-h-10 grid-cols-[5.25rem_minmax(0,1fr)_3.25rem] items-center gap-2">
          {label}
          <input type="range" className="min-w-0 w-full accent-[#b73d2d]" min={0} max={100} value={weights[i]}
            aria-label={`Peso de ${label}`} aria-valuetext={`${weights[i]} %`}
            onChange={event => onWeights(weights.map((v, j) => i === j ? Number(event.target.value) : v))} />
          <span className="text-right font-semibold tabular-nums">{weights[i]} %</span>
        </label>)}
        <p className="mt-3 text-sm leading-5 text-slate-600">La tabla sigue la misma clasificación. El informe y las exportaciones conservan los valores originales.</p>
        {!remaining && selection && <ol aria-label="Clasificación de estrategias visibles" className="mt-3 divide-y divide-line">
          {selected.map(item => <li key={item.id} className="flex items-center justify-between gap-2 py-2">
            <span>{item.place ?? '—'}. {item.name}</span><strong className="tabular-nums">{item.display}</strong>
          </li>)}
        </ol>}
      </div>
    </div>
  </section>;
}
