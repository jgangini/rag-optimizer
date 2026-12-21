import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import ReactMarkdown from 'react-markdown';

import { ragApi } from '../api';
import { CalibrationAnalyticsPanel, ExperimentReportComparison, TrashIcon } from './CalibrationAnalyticsPanel';
import { Modal } from './Modal';
import { reportStrategyLabel as strategyLabel } from '../ragPipelines';
import type {
  CalibrationExperiment,
  CalibrationRequest,
  ExperimentAdvisorResponse,
  ExperimentReport,
  ParameterRecommendation,
} from '../types';

const REPORT_STATUSES = new Set(['completed', 'incomplete']);
const MAX_SELECTED_REPORTS = 3;
const MAX_ADVISOR_MESSAGE_CHARS = 500;
const ADVISOR_COMPOSER_MAX_HEIGHT = 92;

function compactJson(value: unknown): string {
  if (value === undefined || value === null) return '—';
  return typeof value === 'string' ? value : JSON.stringify(value, null, 2);
}

function experimentId(experiment: CalibrationExperiment | undefined): string {
  return experiment?.id || experiment?.experiment_id || '';
}

function defenseReports(reports: CalibrationExperiment[]) {
  const archived = reports.filter(item => item.archived && item.result?.report_label);
  for (const extension of archived) {
    const sourceId = (extension.report ?? extension.result?.report)?.provenance?.source_experiment;
    if (!sourceId) continue;
    const original = archived.find(item => experimentId(item) === sourceId && item.project_id === extension.project_id);
    if (original) return [extension, original];
  }
  return archived;
}

function campaignLabel(experiment: CalibrationExperiment): string {
  if (experiment.result?.report_label) return experiment.result.report_label;
  const corpus = experiment.corpus_name ?? experiment.project_id;
  const timestamp = experiment.updated_at ?? experiment.created_at;
  const date = timestamp ? new Date(timestamp) : null;
  if (!date || Number.isNaN(date.valueOf())) return corpus;
  const part = (value: number) => String(value).padStart(2, '0');
  return `${corpus} · ${date.getFullYear()}-${part(date.getMonth() + 1)}-${part(date.getDate())}-${part(date.getHours())}${part(date.getMinutes())}${part(date.getSeconds())}`;
}

function reportQuestionCount(experiment: CalibrationExperiment): number | null {
  if (experiment.plan?.question_ids?.length) return experiment.plan.question_ids.length;
  const policyCount = experiment.plan?.optimization_policy?.question_count;
  if (typeof policyCount === 'number') return policyCount;
  const trialCount = experiment.trials?.reduce((largest, trial) => Math.max(largest, trial.query_ids?.length ?? 0), 0) ?? 0;
  return trialCount || null;
}

function reportStrategyCount(experiment: CalibrationExperiment): number | null {
  const planned = experiment.plan?.strategies ?? experiment.plan?.strategy_ids;
  if (planned?.length) return new Set(planned).size;
  const trials = experiment.trials?.map((trial) => trial.strategy_id).filter(Boolean) ?? [];
  if (trials.length) return new Set(trials).size;
  const measured = Object.keys(experiment.report?.best_by_strategy ?? experiment.result?.report?.best_by_strategy ?? {});
  return measured.length || null;
}

function advisorMessageText(message: ExperimentAdvisorResponse): string {
  return String(message.message ?? message.answer ?? message.narrative ?? 'El asesor no devolvió texto.');
}

function formatAdvisorTimestamp(value: string | undefined): string | null {
  if (!value) return null;
  const date = new Date(value);
  if (Number.isNaN(date.valueOf())) return null;
  return new Intl.DateTimeFormat('es-PE', {
    hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
  }).format(date);
}

function markdownWithReportLabels(value: string, labels: ReadonlyMap<string, string>): string {
  return value.replace(/\brun_[a-zA-Z0-9_]+\b/g, (reportId) => {
    const label = labels.get(reportId);
    return label ? `\`${label}\`` : reportId;
  });
}

function isConvergenceStop(reason: string | null | undefined): boolean {
  const normalized = reason?.toLocaleLowerCase('es') ?? '';
  return [
    'dos campañas comparables',
    'frente pareto permaneció estable',
    'agotó el espacio válido',
    'no encontró parámetros mejores',
  ].some((fragment) => normalized.includes(fragment));
}

function guidanceItems(value: ExperimentReport['when_to_use'], strategyId: string | undefined): string[] {
  const selected = Array.isArray(value)
    ? value
    : strategyId && value && typeof value === 'object'
      ? value[strategyId]
      : undefined;
  if (!Array.isArray(selected)) return [];
  return [...new Set(selected
    .filter((item): item is string => typeof item === 'string')
    .map((item) => item.replace(/^\[[^\]]+\]\s*/, '').trim())
    .filter(Boolean))];
}

const QUESTION_TYPE_LABELS: Record<string, string> = {
  basic: 'Básica',
  completeness: 'Exhaustividad',
  conflicting_info: 'Información contradictoria',
  constrained: 'Con restricciones',
  high_level: 'Visión general',
  info_not_found: 'Información ausente',
  miscellaneous: 'Miscelánea',
  comparison: 'Comparación',
  fact: 'Factual',
  intra_document_reasoning: 'Razonamiento dentro del documento',
  multi_hop: 'Razonamiento multietapa',
  'multi-hop': 'Razonamiento multietapa',
  project_related: 'Relacionada con el proyecto',
  semantic: 'Semántica',
  unknown: 'Sin clasificar',
};

const EVIDENCE_LABELS: Record<string, string> = {
  descriptive: 'Muestra evaluada',
  insufficient: 'Muestra evaluada',
  supported: 'Con respaldo estadístico',
};

function finiteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function qualityInterval(report: ExperimentReport): [number, number] | null {
  const interval = report.comparison?.ci95;
  if (!Array.isArray(interval) || interval.length !== 2) return null;
  const lower = finiteNumber(interval[0]);
  const upper = finiteNumber(interval[1]);
  return lower !== null && upper !== null && lower <= upper ? [lower, upper] : null;
}

function ValidationInterval({ report, points = false }: { report: ExperimentReport; points?: boolean }) {
  const interval = qualityInterval(report);
  const comparison = report.comparison;
  if (!interval || !comparison) return null;
  const finalists = [comparison.candidate_id, comparison.alternative_candidate_id].map(
    (id) => typeof id === 'string' ? report.metrics_by_candidate?.[id]?.strategy_id : undefined,
  );
  const delta = finiteNumber(comparison.paired_quality_delta);
  const count = finiteNumber(comparison.paired_queries);
  const format = (value: number) => points
    ? (value * 100).toLocaleString('es-ES', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
    : value.toLocaleString('es-ES', { maximumSignificantDigits: 6 });
  return <div className="mt-3 border-t border-line pt-3 text-sm leading-6 text-slate-700">
    <p className="font-semibold">{points ? 'Diferencia de calidad media en puntos sobre 100' : 'Diferencia de calidad en validación (escala de 0 a 1)'}</p>
    {finalists[0] && finalists[1] && <p>{strategyLabel(finalists[0])} menos {strategyLabel(finalists[1])}</p>}
    <p className="flex flex-wrap gap-x-5 tabular-nums">
      {delta !== null && <span>Diferencia media {format(delta)}</span>}
      <strong>IC del 95 % [{format(interval[0])} a {format(interval[1])}]</strong>
      {count !== null && count > 0 && <span>{count} preguntas emparejadas</span>}
    </p>
  </div>;
}

function inconclusiveExplanation(report: ExperimentReport): string {
  const interval = qualityInterval(report);
  if (report.comparison?.ci95 == null) {
    return 'No se calculó un intervalo de confianza para esta ejecución. Las métricas describen la muestra evaluada.';
  }
  if (!interval) {
    return 'No hay un intervalo de confianza válido en el informe. Las métricas describen la muestra evaluada.';
  }
  const [lower, upper] = interval;
  if (lower <= 0 && upper >= 0) {
    return 'El intervalo de confianza incluye cero. Estas preguntas no permiten confirmar una ventaja de calidad de un finalista sobre el otro.';
  }
  return report.executive_recommendation
    ?? 'El intervalo de confianza excluye el empate, pero la validación no respalda una recomendación definitiva.';
}

function questionTypeLabel(value: string): string {
  const translated = QUESTION_TYPE_LABELS[value];
  if (translated) return translated;
  const humanized = value.replace(/[_-]+/g, ' ').trim();
  return humanized ? `${humanized[0].toLocaleUpperCase('es')}${humanized.slice(1)}` : 'Sin clasificar';
}

function questionTypeRows(report: ExperimentReport, details: NonNullable<CalibrationExperiment['result']>['question_details']) {
  return Object.entries(report.by_question_type ?? {}).map(([questionType, summary]) => {
    const detail = details?.[questionType];
    const queryCount = finiteNumber(summary.query_count);
    const observationCount = finiteNumber(summary.observation_count);
    const failureCount = finiteNumber(summary.failure_count);
    const successfulCount = finiteNumber(summary.successful_observation_count)
      ?? (observationCount !== null && failureCount !== null ? observationCount - failureCount : null);
    const observedCandidateId = typeof summary.observed_candidate_id === 'string' ? summary.observed_candidate_id : null;
    const observedStrategyId = observedCandidateId ? report.metrics_by_candidate?.[observedCandidateId]?.strategy_id : undefined;
    const recommendedStrategyId = typeof summary.recommended_strategy_id === 'string' ? summary.recommended_strategy_id : null;
    const strategies = recommendedStrategyId ? [recommendedStrategyId]
      : detail?.strategies ?? summary.observed_strategy_ids ?? (observedStrategyId ? [observedStrategyId] : []);
    return {
      questionType,
      label: questionTypeLabel(questionType),
      queryCount,
      observationCount,
      successfulCount,
      failureCount,
      failureRate: finiteNumber(summary.failure_rate),
      score: finiteNumber(detail?.score),
      failures: detail?.failures,
      evidence: detail ? (queryCount === 1 ? 'Caso individual' : 'Descriptivo')
        : EVIDENCE_LABELS[String(summary.evidence_level ?? '')] ?? 'Muestra evaluada',
      strategies,
      result: recommendedStrategyId ? 'Recomendada'
        : strategies.length > 1 ? 'Empate observado'
        : summary.eligible_strategy_count === 1 ? 'Única con métricas válidas'
        : strategies.length ? 'Mayor puntuación observada'
        : summary.eligible_strategy_count === 0 ? 'Sin métricas válidas bajo las restricciones'
        : 'Comparación por tipo no disponible en este reporte',
    };
  }).sort((left, right) => left.label.localeCompare(right.label, 'es'));
}

function sensitivitySummary(value: ExperimentReport['sensitivity']) {
  if (!value || Array.isArray(value)) return null;
  const numberRecord = (candidate: unknown) => Object.fromEntries(
    candidate && typeof candidate === 'object' && !Array.isArray(candidate)
      ? Object.entries(candidate).filter((entry): entry is [string, number] => typeof entry[1] === 'number' && Number.isFinite(entry[1]))
      : [],
  );
  const winnerCounts = numberRecord(value.winner_counts);
  const winnerShares = numberRecord(value.winner_share);
  const scenarios = typeof value.scenarios === 'number' && Number.isFinite(value.scenarios) ? value.scenarios : null;
  const candidateIds = [...new Set([...Object.keys(winnerCounts), ...Object.keys(winnerShares)])];
  if (!candidateIds.length) return null;
  return {
    robustCandidateId: typeof value.robust_candidate_id === 'string' ? value.robust_candidate_id : null,
    scenarios,
    step: typeof value.step === 'number' && Number.isFinite(value.step) ? value.step : null,
    rows: candidateIds.map((candidateId) => ({
      candidateId,
      wins: winnerCounts[candidateId] ?? null,
      share: winnerShares[candidateId] ?? (scenarios && winnerCounts[candidateId] !== undefined ? winnerCounts[candidateId] / scenarios : null),
    })).sort((left, right) => (right.share ?? -1) - (left.share ?? -1) || left.candidateId.localeCompare(right.candidateId)),
  };
}

export function ReportView({ report, experiment }: { report: ExperimentReport | null | undefined; experiment: CalibrationExperiment }) {
  if (!report) return <p className="text-sm text-slate-600">El informe se habilitará al terminar el análisis.</p>;
  const summary = report.executive_recommendation ?? report.summary ?? report.narrative;
  const pareto = report.pareto_front ?? [];
  const paretoNames = pareto.map(item => {
    const id = typeof item === 'string' ? item : item.candidate_id;
    const strategy = typeof id === 'string' && report.metrics_by_candidate?.[id]?.strategy_id;
    return strategy ? strategyLabel(strategy) : null;
  }).filter((name): name is string => Boolean(name));
  const showNames = paretoNames.length === pareto.length && paretoNames.length <= 3;
  const sensitivity = report.weight_sensitivity ?? report.sensitivity;
  const sensitivityData = sensitivitySummary(sensitivity);
  const recommended = report.recommended_strategy_id ?? report.recommended_strategy;
  const ranked = Object.entries(report.scores_by_candidate ?? {})
    .flatMap(([id, score]) => {
      const strategy = report.metrics_by_candidate?.[id]?.strategy_id;
      const selected = strategy && report.best_by_strategy?.[strategy];
      return strategy && (!selected || selected === id) && Number.isFinite(score) ? [{ strategy, score }] : [];
    })
    .sort((a, b) => b.score - a.score);
  const leaders = ranked.filter(item => item.score === ranked[0].score);
  const names = [...new Set(leaders.map(item => item.strategy))];
  const guidanceStrategy = recommended ?? (names.length === 1 ? names[0] : undefined);
  const points = (score: number) => (score * 100).toLocaleString('es-ES', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const reference = experiment.result?.report_label;
  const paired = report.comparison?.paired_queries;
  const observations = report.provenance?.observations;
  const successes = report.provenance?.successful;
  const whenToUse = guidanceItems(report.when_to_use, guidanceStrategy);
  const whenToAvoid = guidanceItems(report.when_to_avoid, guidanceStrategy);
  const details = experiment.result?.question_details;
  const questionTypes = questionTypeRows(report, details);

  return <div className="space-y-5">
      <section className="w-full rounded-xl border border-line bg-slate-50 p-4" aria-labelledby="agentic-executive-recommendation">
        <p id="agentic-executive-recommendation" className="eyebrow">Recomendación ejecutiva</p>
        <div className="mt-2 space-y-2 text-sm leading-6 text-slate-700">
          {leaders.length > 0 && <h3 className="text-xl font-bold text-ink">
            {names.map((id) => strategyLabel(id)).join(' y ')} {names.length === 1 ? 'lidera' : 'empatan en'} la puntuación global con {points(leaders[0].score)} de 100
          </h3>}
          {reference && typeof observations === 'number' && typeof successes === 'number' && typeof paired === 'number' && <p>
            {String(paired)} preguntas comparadas y {Array.isArray(report.provenance?.pilot) ? report.provenance.pilot.length : 0} de piloto.
            {' '}{successes.toLocaleString('es-CO')} de {observations.toLocaleString('es-CO')} evaluaciones completadas. Los {observations - successes} fallos cuentan como cero.
          </p>}
          {reference && experiment.plan?.tuning_query_ids?.length && typeof paired === 'number' ? <p>El ajuste utilizó {experiment.plan.tuning_query_ids.length} preguntas. Se reservaron {paired} para comparar la calidad de los dos finalistas.</p> : null}
          {report.inconclusive ? <p role="status">{inconclusiveExplanation(report)}</p>
            : summary ? <ReactMarkdown>{String(summary)}</ReactMarkdown> : !leaders.length && <p>Sin recomendación ejecutiva.</p>}
          <ValidationInterval report={report} points={Boolean(reference)} />
          {!reference && guidanceStrategy && (whenToUse.length || whenToAvoid.length) ? <div className="mt-4 space-y-2 border-t border-line pt-4">
            <p className="font-semibold">Criterios prácticos para {strategyLabel(guidanceStrategy)}</p>
            {whenToUse.length ? <p><strong>Cuándo usar:</strong> {whenToUse.join(' ')}</p> : null}
            {whenToAvoid.length ? <p><strong>Cuándo evitar:</strong> {whenToAvoid.join(' ')}</p> : null}
          </div> : null}
        </div>
      </section>

    {report.use_case_context?.origin === 'inferred' ? <p role="status" className="rounded-xl border border-blue-200 bg-blue-50 p-4 text-sm text-blue-950">Caso ilustrativo inferido; no representa un requisito declarado por el usuario.</p> : null}
    {isConvergenceStop(report.stop_reason) && !report.next_recommendation ? <section className="rounded-xl border border-emerald-200 bg-emerald-50 p-4"><h3 className="font-semibold text-emerald-950">No se recomienda otra prueba</h3><p className="mt-1 text-sm leading-6 text-emerald-950">{report.stop_reason}</p></section> : null}

    <ExperimentReportComparison experiment={experiment} report={report} />

    {(pareto.length > 0 || sensitivityData) && <details key={experimentId(experiment)} className="panel overflow-hidden">
      <summary className="cursor-pointer p-4 text-sm font-semibold text-ink hover:bg-slate-50 focus-visible:outline-offset-[-3px]">
        {sensitivityData ? 'Sensibilidad a los pesos' : 'Frente de Pareto'}
        {sensitivityData && <span className="font-normal text-slate-600"> · ¿Qué cambia al variar las prioridades?</span>}
      </summary>
      <div className="border-t border-line p-4">
        {sensitivityData && <p id="agentic-sensitivity-description" className="text-sm leading-6 text-slate-600">
          {sensitivityData.scenarios !== null ? `En ${sensitivityData.scenarios.toLocaleString('es-CO')} escenarios se variaron` : 'Se variaron'} los pesos de calidad, latencia, coste, privacidad y estabilidad{typeof sensitivityData.step === 'number' ? ` en pasos de ${Number((sensitivityData.step * 100).toFixed(2))} puntos porcentuales` : ''}.
          {' '}La frecuencia indica en qué porcentaje de escenarios quedó primera cada configuración.
        </p>}
        {sensitivityData && <div className="report-breakdown mt-3 rounded-lg border border-line">
          <table className="w-full text-left text-sm" aria-describedby="agentic-sensitivity-description">
            <caption className="sr-only">Sensibilidad del resultado al variar los pesos</caption>
            <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-600">
              <tr>
                <th scope="col" className="px-3 py-2">Estrategia</th>
                <th scope="col" className="px-3 py-2 text-right">Primeros puestos</th>
                <th scope="col" className="px-3 py-2 text-right">Frecuencia</th>
                <th scope="col" className="px-3 py-2">Resultado</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {sensitivityData.rows.map(({ candidateId, wins, share }) => {
                const strategyId = report.metrics_by_candidate?.[candidateId]?.strategy_id;
                const robust = candidateId === sensitivityData.robustCandidateId;
                return <tr key={candidateId}>
                  <th scope="row" className="px-3 py-3 font-normal">
                    <span className="block font-semibold text-ink" title={candidateId}>{strategyId ? strategyLabel(strategyId) : candidateId}</span>
                  </th>
                  <td data-label="Primeros puestos" className="px-3 py-3 text-right tabular-nums text-slate-700">{wins === null ? '—' : wins.toLocaleString('es-CO')}</td>
                  <td data-label="Frecuencia" className="px-3 py-3 text-right tabular-nums text-slate-700">{share === null ? '—' : share.toLocaleString('es-ES', { style: 'percent', maximumFractionDigits: 1 })}</td>
                  <td data-label="Resultado" className="px-3 py-3">{robust ? <span className="inline-flex rounded-full bg-emerald-100 px-2 py-1 text-xs font-semibold text-emerald-800">Más robusta</span> : <span aria-label="Sin distinción">—</span>}</td>
                </tr>;
              })}
            </tbody>
          </table>
        </div>}
        {pareto.length > 0 && <p className={`text-sm leading-6 text-slate-600 ${sensitivityData ? 'mt-3' : ''}`}>
          <strong className="text-ink">Frente de Pareto</strong>
          {' · '}{pareto.length} {pareto.length === 1 ? 'configuración' : 'configuraciones'}
          {showNames ? ` (${paretoNames.join(', ')})` : ''}.
          {' '}Ninguna otra opción evaluada mejora un criterio sin empeorar al menos otro.
        </p>}
      </div>
    </details>}
    {report.by_question_type !== undefined ? <section className="panel overflow-hidden" aria-labelledby="agentic-question-type-title">
      <header className="border-b border-line bg-slate-50/50 p-4">
        <h3 id="agentic-question-type-title" className="field-label">Resultados y fallos por tipo de pregunta</h3>
        <p id="agentic-question-type-description" className="text-sm leading-6 text-slate-600">
          {details ? <>
            {experiment.plan?.tuning_query_ids?.length
              ? 'Se reconstruyó el resultado de las 22 preguntas de ajuste con 36 configuraciones por pregunta. Las 8 reservadas se evaluaron aparte. Un caso individual describe solo esa pregunta.'
              : 'Se compararon las nueve estrategias en 490 preguntas. Las 10 del piloto se evaluaron aparte.'}
            {' '}La puntuación sobre 100 usa los pesos originales y se calcula dentro de cada tipo.
          </> : 'Compare las estrategias de cada tipo de pregunta según los pesos y restricciones del experimento. El resultado observado describe las preguntas evaluadas.'}
        </p>
      </header>
      {questionTypes.length ? <div className="p-4">
        <div className="report-breakdown rounded-lg border border-line">
          <table className="w-full text-left text-sm" aria-describedby="agentic-question-type-description">
            <caption className="sr-only">Resultados y fallos por tipo de pregunta</caption>
            <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-600">
              <tr>
                <th scope="col" className="px-3 py-2">Tipo de pregunta</th>
                <th scope="col" className="px-3 py-2 text-right">Preguntas</th>
                <th scope="col" className="px-3 py-2 text-right">Evaluaciones</th>
                <th scope="col" className="px-3 py-2 text-right">Sin fallos</th>
                <th scope="col" className="px-3 py-2 text-right">Fallos</th>
                <th scope="col" className="px-3 py-2">Alcance</th>
                <th scope="col" className="px-3 py-2">{details ? 'Mejor estrategia' : 'Resultado observado'}</th>
                {details && <th scope="col" className="px-3 py-2 text-right">Puntuación</th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {questionTypes.map((row) => <tr key={row.questionType}>
                <th scope="row" className="px-3 py-3 font-semibold text-ink">{row.label}</th>
                <td data-label="Preguntas" className="px-3 py-3 text-right tabular-nums">{row.queryCount ?? <span aria-label="No disponible">—</span>}</td>
                <td data-label="Evaluaciones" className="px-3 py-3 text-right tabular-nums">{row.observationCount ?? <span aria-label="No disponible">—</span>}</td>
                <td data-label="Sin fallos" className="px-3 py-3 text-right tabular-nums text-emerald-800">{row.successfulCount ?? <span aria-label="No disponible">—</span>}</td>
                <td data-label="Fallos" className="px-3 py-3 text-right tabular-nums">
                  {row.failureCount === null ? <span aria-label="No disponible">—</span> : <>
                    <span className={row.failureCount ? 'font-semibold text-rose-700' : 'text-emerald-800'}>{row.failureCount}</span>
                    {row.failureRate !== null ? <span className="ml-1 text-xs text-slate-500">({row.failureRate.toLocaleString('es-ES', { style: 'percent', maximumFractionDigits: 1 })})</span> : null}
                    {row.failures?.length ? <details className="mt-1 text-xs leading-5">
                      <summary aria-label={`Ver motivo de los fallos en ${row.label}`} className="cursor-pointer font-semibold text-primary underline underline-offset-2">Ver motivo</summary>
                      <ul className="max-w-56 text-left">{row.failures.map(failure => <li key={failure.strategy + failure.reason}>
                        {strategyLabel(failure.strategy)} · {failure.count} por {failure.reason === 'token_budget' ? 'límite de tokens' : 'motivo sin clasificar'}
                      </li>)}</ul>
                    </details> : null}
                  </>}
                </td>
                <td data-label="Alcance" className="px-3 py-3"><span className="inline-flex rounded-full bg-slate-100 px-2 py-1 text-xs font-semibold text-slate-700">{row.evidence}</span></td>
                <td data-label={details ? 'Mejor estrategia' : 'Resultado observado'} className="px-3 py-3">
                  {row.strategies.length ? <span className="block font-semibold text-ink">{row.strategies.map((id) => strategyLabel(id)).join(' · ')}</span> : null}
                  {(!details || row.strategies.length !== 1) && <span className="block text-xs text-slate-600">{row.result}</span>}
                </td>
                {details && <td data-label="Puntuación" className="px-3 py-3 text-right font-semibold tabular-nums">{row.score === null ? '—' : points(row.score)}</td>}
              </tr>)}
            </tbody>
          </table>
        </div>
      </div> : <p role="status" className="p-4 text-sm text-slate-600">Este reporte no contiene resultados desglosados por tipo de pregunta.</p>}
    </section> : null}
  </div>;
}

export function AgenticCalibrationAnalyticsPanel({
  onRecommendationsApplied,
  preferredExperimentId,
}: {
  onRecommendationsApplied?: (projectId: string, calibration: CalibrationRequest) => void;
  preferredExperimentId?: string | null;
} = {}) {
  const queryClient = useQueryClient();
  const panelRef = useRef<HTMLElement>(null);
  const chatRef = useRef<HTMLElement>(null);
  const chatLauncherRef = useRef<HTMLButtonElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const appliedPreferredSelection = useRef('');
  const selectedExperimentIdRef = useRef('');
  const [selectedId, setSelectedId] = useState('');
  const [selectedReportIds, setSelectedReportIds] = useState<string[]>([]);
  const [analyticsVisible, setAnalyticsVisible] = useState(false);
  const [chatExpanded, setChatExpanded] = useState(false);
  const [message, setMessage] = useState('');
  const [localMessages, setLocalMessages] = useState<Record<string, ExperimentAdvisorResponse[]>>({});
  const [reportToDelete, setReportToDelete] = useState('');
  const [clearChatDialogOpen, setClearChatDialogOpen] = useState(false);
  const [recommendationDialogOpen, setRecommendationDialogOpen] = useState(false);
  const [selectedRecommendationIds, setSelectedRecommendationIds] = useState<string[]>([]);
  const dismissedRecommendationReports = useRef(new Set<string>());
  const experimentsQuery = useQuery({ queryKey: ['calibration-experiments'], queryFn: ragApi.listCalibrationExperiments });
  const allReports = useMemo(
    () => (experimentsQuery.data ?? []).filter((experiment) => REPORT_STATUSES.has(experiment.status)),
    [experimentsQuery.data],
  );
  const references = useMemo(() => defenseReports(allReports), [allReports]);
  const experiments = useMemo(() => references.length
    ? allReports.filter(item => !item.archived && experimentId(item) === preferredExperimentId)
    : allReports, [allReports, preferredExperimentId, references]);
  const showingReferences = references.length > 0 && !experiments.some(item => experimentId(item) === selectedId);
  const reportLabels = useMemo(() => {
    const labels = new Map<string, string>();
    experiments.forEach((item) => {
      const id = experimentId(item);
      const label = campaignLabel(item);
      labels.set(id, label);
      if (id && !id.startsWith('run_')) labels.set(`run_${id}`, label);
    });
    return labels;
  }, [experiments]);
  const available = showingReferences ? references : experiments;
  const selectedExperiment = available.find((experiment) => experimentId(experiment) === selectedId) ?? available[0];
  const selectedExperimentId = experimentId(selectedExperiment);
  const activeReportIds = useMemo(() => [...new Set([selectedExperimentId, ...selectedReportIds])]
    .filter((id) => id && experiments.some((item) => experimentId(item) === id))
    .slice(0, MAX_SELECTED_REPORTS), [experiments, selectedExperimentId, selectedReportIds]);
  const selectedReports = useMemo(() => activeReportIds
    .map((id) => experiments.find((item) => experimentId(item) === id))
    .filter((item): item is CalibrationExperiment => Boolean(item)), [activeReportIds, experiments]);
  selectedExperimentIdRef.current = selectedExperimentId;
  const experimentQuery = useQuery({
    queryKey: ['calibration-experiment', selectedExperimentId],
    queryFn: () => ragApi.getCalibrationExperiment(selectedExperimentId),
    enabled: Boolean(selectedExperimentId),
  });
  const experiment = experimentQuery.data ?? selectedExperiment;
  const reportQuery = useQuery({
    queryKey: ['calibration-experiment-report', selectedExperimentId],
    queryFn: () => ragApi.getCalibrationExperimentReport(selectedExperimentId, 'json'),
    enabled: Boolean(selectedExperimentId),
    retry: false,
  });
  const report = reportQuery.data ?? experiment?.report ?? experiment?.result?.report;
  const recommendations = useMemo(() => {
    const values = [...(report?.parameter_recommendations ?? [])];
    if (report?.next_recommendation && !values.some((item) => item.recommendation_id === report.next_recommendation?.recommendation_id)) values.push(report.next_recommendation);
    return values.filter((item) => item.status !== 'applied'
      && item.status !== 'rejected'
      && JSON.stringify(item.current_parameters) !== JSON.stringify(item.proposed_parameters));
  }, [report]);
  const advisor = useMutation({
    mutationFn: ({ experimentId: targetId, advisorMessage, reportIds }: { experimentId: string; advisorMessage: string; reportIds: string[] }) => ragApi.sendCalibrationExperimentAdvisorMessage(targetId, { message: advisorMessage, report_ids: reportIds }),
    onSuccess: (response, { experimentId: targetId }) => {
      setLocalMessages((current) => ({ ...current, [targetId]: [...(current[targetId] ?? []), response] }));
      if (selectedExperimentIdRef.current === targetId) setMessage('');
      void queryClient.invalidateQueries({ queryKey: ['calibration-experiment', targetId] });
    },
  });
  const advisorDecision = useMutation({
    mutationFn: async ({ experimentId: targetId, proposalId, decision }: { experimentId: string; proposalId: string; decision: 'approve' | 'reject' }) => {
      const response = await ragApi.sendCalibrationExperimentAdvisorMessage(targetId, { proposal_id: proposalId, decision });
      const projectId = experiments.find((item) => experimentId(item) === targetId)?.project_id;
      const calibration = decision === 'approve' && projectId
        ? await ragApi.getCalibrationConfig(projectId).catch(() => null)
        : null;
      return { response, calibration, projectId, experimentId: targetId };
    },
    onSuccess: ({ response, calibration, projectId, experimentId: targetId }) => {
      setLocalMessages((current) => ({ ...current, [targetId]: [...(current[targetId] ?? []), response] }));
      if (calibration && projectId) {
        queryClient.setQueryData(['calibration-config', projectId], calibration);
        onRecommendationsApplied?.(projectId, calibration);
      }
      if (projectId) void queryClient.invalidateQueries({ queryKey: ['calibration-config', projectId] });
      void queryClient.invalidateQueries({ queryKey: ['calibration-experiment', targetId] });
    },
  });
  const clearAdvisorMessages = useMutation({
    mutationFn: (targetId: string) => ragApi.clearCalibrationExperimentAdvisorMessages(targetId),
    onSuccess: (_response, targetId) => {
      setLocalMessages((current) => {
        const nextMessages = { ...current };
        delete nextMessages[targetId];
        return nextMessages;
      });
      queryClient.setQueryData<CalibrationExperiment>(['calibration-experiment', targetId], (current) => current
        ? { ...current, advisor_messages: [] }
        : current);
      setMessage('');
      setClearChatDialogOpen(false);
    },
  });
  const applyRecommendations = useMutation({
    mutationFn: (recommendationIds: string[]) => ragApi.applyCalibrationExperimentRecommendations(selectedExperimentId, recommendationIds),
    onSuccess: (response) => {
      const projectId = selectedExperiment?.project_id;
      if (projectId) {
        queryClient.setQueryData(['calibration-config', projectId], response.calibration);
        onRecommendationsApplied?.(projectId, response.calibration);
      }
      dismissedRecommendationReports.current.add(selectedExperimentId);
      setRecommendationDialogOpen(false);
      setSelectedRecommendationIds([]);
      void queryClient.invalidateQueries({ queryKey: ['calibration-experiment-report', selectedExperimentId] });
      void queryClient.invalidateQueries({ queryKey: ['calibration-experiment', selectedExperimentId] });
    },
  });
  const deleteReport = useMutation({
    mutationFn: (targetId: string) => ragApi.deleteCalibrationExperiment(targetId),
    onSuccess: async (_response, targetId) => {
      const remaining = experiments.filter((item) => experimentId(item) !== targetId);
      const deletedIndex = experiments.findIndex((item) => experimentId(item) === targetId);
      const selectedRemaining = activeReportIds.filter((id) => id !== targetId && remaining.some((item) => experimentId(item) === id));
      const nextId = selectedRemaining[0] ?? experimentId(remaining[Math.min(deletedIndex, remaining.length - 1)]);
      setSelectedId(nextId);
      setSelectedReportIds(selectedRemaining.length ? selectedRemaining : nextId ? [nextId] : []);
      setMessage('');
      setChatExpanded(false);
      setLocalMessages((current) => {
        const nextMessages = { ...current };
        delete nextMessages[targetId];
        return nextMessages;
      });
      setReportToDelete('');
      queryClient.setQueryData<CalibrationExperiment[]>(['calibration-experiments'], (current) => current?.filter((item) => experimentId(item) !== targetId));
      queryClient.removeQueries({ queryKey: ['calibration-experiment', targetId], exact: true });
      queryClient.removeQueries({ queryKey: ['calibration-experiment-report', targetId], exact: true });
      await queryClient.invalidateQueries({ queryKey: ['calibration-experiments'] });
    },
  });

  useEffect(() => {
    if (preferredExperimentId && appliedPreferredSelection.current !== preferredExperimentId
      && experiments.some((item) => experimentId(item) === preferredExperimentId)) {
      appliedPreferredSelection.current = preferredExperimentId;
      setSelectedId(preferredExperimentId);
      setSelectedReportIds([preferredExperimentId]);
      return;
    }
    if (showingReferences) return;
    if (selectedExperiment && !selectedId) {
      const initialId = experimentId(selectedExperiment);
      setSelectedId(initialId);
      setSelectedReportIds(initialId ? [initialId] : []);
      return;
    }
    if (selectedId && !experiments.some((experiment) => experimentId(experiment) === selectedId)) {
      const fallbackId = experimentId(experiments[0]);
      setSelectedId(fallbackId);
      setSelectedReportIds(fallbackId ? [fallbackId] : []);
      return;
    }
    if (selectedExperimentId) {
      setSelectedReportIds((current) => {
        const valid = [...new Set(current)].filter((id) => experiments.some((item) => experimentId(item) === id && item.project_id === selectedExperiment?.project_id));
        const next = [selectedExperimentId, ...valid.filter((id) => id !== selectedExperimentId)].slice(0, MAX_SELECTED_REPORTS);
        return next.length === current.length && next.every((id, index) => id === current[index]) ? current : next;
      });
    }
  }, [experiments, preferredExperimentId, selectedExperiment, selectedExperimentId, selectedId, showingReferences]);
  useEffect(() => {
    const panel = panelRef.current;
    if (!panel) return;
    if (typeof IntersectionObserver === 'undefined') {
      setAnalyticsVisible(true);
      return;
    }
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting && (chatRef.current?.contains(document.activeElement) || chatLauncherRef.current === document.activeElement)) panel.focus({ preventScroll: true });
      setAnalyticsVisible(entry.isIntersecting);
    }, { threshold: 0 });
    observer.observe(panel);
    return () => observer.disconnect();
  }, [selectedExperimentId]);
  useEffect(() => {
    setMessage('');
  }, [selectedExperimentId]);
  useEffect(() => {
    if (!analyticsVisible) setChatExpanded(false);
  }, [analyticsVisible]);
  useEffect(() => {
    const input = composerRef.current;
    if (!input) return;
    input.style.height = 'auto';
    input.style.height = `${Math.max(32, Math.min(input.scrollHeight, ADVISOR_COMPOSER_MAX_HEIGHT))}px`;
  }, [message]);
  useEffect(() => {
    if (experiment?.archived) {
      setRecommendationDialogOpen(false);
      return;
    }
    if (!selectedExperimentId || !recommendations.length || dismissedRecommendationReports.current.has(selectedExperimentId)) return;
    setSelectedRecommendationIds([]);
    setRecommendationDialogOpen(true);
  }, [recommendations, selectedExperimentId, experiment?.archived]);

  const messages = useMemo(() => {
    const byKey = new Map<string, ExperimentAdvisorResponse>();
    [...(experiment?.advisor_messages ?? []), ...(localMessages[selectedExperimentId] ?? [])].forEach((item) => {
      const key = item.event_id || item.proposal_id || `${item.role ?? 'assistant'}:${advisorMessageText(item)}`;
      byKey.set(key, item);
    });
    return [...byKey.values()];
  }, [experiment?.advisor_messages, localMessages, selectedExperimentId]);
  const downloadReport = async (format: 'json' | 'markdown') => {
    const content = format === 'json'
      ? JSON.stringify(await ragApi.getCalibrationExperimentReport(selectedExperimentId, 'json'), null, 2)
      : await ragApi.getCalibrationExperimentReportMarkdown(selectedExperimentId);
    const objectUrl = URL.createObjectURL(new Blob([content], { type: format === 'json' ? 'application/json' : 'text/markdown' }));
    const anchor = document.createElement('a');
    anchor.href = objectUrl;
    anchor.download = `calibration-experiment-${selectedExperimentId}.${format === 'json' ? 'json' : 'md'}`;
    anchor.click();
    URL.revokeObjectURL(objectUrl);
  };
  const sendMessage = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = message.trim();
    if (trimmed && selectedExperimentId && !experiment?.archived) advisor.mutate({ experimentId: selectedExperimentId, advisorMessage: trimmed, reportIds: activeReportIds });
  };
  const toggleReport = (targetId: string, checked: boolean) => {
    const target = experiments.find((item) => experimentId(item) === targetId);
    if (!target) return;
    if (checked) {
      if (activeReportIds.includes(targetId)) return;
      if (selectedExperiment && target.project_id !== selectedExperiment.project_id) {
        setSelectedId(targetId);
        setSelectedReportIds([targetId]);
      } else if (activeReportIds.length < MAX_SELECTED_REPORTS) {
        setSelectedReportIds([...activeReportIds, targetId]);
      }
    } else {
      if (activeReportIds.length === 1) return;
      const next = activeReportIds.filter((id) => id !== targetId);
      setSelectedReportIds(next);
      if (targetId === selectedExperimentId) setSelectedId(next[0] ?? '');
    }
    setMessage('');
  };
  const showPrimaryReport = (targetId: string) => {
    if (!activeReportIds.includes(targetId) || targetId === selectedExperimentId) return;
    setSelectedId(targetId);
    setMessage('');
  };
  const dismissRecommendations = () => {
    dismissedRecommendationReports.current.add(selectedExperimentId);
    setRecommendationDialogOpen(false);
    setSelectedRecommendationIds([]);
  };
  const chatVisible = analyticsVisible && Boolean(selectedExperimentId);
  const expandedChatVisible = chatVisible && chatExpanded;
  const chatInertProps = expandedChatVisible ? {} : ({ inert: '' } as Record<string, string>);
  const chatLauncherInertProps = chatVisible ? {} : ({ inert: '' } as Record<string, string>);
  const deletingReport = experiments.find((item) => experimentId(item) === reportToDelete);
  const comparativeChat = activeReportIds.length > 1;
  const chatScopeCopy = comparativeChat
    ? `${activeReportIds.length} reportes seleccionados. El chat puede compararlos; el reporte principal es el que se muestra en Analytics.`
    : '1 reporte seleccionado. El chat responderá sobre este informe.';

  if (!experimentsQuery.isPending && !experimentsQuery.isError && !allReports.length) return null;

  return <>
    <section ref={panelRef} id="agentic-analytics" className="panel p-5 sm:p-6" aria-labelledby="agentic-analytics-title" tabIndex={-1}>
      <header className="grid items-start gap-4 sm:grid-cols-[minmax(0,1fr)_auto]">
        <div>
          <p className="eyebrow">Analytics de calibración</p>
          <h2 id="agentic-analytics-title" className="mt-1 text-2xl font-bold text-ink">Reportes</h2>
        </div>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="btn-quiet" disabled={!report} onClick={() => void downloadReport('json')}>Exportar JSON</button>
          <button type="button" className="btn-quiet" disabled={!report} onClick={() => void downloadReport('markdown')}>Exportar Markdown</button>
        </div>
        {!showingReferences && <p className="w-full text-sm leading-6 text-slate-600 sm:col-span-2">El intervalo de confianza se muestra cuando se ha calculado y compara la calidad de los finalistas.</p>}
        {showingReferences && <div className="min-w-0 sm:col-span-2">
          <label className="field-label" htmlFor="analytics-reference-report">Informe de referencia</label>
          <select id="analytics-reference-report" className="field max-w-xl" value={selectedExperimentId}
            onChange={event => setSelectedId(event.target.value)}>
            {references.map(item => <option key={experimentId(item)} value={experimentId(item)}>
              {campaignLabel(item)}
            </option>)}
          </select>
        </div>}
        {!showingReferences && references.length > 0 && <button type="button" className="btn-quiet justify-self-start sm:col-span-2"
          onClick={() => { setSelectedId(experimentId(references[0])); setSelectedReportIds([]); setChatExpanded(false); }}>
          Volver a los informes de referencia
        </button>}
      </header>
      {experimentsQuery.isPending
        ? <p role="status" className="mt-5 rounded-xl border border-line bg-slate-50 p-4 text-sm text-slate-600">Cargando reportes de calibración…</p>
        : experimentsQuery.isError
          ? <p role="alert" className="mt-5 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">No se pudieron cargar los reportes automáticos. El historial manual continúa disponible abajo.</p>
          : <>
              {showingReferences && selectedExperiment ? <p className="mt-3 text-sm text-slate-600">
                {selectedExperiment.corpus_name} · {reportStrategyCount(selectedExperiment)} estrategias · Solo lectura
              </p> : <>
              <div className="mt-5 flex max-w-3xl items-end gap-2">
                <div className="min-w-0 flex-1">
                  <span id="analytics-report-picker-label" className="field-label">Reportes</span>
                  <details className="relative [&:not([open])>fieldset]:hidden">
                    <summary
                      aria-label="Seleccionar reportes para comparar"
                      aria-describedby="analytics-report-selection-help"
                      className="field flex cursor-pointer list-none items-center justify-between gap-3 [&::-webkit-details-marker]:hidden"
                    >
                      <span className="min-w-0 truncate"><strong>{activeReportIds.length} de {MAX_SELECTED_REPORTS}</strong> · Principal: {selectedExperiment ? campaignLabel(selectedExperiment) : 'Sin reporte'}</span>
                      <svg aria-hidden="true" viewBox="0 0 24 24" className="h-4 w-4 shrink-0 fill-none stroke-current" strokeWidth="2"><path d="m6 9 6 6 6-6" strokeLinecap="round" strokeLinejoin="round" /></svg>
                    </summary>
                    <fieldset className="absolute z-30 mt-2 max-h-96 w-full min-w-full overflow-y-auto rounded-xl border border-line bg-white p-3 shadow-xl sm:min-w-[36rem]" aria-describedby="analytics-report-selection-help">
                      <legend className="sr-only">Reportes disponibles para comparar</legend>
                      <p className="mb-2 px-2 text-xs leading-5 text-slate-600">Seleccione hasta {MAX_SELECTED_REPORTS} reportes del mismo corpus. El principal controla la visualización, exportación y eliminación.</p>
                      <div className="space-y-1">{experiments.map((item, index) => {
                        const id = experimentId(item);
                        const selected = activeReportIds.includes(id);
                        const primary = id === selectedExperimentId;
                        const startsNewSelection = !selected && Boolean(selectedExperiment && item.project_id !== selectedExperiment.project_id);
                        const limitReached = !selected && !startsNewSelection && activeReportIds.length >= MAX_SELECTED_REPORTS;
                        const disabled = (selected && activeReportIds.length === 1) || limitReached;
                        const questionCount = reportQuestionCount(item);
                        const strategyCount = reportStrategyCount(item);
                        return <div key={id} className={'flex min-h-14 items-center gap-2 rounded-lg border px-2 py-2 ' + (primary ? 'border-red-200 bg-red-50' : 'border-transparent hover:bg-slate-50')}>
                          <label className={'flex min-w-0 flex-1 items-start gap-3 ' + (disabled ? 'cursor-not-allowed opacity-60' : 'cursor-pointer')}>
                            <input type="checkbox" className="mt-1 h-4 w-4 shrink-0 accent-[#c74634]" checked={selected} disabled={disabled} aria-describedby={`analytics-report-detail-${index}`} onChange={(event) => toggleReport(id, event.target.checked)} />
                            <span className="min-w-0 flex-1">
                              <span className="block truncate text-sm font-medium text-ink">{campaignLabel(item)}</span>
                              <span id={`analytics-report-detail-${index}`} className="mt-0.5 block text-xs leading-5 text-slate-500">{item.status === 'completed' ? 'Completado' : 'Incompleto'} · {questionCount === null ? 'Preguntas no disponibles' : `${questionCount} pregunta${questionCount === 1 ? '' : 's'}`} · {strategyCount === null ? 'Estrategias no disponibles' : `${strategyCount} estrategia${strategyCount === 1 ? '' : 's'}`}{item.profile ? ` · Perfil ${item.profile}` : ''}{startsNewSelection ? ' · Otro corpus: iniciará una selección nueva.' : ''}</span>
                            </span>
                          </label>
                          {primary
                            ? <span className="shrink-0 rounded-full border border-red-200 bg-white px-2 py-1 text-[11px] font-semibold text-[#a93427]">Principal mostrado</span>
                            : selected
                              ? <button type="button" className="btn-quiet min-h-9 shrink-0 px-2 py-1 text-xs" aria-label={`Mostrar ${campaignLabel(item)} como reporte principal`} onClick={() => showPrimaryReport(id)}>Mostrar como principal</button>
                              : null}
                        </div>;
                      })}</div>
                      {activeReportIds.length >= MAX_SELECTED_REPORTS ? <p role="status" className="mt-2 px-2 text-xs font-medium text-slate-700">Límite alcanzado: quite un reporte para seleccionar otro del mismo corpus.</p> : null}
                    </fieldset>
                  </details>
                </div>
                <button
                  type="button"
                  className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-lg border border-red-300 bg-white text-red-700 transition-colors hover:border-red-700 hover:bg-red-50 focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-red-100 disabled:cursor-not-allowed disabled:opacity-50"
                  aria-label="Eliminar reporte seleccionado"
                  title="Eliminar reporte"
                  disabled={!selectedExperimentId || deleteReport.isPending || advisor.isPending || advisorDecision.isPending}
                  onClick={() => { deleteReport.reset(); setReportToDelete(selectedExperimentId); }}
                >
                  <TrashIcon />
                </button>
              </div>
              <p id="analytics-report-selection-help" className="mt-2 max-w-3xl text-sm leading-6 text-slate-600"><strong>Reporte principal mostrado:</strong> {selectedExperiment ? campaignLabel(selectedExperiment) : 'Ninguno'}. {chatScopeCopy}</p>
              </>}
              {experimentQuery.isPending || reportQuery.isPending
                ? <p role="status" className="mt-6 rounded-xl border border-line bg-slate-50 p-4 text-sm text-slate-600">Cargando métricas y recomendación del reporte…</p>
                : experiment
                  ? <div className="mt-6"><ReportView key={selectedExperimentId} report={report} experiment={experiment} /></div>
                  : <p role="alert" className="mt-6 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">No se pudo recuperar el reporte seleccionado.</p>}
              {reportQuery.error && !report ? <p role="alert" className="mt-4 text-sm text-red-700">No se pudo cargar el informe archivado.</p> : null}
            </>}
      {!references.length && <CalibrationAnalyticsPanel subordinate />}
    </section>

    <Modal
      open={recommendationDialogOpen}
      onClose={() => { if (!applyRecommendations.isPending) dismissRecommendations(); }}
      title="Parámetros recomendados"
      description="Seleccione qué configuraciones desea llevar a los parámetros iniciales. No se ejecutará un nuevo RUN."
      size="lg"
      footer={<div className="flex w-full flex-col-reverse gap-3 sm:flex-row sm:justify-end">
        <button type="button" className="btn-quiet" disabled={applyRecommendations.isPending} onClick={dismissRecommendations}>Mantener parámetros actuales</button>
        <button type="button" className="btn-primary" disabled={!selectedRecommendationIds.length || applyRecommendations.isPending} onClick={() => applyRecommendations.mutate(selectedRecommendationIds)}>{applyRecommendations.isPending ? 'Aplicando…' : 'Usar estos parámetros'}</button>
      </div>}
    >
      <div className="space-y-3">
        {recommendations.map((recommendation: ParameterRecommendation) => {
          const selected = selectedRecommendationIds.includes(recommendation.recommendation_id);
          return <label key={recommendation.recommendation_id} className={'block rounded-xl border p-4 ' + (selected ? 'border-[#c74634] bg-red-50' : 'border-line bg-white')}>
            <span className="flex items-start gap-3">
              <input type="checkbox" className="mt-1 h-4 w-4 accent-[#c74634]" checked={selected} onChange={(event) => setSelectedRecommendationIds((current) => event.target.checked ? [...current, recommendation.recommendation_id] : current.filter((id) => id !== recommendation.recommendation_id))} />
              <span className="min-w-0 flex-1">
                <span className="flex flex-wrap items-center justify-between gap-2"><strong className="text-ink">{strategyLabel(recommendation.strategy_id)}</strong><span className="rounded-md border border-line bg-slate-50 px-2 py-1 font-mono text-xs text-slate-700">{recommendation.kind === 'tested_finalist' ? 'Finalista probado' : 'Siguiente experimento'}</span></span>
                <span className="mt-2 block text-sm leading-6 text-slate-700">{recommendation.reason ?? recommendation.hypothesis ?? 'Configuración propuesta a partir de la evidencia del reporte.'}</span>
              </span>
            </span>
            <dl className="ml-7 mt-3 grid gap-3 sm:grid-cols-2">
              <div className="rounded-lg bg-slate-50 p-3"><dt className="text-xs font-semibold text-slate-600">Actual</dt><dd><pre className="mt-1 overflow-x-auto whitespace-pre-wrap text-xs text-slate-800">{compactJson(recommendation.current_parameters)}</pre></dd></div>
              <div className="rounded-lg bg-slate-50 p-3"><dt className="text-xs font-semibold text-slate-600">Propuesta</dt><dd><pre className="mt-1 overflow-x-auto whitespace-pre-wrap text-xs text-slate-800">{compactJson(recommendation.proposed_parameters)}</pre></dd></div>
            </dl>
            <dl className="ml-7 mt-3 grid gap-3 sm:grid-cols-3">
              <div><dt className="text-xs font-semibold text-slate-600">Rango robusto</dt><dd><pre className="mt-1 overflow-x-auto whitespace-pre-wrap text-xs text-slate-700">{compactJson(recommendation.parameter_ranges)}</pre></dd></div>
              <div><dt className="text-xs font-semibold text-slate-600">Delta esperado</dt><dd><pre className="mt-1 overflow-x-auto whitespace-pre-wrap text-xs text-slate-700">{compactJson(recommendation.expected_delta)}</pre></dd></div>
              <div><dt className="text-xs font-semibold text-slate-600">IC95%</dt><dd><pre className="mt-1 overflow-x-auto whitespace-pre-wrap text-xs text-slate-700">{compactJson(recommendation.ci95)}</pre></dd></div>
            </dl>
            <p className="ml-7 mt-3 text-xs text-slate-600">Origen: {{ user_context: 'contexto del usuario', measured_evidence: 'evidencia medida', inferred_example: 'ejemplo inferido' }[recommendation.reason_source ?? 'measured_evidence']} · Confianza: {String(recommendation.confidence ?? 'No determinada')}{recommendation.evidence_trial_ids?.length ? ` · Evidencia: ${recommendation.evidence_trial_ids.join(', ')}` : ''}</p>
          </label>;
        })}
        {applyRecommendations.error ? <p role="alert" className="text-sm text-red-700">No se pudieron aplicar los parámetros seleccionados.</p> : null}
      </div>
    </Modal>

    <Modal
      open={clearChatDialogOpen}
      onClose={() => { if (!clearAdvisorMessages.isPending) { clearAdvisorMessages.reset(); setClearChatDialogOpen(false); } }}
      title="Limpiar registros del chat"
      description="Esta acción solo elimina la conversación del Agent."
      footer={<div className="flex w-full flex-col-reverse gap-3 sm:flex-row sm:justify-end">
        <button type="button" className="btn-quiet" data-autofocus disabled={clearAdvisorMessages.isPending} onClick={() => { clearAdvisorMessages.reset(); setClearChatDialogOpen(false); }}>Cancelar</button>
        <button type="button" className="inline-flex min-h-11 items-center justify-center rounded-lg bg-red-700 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-red-800 disabled:cursor-not-allowed disabled:opacity-50" disabled={clearAdvisorMessages.isPending || !selectedExperimentId} onClick={() => clearAdvisorMessages.mutate(selectedExperimentId)}>{clearAdvisorMessages.isPending ? 'Limpiando…' : 'Limpiar registros'}</button>
      </div>}
    >
      <p className="text-sm leading-6 text-slate-700">Se eliminarán los mensajes de esta conversación y el Agent comenzará sin ese contexto. Las métricas, los trials y el reporte no cambiarán.</p>
      {clearAdvisorMessages.error ? <p role="alert" className="mt-3 text-sm text-red-700">No se pudieron limpiar los registros. Inténtelo nuevamente.</p> : null}
    </Modal>

    <Modal
      open={Boolean(reportToDelete)}
      onClose={() => { if (!deleteReport.isPending) { deleteReport.reset(); setReportToDelete(''); } }}
      title="Eliminar reporte"
      description="Esta acción elimina el reporte y su evidencia de calibración."
      footer={<div className="flex w-full flex-col-reverse gap-3 sm:flex-row sm:justify-end">
        <button type="button" className="btn-quiet" data-autofocus disabled={deleteReport.isPending} onClick={() => { deleteReport.reset(); setReportToDelete(''); }}>Cancelar</button>
        <button type="button" className="inline-flex min-h-11 items-center justify-center rounded-lg bg-red-700 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-red-800 disabled:cursor-not-allowed disabled:opacity-50" disabled={deleteReport.isPending} onClick={() => deleteReport.mutate(reportToDelete)}>{deleteReport.isPending ? 'Eliminando…' : 'Eliminar reporte'}</button>
      </div>}
    >
      <p className="text-sm leading-6 text-slate-700">Se eliminará permanentemente <strong>{deletingReport ? campaignLabel(deletingReport) : 'el reporte seleccionado'}</strong>. Esta acción no se puede deshacer.</p>
      {deleteReport.error ? <p role="alert" className="mt-3 text-sm text-red-700">No se pudo eliminar el reporte. Inténtelo nuevamente.</p> : null}
    </Modal>

    {selectedExperimentId && !showingReferences ? <>
      <button ref={chatLauncherRef} {...chatLauncherInertProps} type="button" className={'analytics-chat-launcher fixed bottom-14 right-5 z-40 hidden h-14 w-14 place-items-center rounded-full bg-[#c74634] text-white shadow-xl transition-[opacity,transform] duration-200 hover:bg-[#b63d2e] focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-red-200 motion-reduce:transition-none lg:grid ' + (chatVisible && !chatExpanded ? 'opacity-100' : 'invisible pointer-events-none opacity-0')} aria-label="Abrir chat del informe de calibración" aria-controls="analytics-report-chat" aria-expanded={chatExpanded} aria-hidden={chatExpanded || !chatVisible} title="Abrir chat del informe" onClick={() => setChatExpanded(true)}>
        <svg aria-hidden="true" viewBox="0 0 24 24" className="h-6 w-6 fill-none stroke-current" strokeWidth="1.8"><path d="M6.5 17.5 3.75 20v-12A4.75 4.75 0 0 1 8.5 3.25h7A4.75 4.75 0 0 1 20.25 8v4A4.75 4.75 0 0 1 15.5 16.75h-7Z" strokeLinecap="round" strokeLinejoin="round"/><path d="M8 9.75h8M8 12.75h5" strokeLinecap="round"/></svg>
      </button>
      <aside id="analytics-report-chat" ref={chatRef} {...chatInertProps} className={'fixed bottom-14 right-5 z-40 hidden h-[min(38rem,calc(100vh-5rem))] w-[min(24rem,calc(100vw-2.5rem))] flex-col overflow-hidden rounded-2xl border border-line bg-white p-4 shadow-2xl transition-[opacity,transform] duration-300 ease-out motion-reduce:transition-none lg:flex ' + (expandedChatVisible ? 'translate-y-0 opacity-100' : 'invisible pointer-events-none translate-y-3 opacity-0')} aria-label="Chat del informe de calibración" aria-hidden={!expandedChatVisible}>
      <header className="-mx-4 -mt-4 mb-3 flex shrink-0 items-center justify-between gap-3 rounded-t-2xl border-b border-[#a93427] bg-[#c74634] px-4 py-1 text-white">
        <h2 className="text-base font-semibold leading-5">Chat</h2>
        <div className="flex items-center gap-1">
          <button type="button" className="inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-lg text-white/80 transition-colors hover:bg-white/10 hover:text-white focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-white/40 disabled:cursor-not-allowed disabled:opacity-40" aria-label="Limpiar registros del chat" title="Limpiar registros" disabled={!messages.length || experiment?.archived} onClick={() => setClearChatDialogOpen(true)}><TrashIcon /></button>
          <button type="button" className="inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-lg text-white/80 transition-colors hover:bg-white/10 hover:text-white focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-white/40" aria-label="Minimizar chat del informe" title="Minimizar" onClick={() => setChatExpanded(false)}><svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="2"><path d="M6 12h12" strokeLinecap="round"/></svg></button>
        </div>
      </header>
      {experiment?.archived ? <p role="status" className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs leading-5 text-amber-950">Este informe está archivado. Puede consultar su evidencia, pero el chat y las propuestas ya no están disponibles.</p> : null}
      <p className="sr-only" aria-live="polite">{advisor.isPending ? 'Enviando consulta al asesor…' : ''}</p>
      <div className="app-scrollbar mt-3 min-h-0 flex-1 space-y-3 overflow-y-auto rounded-xl border border-line bg-slate-50 p-3">
        {messages.length ? messages.map((item, index) => {
          const isUser = item.role === 'user';
          const text = advisorMessageText(item);
          const timestamp = formatAdvisorTimestamp(item.created_at);
          const proposal = item.proposal as { strategy_id?: string; parameters?: Record<string, unknown>; hypothesis?: string; referenced_trial_ids?: string[]; status?: string } | null | undefined;
          const proposalPending = Boolean(item.proposal_id && item.requires_approval && (!proposal?.status || proposal.status === 'pending'));
          const decidingThisProposal = advisorDecision.isPending
            && advisorDecision.variables?.experimentId === selectedExperimentId
            && advisorDecision.variables?.proposalId === item.proposal_id;
          return <article key={`${item.event_id ?? item.proposal_id ?? 'message'}-${index}`} className={'rounded-lg p-3 shadow-sm ' + (isUser ? 'ml-7 border border-[#f0c8c2] bg-[#fff3f1]' : 'mr-3 bg-white')}>
            <div className={'mb-1 flex items-center gap-3 text-[11px] font-semibold uppercase tracking-wide text-slate-500 ' + (isUser ? 'justify-end' : 'justify-between')}>{isUser ? null : <span>Agent</span>}{timestamp ? <time dateTime={item.created_at}>{timestamp}</time> : null}</div>
            {isUser
              ? <p className="whitespace-pre-wrap text-sm leading-6 text-slate-800">{text}</p>
              : <div className="space-y-2 text-sm leading-6 text-slate-800 [&_a]:font-semibold [&_a]:text-primary [&_a]:underline [&_code]:rounded-md [&_code]:bg-slate-100 [&_code]:px-1.5 [&_code]:py-0.5 [&_code]:font-mono [&_code]:text-[0.8125rem] [&_code]:text-slate-700 [&_ol]:list-decimal [&_ol]:space-y-1 [&_ol]:pl-5 [&_p]:last:mb-0 [&_pre]:overflow-x-auto [&_pre]:rounded-lg [&_pre]:bg-slate-100 [&_pre]:p-3 [&_ul]:list-disc [&_ul]:space-y-1 [&_ul]:pl-5"><ReactMarkdown>{markdownWithReportLabels(text, reportLabels)}</ReactMarkdown></div>}
            {item.referenced_trial_ids?.length ? <p className="mt-2 font-mono text-xs text-slate-500">Trials: {item.referenced_trial_ids.join(', ')}</p> : null}
            {proposal ? <section className="mt-3 rounded-lg border border-line bg-slate-50 p-3" aria-label="Propuesta del asesor">
              <div className="flex flex-wrap items-center justify-between gap-2"><strong className="text-sm text-ink">{proposal.strategy_id ? strategyLabel(proposal.strategy_id) : 'Ajuste propuesto'}</strong><span className="rounded-md border border-line bg-white px-2 py-1 font-mono text-[11px] text-slate-600">{proposal.status === 'applied' ? 'Aplicada' : proposal.status === 'rejected' ? 'Rechazada' : 'Pendiente'}</span></div>
              {proposal.hypothesis ? <p className="mt-2 text-xs leading-5 text-slate-700">{proposal.hypothesis}</p> : null}
              <pre className="mt-2 overflow-x-auto whitespace-pre-wrap text-xs text-slate-700">{compactJson(proposal.parameters)}</pre>
              {proposal.referenced_trial_ids?.length ? <p className="mt-2 font-mono text-[11px] text-slate-500">Evidencia: {proposal.referenced_trial_ids.join(', ')}</p> : null}
              {proposalPending ? <div className="mt-3 flex flex-wrap justify-end gap-2"><button type="button" className="btn-quiet" disabled={advisorDecision.isPending} onClick={() => advisorDecision.mutate({ experimentId: selectedExperimentId, proposalId: item.proposal_id!, decision: 'reject' })}>Rechazar</button><button type="button" className="btn-primary" disabled={advisorDecision.isPending} onClick={() => advisorDecision.mutate({ experimentId: selectedExperimentId, proposalId: item.proposal_id!, decision: 'approve' })}>{decidingThisProposal ? 'Guardando…' : 'Aprobar'}</button></div> : null}
            </section> : null}
          </article>;
        }) : <p className="text-sm leading-6 text-slate-600">{comparativeChat ? `Puede comparar los ${activeReportIds.length} reportes seleccionados y continuar con preguntas de seguimiento; el chat conserva el contexto de la conversación.` : 'Puede consultar este informe y continuar con preguntas de seguimiento; el chat conserva el contexto de la conversación.'}</p>}
      </div>
      {advisor.error ? <p role="alert" className="mt-3 text-sm text-red-700">El asesor no pudo responder.</p> : null}
      {advisorDecision.error ? <p role="alert" className="mt-3 text-sm text-red-700">No se pudo guardar la decisión sobre la propuesta.</p> : null}
      <form className="-mx-4 -mb-4 mt-3 shrink-0 border-t border-line bg-white" onSubmit={sendMessage}>
        <label className="sr-only" htmlFor="analytics-advisor-message">Mensaje para el asesor</label>
        <div className="flex items-center gap-2 px-3 py-2">
          <div className="relative min-w-0 flex-1">
            <textarea ref={composerRef} id="analytics-advisor-message" aria-describedby="analytics-advisor-character-count" aria-label="Mensaje para el asesor" rows={1} maxLength={MAX_ADVISOR_MESSAGE_CHARS} className="chat-composer-input max-h-[5.75rem] min-h-10 min-w-0 w-full resize-none overflow-y-auto border-0 bg-transparent pb-4 pt-1 text-sm leading-6 text-slate-900 outline-none placeholder:text-slate-500" value={message} onChange={(event) => setMessage(event.target.value.slice(0, MAX_ADVISOR_MESSAGE_CHARS))} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); } }} placeholder={experiment?.archived ? 'Chat no disponible para informes archivados' : comparativeChat ? 'Compare los reportes seleccionados…' : 'Realice su consulta sobre el informe…'} disabled={advisor.isPending || experiment?.archived} />
            <span id="analytics-advisor-character-count" className="pointer-events-none absolute bottom-0 right-0 text-[11px] tabular-nums text-slate-500">{message.length}/{MAX_ADVISOR_MESSAGE_CHARS}</span>
          </div>
          <button type="submit" aria-label={advisor.isPending ? 'Enviando consulta' : 'Enviar'} title={advisor.isPending ? 'Enviando consulta' : 'Enviar'} className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-[#c74634] text-white shadow-sm transition-colors hover:bg-[#b63d2e] disabled:cursor-not-allowed disabled:opacity-40" disabled={!message.trim() || advisor.isPending || experiment?.archived}>{advisor.isPending ? <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 animate-spin motion-reduce:animate-none fill-none stroke-current" strokeWidth="2"><path d="M20 12a8 8 0 1 1-2.34-5.66" strokeLinecap="round" /></svg> : <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="1.8"><path d="m21 3-8.2 18-2.4-7.4L3 11.2z" strokeLinecap="round" strokeLinejoin="round" /><path d="M10.4 13.6 21 3" strokeLinecap="round" /></svg>}</button>
        </div>
      </form>
      </aside>
    </> : null}
  </>;
}
