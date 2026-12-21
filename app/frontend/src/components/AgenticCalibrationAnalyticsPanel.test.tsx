import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { ReactNode } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ragApi } from '../api';
import type { ExperimentAdvisorResponse } from '../types';
import { AgenticCalibrationAnalyticsPanel } from './AgenticCalibrationAnalyticsPanel';

vi.mock('../api', () => ({
  ragApi: {
    listCalibrationExperiments: vi.fn(),
    getCalibrationExperiment: vi.fn(),
    getCalibrationExperimentReport: vi.fn(),
    getCalibrationExperimentReportMarkdown: vi.fn(),
    sendCalibrationExperimentAdvisorMessage: vi.fn(),
    clearCalibrationExperimentAdvisorMessages: vi.fn(),
    deleteCalibrationExperiment: vi.fn(),
    applyCalibrationExperimentRecommendations: vi.fn(),
    getCalibrationConfig: vi.fn(),
    listStrategies: vi.fn(),
    listCalibrationHistory: vi.fn(),
    deleteCalibrationHistory: vi.fn(),
  },
}));

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

describe('AgenticCalibrationAnalyticsPanel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(ragApi.listCalibrationExperiments).mockResolvedValue([{
      id: 'experiment_1', project_id: 'project-a', corpus_name: 'Corpus A', status: 'completed', profile: 'balanced', updated_at: '2026-07-13T14:00:00Z',
    }]);
    vi.mocked(ragApi.getCalibrationExperiment).mockResolvedValue({ id: 'experiment_1', project_id: 'project-a', status: 'completed' });
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue({
      executive_recommendation: 'Use BM25 para terminología exacta.',
      recommended_strategy_id: 'lexical_bm25',
      confidence: 'alta',
      best_configurations: { lexical_bm25: { top_k: 10 } },
      evidence_packet: { plan_hash: 'plan-hash' },
      provenance: { generated_by: 'backend' },
    });
    vi.mocked(ragApi.sendCalibrationExperimentAdvisorMessage).mockResolvedValue({ message: 'BM25 ganó por calidad y coste.' });
    vi.mocked(ragApi.clearCalibrationExperimentAdvisorMessages).mockResolvedValue({ deleted: 2 });
    vi.mocked(ragApi.deleteCalibrationExperiment).mockResolvedValue({ status: 'deleted', experiment_id: 'experiment_1' });
    vi.mocked(ragApi.getCalibrationConfig).mockResolvedValue({ strategies: ['lexical_bm25'], sample_size: 5, weights: { quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 }, allow_external_reranking: false, allow_agentic_processing: false, strategy_configs: { lexical_bm25: { top_k: 20, candidate_k: 20 } } });
    vi.mocked(ragApi.listStrategies).mockResolvedValue([]);
    vi.mocked(ragApi.listCalibrationHistory).mockResolvedValue([]);
  });

  afterEach(() => vi.unstubAllGlobals());

  it('offers only the linked defense reports in the combobox, regardless of list order', async () => {
    const entries = [
      { id: 'example', project_id: 'demo', corpus_name: 'Ejemplo' },
      { id: 'other', project_id: 'p', archived: true, result: { report_label: 'Prueba · 30 preguntas' } },
      { id: 'original', project_id: 'p', archived: true, result: { report_label: 'TFE original · 30 preguntas' },
        plan: { weights: { quality: 0.55, latency: 0.15, cost: 0.15, privacy: 0.1, stability: 0.05 } } },
      { id: 'extended', project_id: 'p', archived: true, result: { report_label: 'Evaluación ampliada · 500 preguntas' },
        report: { provenance: { source_experiment: 'original' } } },
    ].map(item => ({ ...item, status: 'completed' as const }));
    vi.mocked(ragApi.listCalibrationExperiments).mockResolvedValue(entries);
    vi.mocked(ragApi.getCalibrationExperiment).mockImplementation(async id => entries.find(item => item.id === id)!);
    vi.mocked(ragApi.getCalibrationExperimentReport).mockImplementation(async id => ({
      executive_recommendation: 'Informe ' + id,
      metrics_by_candidate: { 'cand-a': { strategy_id: 'lexical_bm25' } },
      provenance: { weights: { quality: 7, latency: 1, cost: 1, privacy: 1, stability: 0 } },
    }));
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });
    expect(await screen.findByText('Informe extended')).toBeInTheDocument();
    const labels = () => within(screen.getByRole('group', { name: 'Métricas de comparación' }))
      .getAllByRole('button').map(button => button.textContent);
    expect(labels()).toEqual(['Calidad (70 %)', 'Latencia (10 %)', 'Coste (10 %)', 'Privacidad (10 %)', 'Estabilidad (0 %)']);
    const picker = screen.getByRole('combobox', { name: 'Informe de referencia' });
    expect(picker).toHaveValue('extended');
    expect(within(picker).getAllByRole('option').map(item => item.textContent)).toEqual([
      'Evaluación ampliada · 500 preguntas', 'TFE original · 30 preguntas',
    ]);
    expect(screen.queryByText(/Historial/)).toBeNull();
    expect(screen.queryByLabelText('Seleccionar reportes para comparar')).toBeNull();
    expect(screen.queryByLabelText('Eliminar reporte seleccionado')).toBeNull();
    fireEvent.change(picker, { target: { value: 'original' } });
    expect(await screen.findByText('Informe original')).toBeInTheDocument();
    expect(labels()).toEqual(['Calidad (55 %)', 'Latencia (15 %)', 'Coste (15 %)', 'Privacidad (10 %)', 'Estabilidad (5 %)']);
    expect(picker).toHaveValue('original');
    expect(screen.getByRole('button', { name: 'Exportar JSON' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Exportar Markdown' })).toBeEnabled();
    fireEvent.change(picker, { target: { value: 'extended' } });
    expect(await screen.findByText('Informe extended')).toBeInTheDocument();
    expect(labels()[0]).toBe('Calidad (70 %)');
    expect(ragApi.getCalibrationExperiment).not.toHaveBeenCalledWith('example');
    expect(ragApi.deleteCalibrationExperiment).not.toHaveBeenCalled();
  });

  it('opens a new calibration separately and returns to the references without listing earlier tests', async () => {
    const entries = [
      { id: 'original', project_id: 'p', archived: true, result: { report_label: 'TFE original · 30 preguntas' } },
      { id: 'old', project_id: 'p', corpus_name: 'Prueba anterior' },
      { id: 'new', project_id: 'p', corpus_name: 'Nueva calibración' },
    ].map(item => ({ ...item, status: 'completed' as const }));
    vi.mocked(ragApi.listCalibrationExperiments).mockResolvedValue(entries);
    vi.mocked(ragApi.getCalibrationExperiment).mockImplementation(async id => entries.find(item => item.id === id)!);
    const view = render(<AgenticCalibrationAnalyticsPanel />, { wrapper });
    expect(await screen.findByRole('combobox', { name: 'Informe de referencia' })).toHaveValue('original');
    view.rerender(<AgenticCalibrationAnalyticsPanel preferredExperimentId="new" />);
    expect(await screen.findByLabelText('Seleccionar reportes para comparar')).toHaveTextContent('Nueva calibración');
    expect(screen.queryByText(/Prueba anterior/)).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Volver a los informes de referencia' }));
    expect(await screen.findByRole('combobox', { name: 'Informe de referencia' })).toHaveValue('original');
    expect(screen.queryByLabelText('Seleccionar reportes para comparar')).toBeNull();
  });

  it('distinguishes nine scores and composite quality even with perfect document retrieval', async () => {
    const ids = ['lexical_bm25', 'dense_local', 'dense_openai', 'hybrid_rrf', 'hybrid_rrf_openai',
      'hybrid_rrf_bge', 'hybrid_rrf_cohere', 'agentic_search', 'agentic_dense'];
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue({
      metrics_by_candidate: Object.fromEntries(ids.map((id, index) => [id, {
        strategy_id: id, ndcg_at_10: 1, recall_at_10: 1, completeness: 0.9, correctness: 0.9 - index / 100,
      }])),
      scores_by_candidate: Object.fromEntries(ids.map((id, index) => [id, 0.887 - index / 100])),
    });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });
    const chart = await screen.findByRole('img', { name: 'Barras comparativas de calidad' });
    expect(within(chart).getByText('Dense OpenAI')).toBeInTheDocument();
    expect(within(chart).getByText('Dense local')).toBeInTheDocument();
    expect(within(chart).getByText('88,70')).toBeInTheDocument();
    expect(within(chart).getByText('93,00')).toBeInTheDocument();
    expect(within(chart).getByText('89,80')).toBeInTheDocument();
    expect(chart).not.toHaveTextContent('100,00');
    expect(within(screen.getByRole('table', { name: 'Mejor candidato medido por estrategia' })).getAllByRole('row')).toHaveLength(10);
  });

  it('shows the selected report and keeps the advisor scoped to that experiment', async () => {
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    expect(await screen.findByRole('heading', { name: 'Reportes' })).toBeInTheDocument();
    expect(await screen.findByText('Use BM25 para terminología exacta.')).toBeInTheDocument();
    expect(screen.getByText(/El intervalo de confianza se muestra cuando se ha calculado/)).toHaveClass('w-full', 'sm:col-span-2');
    expect(screen.getByText(/El intervalo de confianza se muestra cuando se ha calculado/)).not.toHaveClass('max-w-3xl');
    expect(screen.getByRole('button', { name: 'Exportar JSON' })).toBeEnabled();
    expect(screen.queryByText('Evidencia y procedencia del informe')).not.toBeInTheDocument();

    fireEvent.click(await screen.findByRole('button', { name: 'Abrir chat del informe de calibración' }));
    fireEvent.change(screen.getByLabelText('Mensaje para el asesor'), { target: { value: '¿Por qué ganó?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Enviar' }));

    await waitFor(() => expect(ragApi.sendCalibrationExperimentAdvisorMessage).toHaveBeenCalledWith('experiment_1', { message: '¿Por qué ganó?', report_ids: ['experiment_1'] }));
    expect(await screen.findByText('BM25 ganó por calidad y coste.')).toBeInTheDocument();
  });

  it('selects a newly completed campaign once without pinning later manual selections', async () => {
    vi.mocked(ragApi.listCalibrationExperiments).mockResolvedValue([
      { id: 'experiment_old', project_id: 'project-a', corpus_name: 'Anterior', status: 'completed' },
      { id: 'experiment_new', project_id: 'project-a', corpus_name: 'Actual', status: 'completed' },
    ]);
    vi.mocked(ragApi.getCalibrationExperiment).mockImplementation(async (id) => ({ id, project_id: 'project-a', status: 'completed' }));
    const view = render(<AgenticCalibrationAnalyticsPanel />, { wrapper });
    const picker = await screen.findByLabelText('Seleccionar reportes para comparar');
    expect(picker).toHaveTextContent(/Principal: Anterior/);

    view.rerender(<AgenticCalibrationAnalyticsPanel preferredExperimentId="experiment_new" />);
    await waitFor(() => expect(picker).toHaveTextContent(/Principal: Actual/));

    fireEvent.click(screen.getByRole('checkbox', { name: /Anterior/ }));
    fireEvent.click(screen.getByRole('button', { name: /Mostrar Anterior como reporte principal/ }));
    await waitFor(() => expect(picker).toHaveTextContent(/Principal: Anterior/));
    view.rerender(<AgenticCalibrationAnalyticsPanel preferredExperimentId="experiment_new" />);
    expect(picker).toHaveTextContent(/Principal: Anterior/);
  });

  it('selects at most three reports, changes the displayed primary, and scopes comparative chat', async () => {
    vi.mocked(ragApi.listCalibrationExperiments).mockResolvedValue([
      { id: 'experiment_a', project_id: 'project-a', corpus_name: 'Reporte A', status: 'completed', profile: 'balanced', plan: { question_ids: ['q1', 'q2', 'q3'], strategies: ['lexical_bm25', 'dense_local'] } },
      { id: 'experiment_b', project_id: 'project-a', corpus_name: 'Reporte B', status: 'completed', plan: { question_ids: ['q1', 'q2'], strategies: ['lexical_bm25'] } },
      { id: 'experiment_c', project_id: 'project-a', corpus_name: 'Reporte C', status: 'incomplete', profile: 'moderate', plan: { question_ids: ['q1', 'q2', 'q3', 'q4'], strategies: ['lexical_bm25', 'dense_local', 'hybrid_rrf'] } },
      { id: 'experiment_d', project_id: 'project-a', corpus_name: 'Reporte D', status: 'completed', plan: { question_ids: ['q1'], strategies: ['lexical_bm25'] } },
    ]);
    vi.mocked(ragApi.getCalibrationExperiment).mockImplementation(async (id) => ({ id, project_id: 'project-a', status: 'completed' }));
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    const picker = await screen.findByLabelText('Seleccionar reportes para comparar');
    expect(picker).toHaveTextContent('1 de 3');
    expect(screen.getByText(/1 reporte seleccionado. El chat responderá sobre este informe/)).toBeInTheDocument();
    const reportA = screen.getByRole('checkbox', { name: /Reporte A/ });
    const reportB = screen.getByRole('checkbox', { name: /Reporte B/ });
    const reportC = screen.getByRole('checkbox', { name: /Reporte C/ });
    const reportD = screen.getByRole('checkbox', { name: /Reporte D/ });
    expect(reportA).toBeChecked();
    expect(reportA).toBeDisabled();
    expect(reportA).toHaveAccessibleDescription(/Completado · 3 preguntas · 2 estrategias · Perfil balanced/);
    expect(reportC).toHaveAccessibleDescription(/Incompleto · 4 preguntas · 3 estrategias · Perfil moderate/);
    fireEvent.click(reportB);
    fireEvent.click(reportC);

    expect(picker).toHaveTextContent('3 de 3');
    expect(reportD).toBeDisabled();
    expect(screen.getByText(/3 reportes seleccionados. El chat puede compararlos/)).toBeInTheDocument();
    expect(screen.getByText(/Límite alcanzado/)).toBeInTheDocument();
    const reportCRow = reportC.closest('div')!;
    fireEvent.click(within(reportCRow).getByRole('button', { name: /Mostrar Reporte C como reporte principal/ }));
    await waitFor(() => expect(picker).toHaveTextContent(/Principal: Reporte C/));
    expect(within(reportCRow).getByText('Principal mostrado')).toBeInTheDocument();

    fireEvent.click(await screen.findByRole('button', { name: 'Abrir chat del informe de calibración' }));
    const composer = screen.getByLabelText('Mensaje para el asesor');
    expect(composer).toHaveAttribute('placeholder', 'Compare los reportes seleccionados…');
    fireEvent.change(composer, { target: { value: '¿Cuál ofrece el mejor equilibrio?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Enviar' }));

    await waitFor(() => expect(ragApi.sendCalibrationExperimentAdvisorMessage).toHaveBeenCalledWith('experiment_c', {
      message: '¿Cuál ofrece el mejor equilibrio?',
      report_ids: ['experiment_c', 'experiment_a', 'experiment_b'],
    }));
  });

  it('keeps a delayed advisor response attached to the experiment that sent it', async () => {
    vi.mocked(ragApi.listCalibrationExperiments).mockResolvedValue([
      { id: 'experiment_a', project_id: 'project-a', corpus_name: 'Campaña A', status: 'completed' },
      { id: 'experiment_b', project_id: 'project-a', corpus_name: 'Campaña B', status: 'completed' },
    ]);
    vi.mocked(ragApi.getCalibrationExperiment).mockImplementation(async (id) => ({ id, project_id: 'project-a', status: 'completed' }));
    let resolveAdvisor!: (value: ExperimentAdvisorResponse) => void;
    vi.mocked(ragApi.sendCalibrationExperimentAdvisorMessage).mockImplementation(() => new Promise((resolve) => { resolveAdvisor = resolve; }));
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    const picker = await screen.findByLabelText('Seleccionar reportes para comparar');
    fireEvent.click(await screen.findByRole('button', { name: 'Abrir chat del informe de calibración' }));
    const composer = await screen.findByLabelText('Mensaje para el asesor');
    fireEvent.change(composer, { target: { value: 'Pregunta para A' } });
    fireEvent.click(screen.getByRole('button', { name: 'Enviar' }));
    await waitFor(() => {
      const sendingButton = screen.getByRole('button', { name: 'Enviando consulta' });
      expect(sendingButton).toHaveClass('w-11');
      expect(sendingButton).not.toHaveTextContent('Enviando…');
      expect(sendingButton.querySelector('svg')).toHaveClass('animate-spin');
    });
    fireEvent.click(screen.getByRole('checkbox', { name: /Campaña B/ }));
    fireEvent.click(screen.getByRole('button', { name: /Mostrar Campaña B como reporte principal/ }));
    await waitFor(() => expect(picker).toHaveTextContent(/Principal: Campaña B/));

    await act(async () => resolveAdvisor({ experiment_id: 'experiment_a', message: 'Respuesta exclusiva de A' }));
    expect(screen.queryByText('Respuesta exclusiva de A')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Mostrar Campaña A como reporte principal/ }));
    expect(await screen.findByText('Respuesta exclusiva de A')).toBeInTheDocument();
  });

  it('renders persisted chat roles, Markdown, report names, timestamps, and the 500-character composer limit', async () => {
    vi.mocked(ragApi.getCalibrationExperiment).mockResolvedValue({
      id: 'experiment_1', project_id: 'project-a', status: 'completed', advisor_messages: [
        { event_id: 'evt-user', role: 'user', message: '¿Qué reporte debo revisar?', created_at: '2026-07-13T14:00:01Z' },
        { event_id: 'evt-advisor', role: 'assistant', message: '**Conclusión:** revise run_experiment_1 y confirme `NDCG@10`.', created_at: '2026-07-13T14:00:02Z' },
      ],
    });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    fireEvent.click(await screen.findByRole('button', { name: 'Abrir chat del informe de calibración' }));
    const chat = screen.getByLabelText('Chat del informe de calibración');
    expect(screen.queryByText('Usted')).not.toBeInTheDocument();
    expect(screen.getByText('Agent')).toBeInTheDocument();
    expect(screen.getByText('¿Qué reporte debo revisar?').parentElement).toHaveClass('bg-[#fff3f1]');
    expect(screen.getByText('Conclusión:')).toBeInTheDocument();
    const reportReference = within(chat).getByText(/^Corpus A · 2026-07-13-\d{6}$/);
    expect(reportReference.tagName).toBe('CODE');
    expect(reportReference.closest('div')).toHaveClass('[&_code]:bg-slate-100');
    expect(screen.queryByText('run_experiment_1')).not.toBeInTheDocument();
    expect(within(chat).getByText('NDCG@10').tagName).toBe('CODE');
    expect(screen.getAllByText(/^\d{2}:\d{2}:\d{2}$/)).toHaveLength(2);

    const composer = screen.getByLabelText('Mensaje para el asesor');
    expect(composer).toHaveAttribute('placeholder', 'Realice su consulta sobre el informe…');
    expect(composer).toHaveAttribute('maxLength', '500');
    expect(composer).toHaveClass('max-h-[5.75rem]', 'overflow-y-auto');
    expect(composer.closest('form')).toHaveClass('-mx-4', '-mb-4', 'border-t', 'shrink-0');
    expect(composer.closest('form')?.firstElementChild).not.toHaveClass('rounded-2xl');
    expect(screen.getByText('0/500')).toBeInTheDocument();
    Object.defineProperty(composer, 'scrollHeight', { configurable: true, value: 160 });
    fireEvent.change(composer, { target: { value: 'Consulta de varias líneas' } });
    await waitFor(() => expect(composer).toHaveStyle({ height: '92px' }));
    fireEvent.change(composer, { target: { value: 'x'.repeat(501) } });
    expect(composer).toHaveValue('x'.repeat(500));
    expect(screen.getByText('500/500')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Limpiar registros del chat' }));
    const clearDialog = screen.getByRole('dialog', { name: 'Limpiar registros del chat' });
    expect(within(clearDialog).getByText(/métricas, los trials y el reporte no cambiarán/)).toBeInTheDocument();
    fireEvent.click(within(clearDialog).getByRole('button', { name: 'Limpiar registros' }));
    await waitFor(() => expect(ragApi.clearCalibrationExperimentAdvisorMessages).toHaveBeenCalledWith('experiment_1'));
    await waitFor(() => expect(screen.queryByText('¿Qué reporte debo revisar?')).not.toBeInTheDocument());
  });

  it('confirms deletion and safely selects the next available report', async () => {
    let reports = [
      { id: 'experiment_a', project_id: 'project-a', corpus_name: 'Reporte A', status: 'completed' as const },
      { id: 'experiment_b', project_id: 'project-a', corpus_name: 'Reporte B', status: 'completed' as const },
    ];
    vi.mocked(ragApi.listCalibrationExperiments).mockImplementation(async () => reports);
    vi.mocked(ragApi.getCalibrationExperiment).mockImplementation(async (id) => ({ id, project_id: 'project-a', status: 'completed' }));
    vi.mocked(ragApi.deleteCalibrationExperiment).mockImplementation(async (id) => {
      reports = reports.filter((report) => report.id !== id);
      return { status: 'deleted', experiment_id: id };
    });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    const picker = await screen.findByLabelText('Seleccionar reportes para comparar');
    expect(picker).toHaveTextContent(/Principal: Reporte A/);
    fireEvent.click(screen.getByRole('checkbox', { name: /Reporte B/ }));
    const deleteButton = screen.getByRole('button', { name: 'Eliminar reporte seleccionado' });
    expect(deleteButton).toHaveClass('h-11', 'w-11');
    fireEvent.click(deleteButton);

    const dialog = screen.getByRole('dialog', { name: 'Eliminar reporte' });
    expect(within(dialog).getByText(/Reporte A/)).toBeInTheDocument();
    expect(within(dialog).getByText(/no se puede deshacer/)).toBeInTheDocument();
    expect(within(dialog).getByRole('button', { name: 'Cancelar' })).toHaveFocus();
    fireEvent.click(within(dialog).getByRole('button', { name: 'Eliminar reporte' }));

    await waitFor(() => expect(ragApi.deleteCalibrationExperiment).toHaveBeenCalledWith('experiment_a'));
    await waitFor(() => expect(picker).toHaveTextContent(/Principal: Reporte B/));
    expect(screen.queryByRole('dialog', { name: 'Eliminar reporte' })).not.toBeInTheDocument();
  });

  it('explains comparative memory and keeps follow-up questions on the same chat contract', async () => {
    vi.mocked(ragApi.sendCalibrationExperimentAdvisorMessage)
      .mockResolvedValueOnce({ message: 'El reporte anterior tuvo menor latencia p95.' })
      .mockResolvedValueOnce({ message: 'Si prioriza estabilidad, mantenga BM25.' });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    fireEvent.click(await screen.findByRole('button', { name: 'Abrir chat del informe de calibración' }));
    expect(screen.getByText(/Puede consultar este informe/)).toBeInTheDocument();
    const composer = screen.getByLabelText('Mensaje para el asesor');
    expect(composer).toHaveAttribute('placeholder', 'Realice su consulta sobre el informe…');

    fireEvent.change(composer, { target: { value: '¿Qué cambió en calidad y latencia p95 respecto del reporte anterior?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Enviar' }));
    expect(await screen.findByText('El reporte anterior tuvo menor latencia p95.')).toBeInTheDocument();

    fireEvent.change(composer, { target: { value: '¿Y cuál recomendarías si priorizo estabilidad?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Enviar' }));
    expect(await screen.findByText('Si prioriza estabilidad, mantenga BM25.')).toBeInTheDocument();
    expect(ragApi.sendCalibrationExperimentAdvisorMessage).toHaveBeenNthCalledWith(1, 'experiment_1', { message: '¿Qué cambió en calidad y latencia p95 respecto del reporte anterior?', report_ids: ['experiment_1'] });
    expect(ragApi.sendCalibrationExperimentAdvisorMessage).toHaveBeenNthCalledWith(2, 'experiment_1', { message: '¿Y cuál recomendarías si priorizo estabilidad?', report_ids: ['experiment_1'] });
  });

  it('ranks by the selected metric, keeps ties and never rewards a missing value', async () => {
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue({
      metrics_by_candidate: {
        a: { strategy_id: 'lexical_bm25', correctness: 0.75, latency_p95_ms: 10, cost_proxy: 9, external_context_chars: 10, stability: 1 },
        b: { strategy_id: 'dense_local', correctness: 0.95, latency_p95_ms: 20, cost_proxy: 3, external_context_chars: 50, stability: 1 },
        c: { strategy_id: 'dense_openai', correctness: 0.9, external_context_chars: 0, stability: 0.9 },
      },
      scores_by_candidate: { a: 0.81, b: 0.71, c: 0.91 },
    });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });
    const table = await screen.findByRole('table', { name: 'Mejor candidato medido por estrategia' });
    const groups = within(screen.getByRole('group', { name: 'Métricas de comparación' }));
    const rows = () => within(table).getAllByRole('row').slice(1);
    const best = () => Array.from(table.querySelectorAll('td[data-best]'), td => td.closest('tr')!.querySelector('.candidate-strategy')!.textContent);
    const check = (group: string, metric: string, direction: string, expected: RegExp) => {
      fireEvent.click(groups.getByRole('button', { name: group }));
      const header = within(table).getByRole('button', { name: 'Ordenar por ' + metric }).closest('th');
      expect(header).toHaveAttribute('aria-sort', direction);
      expect(table.querySelectorAll('td[data-sorted]')).toHaveLength(3);
      expect(rows()[0]).toHaveTextContent(expected);
      expect(best()[0]).toMatch(expected);
    };
    expect(rows()[0]).toHaveTextContent(/Dense local/);
    check('Latencia', 'P95', 'ascending', /BM25/);
    fireEvent.click(within(table).getByRole('button', { name: 'Ordenar por P95' }));
    expect(rows()[0]).toHaveTextContent(/Dense local/);
    expect(best()[0]).toMatch(/BM25/);
    expect(rows()[2]).toHaveTextContent(/Dense OpenAI/);
    fireEvent.click(within(table).getByRole('button', { name: 'Ordenar por Score' }));
    expect(best()[0]).toMatch(/Dense OpenAI/);
    check('Coste', 'Coste proxy', 'ascending', /Dense local/);
    check('Privacidad', 'Texto externo', 'ascending', /Dense OpenAI/);
    check('Estabilidad', 'Estabilidad', 'descending', /BM25/);
    expect(best()).toHaveLength(2);
    expect(rows().map(row => row.firstElementChild?.textContent)).toEqual(['1', '1', '3']);
    check('Calidad', 'Calidad', 'descending', /Dense local/);
  });

  it('renders the best measured candidate per strategy in charts and the traceability matrix', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal('navigator', Object.assign(Object.create(window.navigator), { clipboard: { writeText } }));
    vi.mocked(ragApi.getCalibrationExperiment).mockResolvedValue({
      id: 'experiment_1', project_id: 'project-a', corpus_name: 'Corpus A', status: 'completed',
      plan: { strategies: ['lexical_bm25', 'hybrid_rrf_bge'] },
      trials: [
        { trial_id: 'trial-a', candidate_id: 'cand-a', strategy_id: 'lexical_bm25', status: 'completed', parameters: { top_k: 10 } },
        { trial_id: 'trial-b', candidate_id: 'cand_1234567890abcdef1234567890', strategy_id: 'hybrid_rrf_bge', status: 'completed', parameters: { top_k: 8 } },
      ],
    });
    const metric = (candidate_id: string, strategy_id: string, ndcg_at_10: number, latency_p95_ms: number) => ({
      candidate_id, strategy_id, correctness: 0.8, completeness: 0.79, recall_at_10: 0.78, ndcg_at_10,
      latency_p50_ms: latency_p95_ms / 2, latency_p95_ms, average_tokens: 120, average_remote_calls: 0,
      external_context_chars: 0, failure_rate: 0, stability: 1, cost_proxy: 0.1,
    });
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue({
      executive_recommendation: 'Compare los finalistas medidos.',
      best_by_strategy: { lexical_bm25: 'cand-a', hybrid_rrf_bge: 'cand_1234567890abcdef1234567890' },
      metrics_by_candidate: {
        'cand-a': metric('cand-a', 'lexical_bm25', 0.82, 30),
        'cand-a-worse': metric('cand-a-worse', 'lexical_bm25', 0.6, 45),
        'cand_1234567890abcdef1234567890': metric('cand_1234567890abcdef1234567890', 'hybrid_rrf_bge', 0.88, 65),
      },
      scores_by_candidate: { 'cand-a': 0.81, 'cand-a-worse': 0.99, 'cand_1234567890abcdef1234567890': 0.86 },
    });

    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    const reports = await screen.findByTestId('agentic-analytics-reports');
    expect(within(reports).queryByRole('img', { name: 'Gráfico de calidad frente a latencia' })).not.toBeInTheDocument();
    expect(within(reports).getByRole('heading', { name: 'Calidad por estrategia y ejecución' })).toBeInTheDocument();
    expect(within(reports).getByRole('img', { name: 'Barras comparativas de calidad' })).toBeInTheDocument();
    const table = within(reports).getByRole('table', { name: 'Mejor candidato medido por estrategia' });
    expect(within(table).getByRole('columnheader', { name: /ID evaluado/ })).toBeInTheDocument();
    expect(table).toHaveClass('w-full');
    expect(table).not.toHaveClass('w-max');
    expect(table.parentElement).toHaveClass('candidate-matrix');
    expect(table.closest('.overflow-x-auto')).toBeNull();
    expect(within(table).getByRole('columnheader', { name: /Estrategia/ })).toHaveClass('candidate-strategy');
    expect(within(table).getByText('Recuperación Léxica — BM25')).toHaveClass('candidate-strategy');
    expect(table).not.toHaveClass('min-w-[1400px]');
    expect(table.querySelectorAll('th')[table.querySelectorAll('th').length - 1]).toHaveTextContent('Parámetros');
    expect(within(table).getByRole('columnheader', { name: 'Número de fila' })).toHaveTextContent('#');
    expect(within(table).getByLabelText('Fila 1')).toHaveTextContent('1');
    expect(within(table).getByRole('button', { name: 'Ayuda sobre ID evaluado' })).toHaveAccessibleDescription(/Identificador interno de la configuración concreta/);
    const groups = within(reports).getByRole('group', { name: 'Métricas de comparación' });
    expect(within(groups).getByRole('button', { name: 'Calidad' })).toHaveAttribute('aria-pressed', 'true');
    expect(within(table).getByText('Recall@10')).toBeInTheDocument();
    expect(within(table).queryByText('P95')).toBeNull();
    fireEvent.click(within(groups).getByRole('button', { name: 'Latencia' }));
    expect(within(table).queryByText('Fallos')).toBeNull();
    expect(within(table).getByRole('button', { name: 'Ayuda sobre P95' })).toHaveAccessibleDescription(/95 % de las consultas tardó este tiempo o menos/);
    expect(within(table).getByText('30 ms')).toHaveAttribute('data-label', 'P95');
    fireEvent.click(within(table).getByRole('button', { name: 'Ordenar por P95' }));
    expect(within(within(table).getAllByRole('row')[1]).getByText('65 ms')).toBeInTheDocument();
    fireEvent.click(within(groups).getByRole('button', { name: 'Estabilidad' }));
    expect(within(table).queryByText('P95')).toBeNull();
    expect(within(table).getByText('Fallos')).toBeInTheDocument();
    expect(within(table).getByText('Estabilidad')).toBeInTheDocument();
    fireEvent.click(within(groups).getByRole('button', { name: 'Privacidad' }));
    expect(within(table).queryByText('Tokens')).toBeNull();
    expect(within(table).getByRole('button', { name: 'Ayuda sobre Texto externo' })).toHaveAccessibleDescription(/proveedores externos/);
    fireEvent.click(within(groups).getByRole('button', { name: 'Coste' }));
    expect(within(table).getByText('Tokens')).toBeInTheDocument();
    expect(within(table).queryByText('Texto externo')).toBeNull();
    const scoreHelp = within(table).getByRole('button', { name: 'Ayuda sobre Score' });
    fireEvent.focus(scoreHelp);
    const helpTooltip = await screen.findByTestId('column-help-tooltip');
    expect(helpTooltip.parentElement).toBe(document.body);
    expect(helpTooltip.closest('.analytics-table-scroll')).toBeNull();
    expect(helpTooltip).toHaveClass('fixed', 'whitespace-normal', 'break-words');
    expect(helpTooltip).toHaveTextContent(/Valor compuesto calculado por el backend/);
    fireEvent.blur(scoreHelp);
    await waitFor(() => expect(screen.queryByTestId('column-help-tooltip')).not.toBeInTheDocument());
    expect(within(table).getAllByText('0.100')[0]).toHaveAttribute('data-label', 'Coste proxy');
    fireEvent.click(within(groups).getByRole('button', { name: 'Calidad' }));
    expect(within(table).getByText('82.0%')).toHaveAttribute('data-label', 'NDCG@10');
    expect(within(table).getByText('cand-a')).toBeInTheDocument();
    expect(within(table).getByText('cand_123456…567890')).toHaveAccessibleName('ID evaluado completo: cand_1234567890abcdef1234567890');
    expect(within(table).queryByText('cand-a-worse')).not.toBeInTheDocument();
    const scoreColumn = within(table).getByRole('columnheader', { name: /Score/ });
    expect(scoreColumn).toHaveAttribute('aria-sort', 'none');
    fireEvent.click(within(table).getByRole('button', { name: 'Ordenar por Score' }));
    expect(scoreColumn).toHaveAttribute('aria-sort', 'descending');
    expect(within(within(table).getAllByRole('row')[1]).getByText('0.860')).toBeInTheDocument();
    fireEvent.click(within(table).getByRole('button', { name: 'Ordenar por Score' }));
    expect(scoreColumn).toHaveAttribute('aria-sort', 'ascending');
    expect(within(within(table).getAllByRole('row')[1]).getByText('0.810')).toBeInTheDocument();
    expect(within(table).queryByText(/"top_k": 10/)).not.toBeInTheDocument();
    const copyParameters = within(table).getByRole('button', { name: /Copiar parámetros de Recuperación Léxica — BM25, ID cand-a/ });
    fireEvent.mouseEnter(copyParameters);
    expect(copyParameters.getAttribute('title')).toContain('"top_k": 10');
    fireEvent.click(copyParameters);
    await waitFor(() => expect(writeText).toHaveBeenCalledWith('{\n  "top_k": 10\n}'));
    expect(await within(copyParameters).findByText('Copiado')).toBeVisible();
    expect(within(table).getByText(/Parámetros de Recuperación Léxica — BM25 copiados al portapapeles/)).toHaveAttribute('role', 'status');
    expect(screen.queryByTestId('toast')).toBeNull();
    writeText.mockRejectedValueOnce(new Error('Permission denied'));
    fireEvent.click(copyParameters);
    expect(await within(table).findByRole('alert')).toHaveTextContent('Error de copia');
    expect(copyParameters).toHaveTextContent('Reintentar');
    fireEvent.click(copyParameters);
    expect(await within(copyParameters).findByText('Copiado')).toBeVisible();
    expect(within(table).queryByRole('alert')).toBeNull();
    expect(within(table).queryByText(/"top_k": 10/)).not.toBeInTheDocument();
    expect(screen.queryByRole('dialog', { name: 'Configuración de Recuperación Léxica — BM25' })).not.toBeInTheDocument();
    expect(within(table).getByText('0.860')).toBeInTheDocument();
  });

  it('shows exported Pareto and sensitivity data without exposing raw analysis JSON', async () => {
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue({
      executive_recommendation: 'Compare la robustez de los finalistas.',
      best_configurations: { lexical_bm25: { top_k: 10 } },
      comparison: { candidate_id: 'cand-a', alternative_candidate_id: 'cand-b', inconclusive: true },
      pareto_front: ['cand-a', 'cand-b'],
      limitations: ['Hubo fallos parciales.'],
      metrics_by_candidate: {
        'cand-a': { candidate_id: 'cand-a', strategy_id: 'lexical_bm25' },
        'cand-b': { candidate_id: 'cand-b', strategy_id: 'dense_local' },
      },
      sensitivity: {
        step: 0.1,
        scenarios: 1001,
        winner_counts: { 'cand-a': 701, 'cand-b': 300 },
        winner_share: { 'cand-a': 0.7003, 'cand-b': 0.2997 },
        robust_candidate_id: 'cand-a',
      },
    });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    expect(screen.queryByText('Comparación pareada y evidencia estadística')).not.toBeInTheDocument();
    expect(screen.queryByText('Mejor configuración por estrategia')).not.toBeInTheDocument();
    const sensitivity = await screen.findByText('Sensibilidad a los pesos');
    expect(sensitivity.closest('details')).not.toHaveAttribute('open');
    fireEvent.click(sensitivity);
    expect(sensitivity.closest('details')).toHaveAttribute('open');
    expect(screen.getByText('Frente de Pareto').parentElement).toHaveTextContent('2 configuraciones (Recuperación Léxica — BM25, Dense local)');
    expect(screen.queryByText('Limitaciones')).toBeNull();
    expect(screen.queryByText('Hubo fallos parciales.')).toBeNull();
    const table = screen.getByRole('table', { name: 'Sensibilidad del resultado al variar los pesos' });
    expect(within(table).getByRole('columnheader', { name: 'Primeros puestos' })).toBeInTheDocument();
    expect(within(table).getByText('Recuperación Léxica — BM25')).toHaveAttribute('title', 'cand-a');
    expect(within(table).getByText('Dense local')).toHaveAttribute('title', 'cand-b');
    expect(table).not.toHaveTextContent(/cand-a|cand-b/);
    expect(within(table).getByText('701')).toBeInTheDocument();
    expect(within(table).getByText(/70(?:,0)?\s*%/)).toBeInTheDocument();
    expect(within(table).getByText('Más robusta')).toBeInTheDocument();
    expect(screen.queryByText(/winner_counts|robust_candidate_id/)).not.toBeInTheDocument();
  });

  it('renders question-type outcomes and failures as a readable table instead of raw JSON', async () => {
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue({
      executive_recommendation: 'Compare los resultados por tipo de pregunta.',
      metrics_by_candidate: {
        'cand-semantic': { candidate_id: 'cand-semantic', strategy_id: 'dense_local' },
      },
      by_question_type: {
        basic: {
          query_count: 2,
          observation_count: 4,
          successful_observation_count: 3,
          failure_count: 1,
          failure_rate: 0.25,
          evidence_level: 'descriptive',
          observed_strategy_ids: ['lexical_bm25', 'dense_local'],
          eligible_strategy_count: 2,
        },
        fact: {
          query_count: 1,
          observation_count: 3,
          failure_count: 0,
          evidence_level: 'descriptive',
          observed_strategy_ids: ['hybrid_rrf'],
          eligible_strategy_count: 3,
        },
        semantic: {
          query_count: 10,
          observation_count: 20,
          successful_observation_count: 20,
          failure_count: 0,
          failure_rate: 0,
          evidence_level: 'supported',
          classification: 'recomendación respaldada',
          observed_candidate_id: 'cand-semantic',
          recommended_candidate_id: 'cand-semantic',
          recommended_strategy_id: 'dense_local',
        },
      },
    });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    const title = await screen.findByRole('heading', { name: 'Resultados y fallos por tipo de pregunta' });
    expect(title.closest('section')).toHaveClass('panel', 'overflow-hidden');
    expect(title.parentElement).toHaveClass('border-b', 'border-line');
    const table = screen.getByRole('table', { name: 'Resultados y fallos por tipo de pregunta' });
    expect(within(table).getByRole('columnheader', { name: 'Evaluaciones' })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: 'Sin fallos' })).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: 'Fallos' })).toBeInTheDocument();
    expect(within(table).getByRole('row', { name: /Básica 2 4 3 1 \(25\s*%\).*Muestra evaluada.*BM25.*Dense.*Empate observado/ })).toBeInTheDocument();
    expect(within(table).getByRole('row', { name: /Factual.*RRF.*Mayor puntuación observada/ })).toBeInTheDocument();
    expect(within(table).getByRole('row', { name: /Semántica 10 20 20 0 \(0\s*%\).*Con respaldo estadístico.*Dense.*Recomendada/ })).toBeInTheDocument();
    expect(screen.queryByText(/query_count|failure_count|recommended_strategy_id/)).not.toBeInTheDocument();
  });

  it('keeps the reference score independent from simulated priorities and explains failures', async () => {
    const report = {
      metrics_by_candidate: {
        a: { strategy_id: 'lexical_bm25', correctness: 1, latency_p95_ms: 100, cost_proxy: 1, stability: 1 },
        b: { strategy_id: 'dense_local', correctness: 0.6, latency_p95_ms: 10, cost_proxy: 1, stability: 1 },
      },
      best_by_strategy: { lexical_bm25: 'a', dense_local: 'b' },
      by_question_type: { basic: { query_count: 1, observation_count: 36, failure_count: 2 } },
    };
    const entry = {
      id: 'archive', archived: true, status: 'completed' as const, project_id: 'p', report,
      plan: { weights: { quality: 55, latency: 15, cost: 15, privacy: 10, stability: 5 } },
      result: { report_label: 'TFE', question_details: { basic: {
        strategies: ['dense_local'], score: 0.934,
        failures: [{ strategy: 'agentic_dense', reason: 'token_budget', count: 2 }],
      } } },
    };
    vi.mocked(ragApi.listCalibrationExperiments).mockResolvedValue([entry]);
    vi.mocked(ragApi.getCalibrationExperiment).mockResolvedValue(entry);
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue(report);
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });
    const comparator = within(await screen.findByRole('region', { name: 'Comparador de estrategias' }));
    expect(comparator.getByRole('button', { name: 'Por criterio' })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(comparator.getByRole('button', { name: 'Multicriterio' }));
    expect(comparator.getByRole('status')).toHaveTextContent('BM25 · 85,00');
    fireEvent.click(comparator.getByRole('button', { name: 'Latencia' }));
    expect(comparator.getByRole('status')).toHaveTextContent('Dense local · 90,00');
    fireEvent.change(comparator.getByRole('slider', { name: 'Peso de Calidad' }), { target: { value: '26' } });
    expect(comparator.getByRole('status')).toHaveTextContent('Total 101 %');
    expect(comparator.queryByRole('list')).toBeNull();
    const table = screen.getByRole('table', { name: 'Mejor candidato medido por estrategia' });
    expect(table.querySelector('[data-best]')).toBeNull();
    fireEvent.change(comparator.getByRole('slider', { name: 'Peso de Latencia' }), { target: { value: '54' } });
    expect(comparator.getByRole('status')).toHaveTextContent('Dense local · 89,60');
    expect(table.querySelector('[data-best]')).toHaveTextContent('89,60');
    fireEvent.click(comparator.getByRole('button', { name: 'Original' }));
    expect(comparator.getByRole('status')).toHaveTextContent('BM25 · 85,00');
    expect(table.querySelector('[data-best]')).toHaveTextContent('85,00');
    const row = screen.getByRole('row', { name: /Básica.*Caso individual.*Dense local.*93,40/ });
    fireEvent.click(within(row).getByText('Ver motivo'));
    expect(within(row).getByText(/2 por límite de tokens/)).toBeVisible();
    expect(report.by_question_type.basic).toEqual({ query_count: 1, observation_count: 36, failure_count: 2 });
  });

  it('synchronizes both controls across all criteria, including ties and weighted profiles', async () => {
    const report = {
      best_configurations: { lexical_bm25: { mean_quality: 0.1 }, dense_local: { mean_quality: 0.99 } },
      metrics_by_candidate: {
        a: { strategy_id: 'lexical_bm25', correctness: 0.9, latency_p95_ms: 55, cost_proxy: 1, external_context_chars: 30, stability: 1 },
        b: { strategy_id: 'dense_local', correctness: 0.5, latency_p95_ms: 50, cost_proxy: 2, external_context_chars: 10, stability: 1 },
        c: { strategy_id: 'dense_openai', correctness: 0.8, latency_p95_ms: 500, cost_proxy: 3, external_context_chars: 50, stability: 1 },
      },
      scores_by_candidate: { a: 0.8, b: 0.6, c: 0.4 },
    };
    const snapshot = JSON.stringify(report);
    const entry = {
      id: 'reference', archived: true, status: 'completed' as const, project_id: 'p', report,
      plan: { weights: { quality: 55, latency: 15, cost: 15, privacy: 10, stability: 5 } },
      result: { report_label: 'TFE' },
    };
    vi.mocked(ragApi.listCalibrationExperiments).mockResolvedValue([entry]);
    vi.mocked(ragApi.getCalibrationExperiment).mockResolvedValue(entry);
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue(report);
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });
    const comp = within(await screen.findByRole('region', { name: 'Comparador de estrategias' }));
    const table = screen.getByRole('table', { name: 'Mejor candidato medido por estrategia' });
    const tabs = within(screen.getByRole('group', { name: 'Métricas de comparación' }));
    const groups = ['Calidad', 'Latencia', 'Coste', 'Privacidad', 'Estabilidad'];
    const winners = ['BM25', 'Dense local', 'BM25', 'Dense local', 'BM25'];
    for (const multi of [false, true]) {
      fireEvent.click(comp.getByRole('button', { name: multi ? 'Multicriterio' : 'Por criterio' }));
      for (const [i, name] of groups.entries()) {
        const button = comp.getByRole('button', { name });
        const tab = tabs.getByRole('button', { name: new RegExp('^' + name) });
        fireEvent.click(i % 2 === Number(multi) ? button : tab);
        expect(button).toHaveAttribute('aria-pressed', 'true');
        expect(tab).toHaveAttribute('aria-pressed', 'true');
        const best = table.querySelectorAll('td[data-best]');
        expect(best).toHaveLength(!multi && i === 4 ? 3 : 1);
        const winner = multi && i === 1 ? 'BM25' : winners[i];
        expect(best[0].closest('tr')).toHaveTextContent(winner);
        expect(comp.getByRole('status')).toHaveTextContent(winner);
        expect(comp.getByRole('status')).toHaveTextContent(best[0].textContent!);
        if (!multi && i === 4) {
          expect(comp.getByRole('status')).toHaveTextContent('BM25 · Dense local · Dense OpenAI');
          expect(within(table).getAllByText('Primer puesto compartido')).toHaveLength(3);
        }
      }
    }
    fireEvent.click(comp.getByRole('button', { name: 'Original' }));
    expect(comp.getByRole('status')).toHaveTextContent('BM25 · 80,00');
    expect(table.querySelector('[data-best]')).toHaveTextContent('80,00');
    expect(JSON.stringify(report)).toBe(snapshot);
  });

  it('hides Analytics when no automatic reports exist', async () => {
    vi.mocked(ragApi.listCalibrationExperiments).mockResolvedValue([]);

    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    await waitFor(() => expect(document.getElementById('agentic-analytics')).toBeNull());
    expect(screen.queryByRole('heading', { name: 'Reportes' })).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Mensaje para el asesor')).not.toBeInTheDocument();
  });

  it('shows a minimizable campaign chat launcher only while the analytics container intersects the viewport', async () => {
    let callback: IntersectionObserverCallback = () => undefined;
    let options: IntersectionObserverInit | undefined;
    class TestIntersectionObserver implements IntersectionObserver {
      readonly root = null;
      readonly rootMargin = '0px';
      readonly thresholds = [0];
      constructor(next: IntersectionObserverCallback, nextOptions?: IntersectionObserverInit) { callback = next; options = nextOptions; }
      disconnect() {}
      observe() {}
      takeRecords() { return []; }
      unobserve() {}
    }
    vi.stubGlobal('IntersectionObserver', TestIntersectionObserver);
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    const chat = await screen.findByLabelText('Chat del informe de calibración');
    const panel = document.getElementById('agentic-analytics')!;
    const chatHeading = within(chat).getByRole('heading', { name: 'Chat', hidden: true });
    expect(chatHeading).toBeInTheDocument();
    expect(chatHeading.parentElement).toHaveClass('rounded-t-2xl', 'bg-[#c74634]', 'border-[#a93427]', 'py-1');
    expect(options).toEqual({ threshold: 0 });
    expect(chat).toHaveClass('bottom-14', 'h-[min(38rem,calc(100vh-5rem))]', 'overflow-hidden', 'lg:flex');
    expect(chat).not.toHaveClass('top-1/2', '-translate-y-1/2');
    expect(chat).toHaveAttribute('aria-hidden', 'true');
    expect(chat).toHaveAttribute('inert');

    act(() => callback([{ isIntersecting: true } as IntersectionObserverEntry], {} as IntersectionObserver));
    const launcher = screen.getByRole('button', { name: 'Abrir chat del informe de calibración' });
    expect(launcher).toHaveAttribute('aria-hidden', 'false');
    expect(launcher).not.toHaveAttribute('inert');
    expect(chat).toHaveAttribute('aria-hidden', 'true');
    fireEvent.click(launcher);
    expect(chat).toHaveAttribute('aria-hidden', 'false');
    expect(chat).not.toHaveAttribute('inert');
    expect(launcher).toHaveAttribute('aria-hidden', 'true');
    fireEvent.click(screen.getByRole('button', { name: 'Minimizar chat del informe' }));
    expect(chat).toHaveAttribute('aria-hidden', 'true');
    expect(launcher).toHaveAttribute('aria-hidden', 'false');
    fireEvent.click(launcher);
    screen.getByLabelText('Mensaje para el asesor').focus();
    expect(document.activeElement).toBe(screen.getByLabelText('Mensaje para el asesor'));
    act(() => callback([{ isIntersecting: false } as IntersectionObserverEntry], {} as IntersectionObserver));
    expect(chat).toHaveAttribute('aria-hidden', 'true');
    expect(chat).toHaveAttribute('inert');
    expect(document.activeElement).toBe(panel);
  });

  it.each([
    { ci95: null, explanation: /No se calculó un intervalo de confianza/ },
    { ci95: [-0.2, 0.1], explanation: /intervalo de confianza incluye cero/ },
    { ci95: [-0.3, -0.1], explanation: /holdout contradice la superioridad/ },
    { ci95: [0.2, -0.1], explanation: /No hay un intervalo de confianza válido/ },
  ])('integrates an inconclusive result with CI $ci95 and the campaign timestamp', async ({ ci95, explanation }) => {
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue({
      executive_recommendation: 'El holdout contradice la superioridad prerregistrada de s1.',
      inconclusive: true,
      comparison: { ci95 },
      alternative_candidate_id: 'cand-b',
      scores_by_candidate: { 'cand-a': 0.872, 'cand-b': 0.791 },
      metrics_by_candidate: { 'cand-a': { strategy_id: 'lexical_bm25' }, 'cand-b': { strategy_id: 'dense_local' } },
      when_to_use: { lexical_bm25: ['[contexto del usuario] Consultas legales con terminología exacta.', '[evidencia medida] Calidad agregada 0.954 en 5 observaciones.'] },
      when_to_avoid: { lexical_bm25: ['[evidencia medida] Latencia p95 6807 ms.'] },
    });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    const picker = await screen.findByLabelText('Seleccionar reportes para comparar');
    expect(picker).toHaveTextContent(/Corpus A · \d{4}-\d{2}-\d{2}-\d{6}/);
    expect(picker).not.toHaveTextContent('automático');
    const recommendation = await screen.findByLabelText('Recomendación ejecutiva');
    expect(recommendation).toHaveClass('w-full');
    expect(within(recommendation).getByText(/BM25 lidera la puntuación global con 87,20 de 100/)).toBeInTheDocument();
    expect(within(recommendation).queryByText('Resultado no concluyente')).not.toBeInTheDocument();
    expect(within(recommendation).getByText(explanation)).toBeInTheDocument();
    if (!ci95 || ci95[1] < 0) {
      expect(within(recommendation).queryByText(/incluye cero/)).not.toBeInTheDocument();
    }
    if (!ci95 || ci95[0] > ci95[1]) {
      expect(within(recommendation).queryByText(/IC del 95 %/)).not.toBeInTheDocument();
    } else {
      expect(within(recommendation).getByText(/IC del 95 %/)).toHaveTextContent(
        `[${ci95[0].toLocaleString('es-ES')} a ${ci95[1].toLocaleString('es-ES')}]`,
      );
    }
    expect(within(recommendation).getByText('Criterios prácticos para Recuperación Léxica — BM25')).toBeInTheDocument();
    expect(within(recommendation).getByText((_, element) => element?.tagName === 'P' && /Cuándo usar:.*Consultas legales con terminología exacta.*Calidad agregada 0.954/.test(element.textContent ?? ''))).toBeInTheDocument();
    expect(within(recommendation).getByText((_, element) => element?.tagName === 'P' && /Cuándo evitar:.*Latencia p95 6807 ms/.test(element.textContent ?? ''))).toBeInTheDocument();
    expect(screen.queryByText(/"lexical_bm25"/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Resultado inconcluso:/)).not.toBeInTheDocument();
    expect(screen.queryByText('Confianza')).not.toBeInTheDocument();
    expect(screen.queryByText('Estrategia recomendada')).not.toBeInTheDocument();
    expect(screen.queryByText('Alternativa')).not.toBeInTheDocument();
  });

  it('shows the paired quality interval in finalist order even for a confirmed result', async () => {
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue({
      executive_recommendation: 'Ventaja confirmada en validación.',
      inconclusive: false,
      comparison: {
        candidate_id: 'second', alternative_candidate_id: 'first',
        ci95: [0.01234, 0.231], paired_queries: 8, paired_quality_delta: 0.12, score_delta: 0.99,
      },
      metrics_by_candidate: { first: { strategy_id: 'lexical_bm25' }, second: { strategy_id: 'hybrid_rrf' } },
    });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });
    const result = within(await screen.findByLabelText('Recomendación ejecutiva'));
    expect(result.getByText(/RRF menos Recuperación Léxica — BM25/)).toBeInTheDocument();
    expect(result.getByText('IC del 95 % [0,01234 a 0,231]')).toBeInTheDocument();
    expect(result.getByText('Diferencia media 0,12')).toBeInTheDocument();
    expect(result.getByText('8 preguntas emparejadas')).toBeInTheDocument();
  });

  it('offers useful parameter recommendations and applies them without starting another run', async () => {
    const calibration = {
      evaluation_file: null, strategies: ['lexical_bm25'], sample_size: 5,
      weights: { quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 },
      max_p95_ms: null, allow_external_reranking: false, allow_agentic_processing: false,
      strategy_configs: { lexical_bm25: { top_k: 20, candidate_k: 20 } },
    };
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue({
      executive_recommendation: 'Ajuste BM25.',
      stop_reason: 'Se agotó el presupuesto aprobado; aplique el finalista antes de otro RUN.',
      parameter_recommendations: [{
        recommendation_id: 'recommendation_1', strategy_id: 'lexical_bm25', kind: 'tested_finalist',
        current_parameters: { top_k: 10 }, proposed_parameters: { top_k: 20 }, parameter_ranges: { top_k: [10, 20] },
        hypothesis: 'Más cobertura', reason: 'Mejoró el recall.', reason_source: 'measured_evidence', expected_delta: { quality: 0.08 }, ci95: { low: 0.02, high: 0.14 }, evidence_trial_ids: ['trial_1'], confidence: 'high', status: 'pending',
      }],
    });
    vi.mocked(ragApi.applyCalibrationExperimentRecommendations).mockResolvedValue({ experiment_id: 'experiment_1', calibration, applied_recommendation_ids: ['recommendation_1'] });
    const applied = vi.fn();
    render(<AgenticCalibrationAnalyticsPanel onRecommendationsApplied={applied} />, { wrapper });

    const dialog = await screen.findByRole('dialog', { name: 'Parámetros recomendados' });
    const recommendation = within(dialog).getByRole('checkbox', { name: /BM25/i });
    expect(recommendation).not.toBeChecked();
    expect(within(dialog).getByRole('button', { name: 'Usar estos parámetros' })).toBeDisabled();
    fireEvent.click(recommendation);
    fireEvent.click(within(dialog).getByRole('button', { name: 'Usar estos parámetros' }));

    await waitFor(() => expect(ragApi.applyCalibrationExperimentRecommendations).toHaveBeenCalledWith('experiment_1', ['recommendation_1']));
    expect(applied).toHaveBeenCalledWith('project-a', calibration);
    expect(screen.queryByRole('dialog', { name: 'Parámetros recomendados' })).not.toBeInTheDocument();
  });

  it('does not open a recommendation popup when convergence has no useful recommendation', async () => {
    vi.mocked(ragApi.getCalibrationExperimentReport).mockResolvedValue({
      executive_recommendation: 'Mantenga la configuración actual.',
      stop_reason: 'Dos campañas comparables no encontraron una mejora útil.',
      next_recommendation: null,
      parameter_recommendations: [],
    });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    expect(await screen.findByText('No se recomienda otra prueba')).toBeInTheDocument();
    expect(screen.queryByRole('dialog', { name: 'Parámetros recomendados' })).not.toBeInTheDocument();
  });

  it('renders advisor proposals and approval saves the next baseline without executing', async () => {
    const calibration = { strategies: ['lexical_bm25'], sample_size: 5, weights: { quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 }, allow_external_reranking: false, allow_agentic_processing: false, strategy_configs: { lexical_bm25: { top_k: 20, candidate_k: 20 } } };
    vi.mocked(ragApi.getCalibrationConfig).mockResolvedValue(calibration);
    vi.mocked(ragApi.sendCalibrationExperimentAdvisorMessage).mockImplementation(async (_id, payload) => {
      if ('message' in payload) return {
        experiment_id: 'experiment_1', message: 'Propongo ampliar la cobertura.', proposal_id: 'proposal_1', requires_approval: true,
        proposal: { strategy_id: 'lexical_bm25', parameters: { top_k: 20 }, hypothesis: 'Aumentar recall.', referenced_trial_ids: ['trial_1'], status: 'pending' },
      };
      return {
        experiment_id: 'experiment_1', message: 'Los parámetros se guardaron para el siguiente RUN.', proposal_id: 'proposal_1', requires_approval: false,
        proposal: { strategy_id: 'lexical_bm25', parameters: { top_k: 20 }, hypothesis: 'Aumentar recall.', referenced_trial_ids: ['trial_1'], status: 'applied' },
      };
    });
    const applied = vi.fn();
    render(<AgenticCalibrationAnalyticsPanel onRecommendationsApplied={applied} />, { wrapper });
    fireEvent.click(await screen.findByRole('button', { name: 'Abrir chat del informe de calibración' }));
    const composer = await screen.findByLabelText('Mensaje para el asesor');
    fireEvent.change(composer, { target: { value: '¿Qué parámetro probarías?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Enviar' }));

    const proposal = await screen.findByRole('region', { name: 'Propuesta del asesor' });
    expect(within(proposal).getByText(/top_k/)).toBeInTheDocument();
    fireEvent.click(within(proposal).getByRole('button', { name: 'Aprobar' }));
    await waitFor(() => expect(ragApi.sendCalibrationExperimentAdvisorMessage).toHaveBeenLastCalledWith('experiment_1', { proposal_id: 'proposal_1', decision: 'approve' }));
    expect(applied).toHaveBeenCalledWith('project-a', calibration);
    expect(await screen.findByText('Aplicada')).toBeInTheDocument();
  });

  it('disables the advisor for archived reports', async () => {
    vi.mocked(ragApi.listCalibrationExperiments).mockResolvedValue([{ id: 'experiment_1', project_id: 'project-a', corpus_name: 'Corpus A', status: 'completed', archived: true }]);
    vi.mocked(ragApi.getCalibrationExperiment).mockResolvedValue({ id: 'experiment_1', project_id: 'project-a', status: 'completed', archived: true });
    render(<AgenticCalibrationAnalyticsPanel />, { wrapper });

    expect(await screen.findByText(/Este informe está archivado/)).toBeInTheDocument();
    fireEvent.click(await screen.findByRole('button', { name: 'Abrir chat del informe de calibración' }));
    expect(screen.getByLabelText('Mensaje para el asesor')).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Enviar' })).toBeDisabled();
  });
});
