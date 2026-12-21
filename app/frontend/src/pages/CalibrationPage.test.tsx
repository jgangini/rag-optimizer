import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { ReactNode } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { ragApi } from '../api';
import { CalibrationWorkbench } from './CalibrationPage';

vi.mock('../api', () => ({
  ragApi: {
    listProjects: vi.fn(), listStrategies: vi.fn(), getCalibrationConfig: vi.fn(), getProviderSettings: vi.fn(),
    analyzeCalibrationExperimentContext: vi.fn(), createCalibrationExperiment: vi.fn(), approveCalibrationExperiment: vi.fn(), deleteCalibrationExperiment: vi.fn(),
    getCalibrationExperiment: vi.fn(), startIndex: vi.fn(), getJob: vi.fn(),
  },
}));

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return <QueryClientProvider client={client}><MemoryRouter>{children}</MemoryRouter></QueryClientProvider>;
}

const plan = {
  plan_hash: 'plan_hash_1',
  limits: { max_candidates_per_strategy: 4, holdout_fraction: 0.25, final_repetitions: 2 },
  budget: { max_questions: 5, max_tokens: 5_150_000, max_remote_calls: 505, estimated_duration_seconds: 2_280 },
};

describe('CalibrationWorkbench', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(ragApi.listProjects).mockResolvedValue([{ id: 'project-a', name: 'Proyecto A', corpus_path: 'D:/fixture', created_at: '2026-07-06T00:00:00Z', index_revision: 'revision', lexical_ready: true, dense_ready: true, openai_dense_ready: true, benchmark_status: 'ready', manifest_counts: { documents: 50, queries: 5 } }]);
    vi.mocked(ragApi.listStrategies).mockResolvedValue([{ id: 'lexical_bm25', label: 'BM25', description: 'Exacta', requires_dense: false, reranker: 'none', agentic: false, remote_context: false, available: true, location: 'local' }]);
    vi.mocked(ragApi.getCalibrationConfig).mockResolvedValue({ evaluation_file: null, strategies: ['lexical_bm25'], sample_size: 5, weights: { quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 }, max_p95_ms: null, allow_external_reranking: false, allow_agentic_processing: false, strategy_configs: { lexical_bm25: { top_k: 10, candidate_k: 10 } } });
    vi.mocked(ragApi.getProviderSettings).mockResolvedValue({ openai: { configured: true, masked_key: '••••1234' }, cohere: { configured: false, masked_key: null }, calibration_advisor: { model: 'gpt-5.5', available_models: ['gpt-5.5'], generation_model: 'generator-model', evaluation_model: 'judge-model' } });
    vi.mocked(ragApi.createCalibrationExperiment).mockResolvedValue({ id: 'experiment_1', project_id: 'project-a', status: 'awaiting_approval', plan });
    vi.mocked(ragApi.approveCalibrationExperiment).mockResolvedValue({ id: 'experiment_1', project_id: 'project-a', status: 'running' });
    vi.mocked(ragApi.getCalibrationExperiment).mockResolvedValue({ id: 'experiment_1', project_id: 'project-a', status: 'running' });
    vi.mocked(ragApi.deleteCalibrationExperiment).mockResolvedValue({ status: 'cancelled' });
    vi.mocked(ragApi.startIndex).mockResolvedValue({ job_id: 'index_1' });
    vi.mocked(ragApi.getJob).mockResolvedValue({ id: 'index_1', project_id: 'project-a', kind: 'index', status: 'completed', config: {}, result: {}, error: null, created_at: '2026-07-06T00:00:00Z', updated_at: '2026-07-06T00:00:01Z' });
  });

  it('starts the automatic experiment directly and skips analysis when context is empty', async () => {
    render(<CalibrationWorkbench />, { wrapper });
    expect(await screen.findByRole('heading', { name: 'RAG Optimizer' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Optimizar con agente' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Save' })).not.toBeInTheDocument();
    const lexical = await screen.findByRole('checkbox', { name: /BM25/i });
    await waitFor(() => expect(lexical).toBeChecked());
    expect(screen.getByRole('region', { name: 'Estrategias y parámetros iniciales' })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Parámetros del Agente' })).not.toBeInTheDocument();
    expect(screen.queryByRole('combobox', { name: 'Modo del Agente' })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'RUN' }));
    const dialog = await screen.findByRole('dialog', { name: 'RAG Optimizer' });
    expect(dialog).toHaveClass('max-w-5xl');
    const useCaseInput = within(dialog).getByLabelText('Contexto de uso opcional');
    expect(useCaseInput).toHaveAttribute('maxlength', '4000');
    expect(useCaseInput).toHaveClass('min-h-56', 'calibration-use-case');
    expect(dialog).not.toHaveTextContent('store=False');
    expect(ragApi.createCalibrationExperiment).not.toHaveBeenCalled();
    fireEvent.click(within(dialog).getByRole('button', { name: 'Aceptar' }));
    await waitFor(() => expect(ragApi.createCalibrationExperiment).toHaveBeenCalledWith('project-a', expect.objectContaining({ optimization_mode: 'auto', advisor_model: 'gpt-5.5', use_case_context: null, calibration: expect.objectContaining({ sample_size: 5, evaluation_file: null }) })));
    expect(ragApi.analyzeCalibrationExperimentContext).not.toHaveBeenCalled();
    await waitFor(() => expect(ragApi.approveCalibrationExperiment).toHaveBeenCalledWith('experiment_1', 'plan_hash_1'));
    const progressDialog = screen.getByRole('dialog', { name: 'RAG Optimizer' });
    expect(within(progressDialog).queryByLabelText('Contexto de uso opcional')).not.toBeInTheDocument();
    expect(within(progressDialog).getByTestId('calibration-loading-overlay')).toBeInTheDocument();
    expect(screen.getAllByRole('dialog', { name: 'RAG Optimizer' })).toHaveLength(1);
    expect(within(progressDialog).queryByTestId('calibration-strategy-progress')).not.toBeInTheDocument();
    expect(within(progressDialog).getByText(/no incluye el detalle por estrategia/i)).toBeInTheDocument();
    expect(screen.queryByText('Contexto incorporado')).not.toBeInTheDocument();
  });

  it('reports the identifier of a newly completed experiment to its parent', async () => {
    vi.mocked(ragApi.getCalibrationExperiment).mockResolvedValue({ id: 'experiment_1', project_id: 'project-a', status: 'completed' });
    const onExperimentCompleted = vi.fn();
    render(<CalibrationWorkbench onExperimentCompleted={onExperimentCompleted} />, { wrapper });
    await waitFor(() => expect(screen.getByRole('checkbox', { name: /BM25/i })).toBeChecked());

    fireEvent.click(screen.getByRole('button', { name: 'RUN' }));
    const dialog = await screen.findByRole('dialog', { name: 'RAG Optimizer' });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Aceptar' }));

    await waitFor(() => expect(ragApi.approveCalibrationExperiment).toHaveBeenCalled());
    await waitFor(() => expect(onExperimentCompleted).toHaveBeenCalledTimes(1));
    expect(onExperimentCompleted).toHaveBeenCalledWith('experiment_1');
  });

  it('prepares required indexes before it automatically starts the plan', async () => {
    vi.mocked(ragApi.listProjects).mockResolvedValue([{ id: 'project-a', name: 'Proyecto A', corpus_path: 'D:/fixture', created_at: '2026-07-06T00:00:00Z', index_revision: 'revision', lexical_ready: false, dense_ready: true, openai_dense_ready: true, benchmark_status: 'ready', manifest_counts: { documents: 50, queries: 5 } }]);
    render(<CalibrationWorkbench />, { wrapper });
    const strategy = await screen.findByRole('checkbox', { name: /BM25/i });
    await waitFor(() => expect(strategy).toBeChecked());

    fireEvent.click(screen.getByRole('button', { name: 'RUN' }));
    const dialog = await screen.findByRole('dialog', { name: 'RAG Optimizer' });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Aceptar' }));

    await waitFor(() => expect(ragApi.startIndex).toHaveBeenCalledWith('project-a', false, false, false));
    await waitFor(() => expect(ragApi.approveCalibrationExperiment).toHaveBeenCalledWith('experiment_1', 'plan_hash_1'));
    expect(screen.getByTestId('calibration-loading-overlay')).toBeInTheDocument();
  });

  it('shows real per-strategy progress and marks only the reported strategy as active', async () => {
    const profiles = Array.from({ length: 9 }, (_, index) => ({
      id: `strategy_${index + 1}`,
      label: `Estrategia ${index + 1}`,
      description: 'Prueba',
      requires_dense: false,
      reranker: 'none' as const,
      agentic: false,
      remote_context: false,
      available: true,
      location: 'local' as const,
    }));
    const progressStates = ['completed', 'running', 'completed', 'failed'] as const;
    const trialPhases = ['baseline', 'exploration', 'retrieval', 'validation'] as const;
    const completedQuestions = [5, 3, 5, 2] as const;
    vi.mocked(ragApi.listStrategies).mockResolvedValue(profiles);
    vi.mocked(ragApi.getCalibrationConfig).mockResolvedValue({
      evaluation_file: null,
      strategies: profiles.map((profile) => profile.id),
      sample_size: 5,
      weights: { quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 },
      max_p95_ms: null,
      allow_external_reranking: false,
      allow_agentic_processing: false,
      strategy_configs: Object.fromEntries(profiles.map((profile) => [profile.id, { top_k: 10, candidate_k: 10 }])),
    });
    vi.mocked(ragApi.getCalibrationExperiment).mockResolvedValue({
      id: 'experiment_1',
      project_id: 'project-a',
      status: 'running',
      progress: {
        completed_trials: 1,
        total_trials: 25,
        completed_queries: 3,
        total_queries: 5,
        active_strategy_id: 'strategy_2',
        active_trial_id: 'trial_2',
        completed_query_evaluations: 8,
        max_query_evaluations: 45,
        strategy_progress: profiles.map((profile, index) => ({
          strategy_id: profile.id,
          status: progressStates[index] ?? 'pending',
          is_final: index === 0,
          completed_trials: index === 0 || index === 2 ? 1 : 0,
          total_trials: index < 4 ? 1 : 0,
          completed_queries: completedQuestions[index] ?? 0,
          total_queries: index < 4 ? 5 : 0,
          latest_trial: index < 4 ? {
            trial_id: `trial_${index + 1}`,
            candidate_id: `candidate_${index + 1}`,
            phase: trialPhases[index]!,
            ordinal: index + 1,
            status: progressStates[index]!,
            completed_queries: completedQuestions[index]!,
            total_queries: 5,
            error: index === 3 ? 'El proveedor no respondió.' : null,
          } : null,
        })),
      },
    });

    render(<CalibrationWorkbench />, { wrapper });
    await waitFor(() => expect(screen.getByRole('checkbox', { name: 'Seleccionar Estrategia 1' })).toBeChecked());
    fireEvent.click(screen.getByRole('button', { name: 'RUN' }));
    const reviewDialog = await screen.findByRole('dialog', { name: 'RAG Optimizer' });
    fireEvent.click(within(reviewDialog).getByRole('button', { name: 'Aceptar' }));

    await waitFor(() => expect(ragApi.approveCalibrationExperiment).toHaveBeenCalled());
    const progressList = await screen.findByTestId('calibration-strategy-progress');
    const progressDialog = screen.getByRole('dialog', { name: 'RAG Optimizer' });
    expect(within(progressList).getAllByRole('listitem')).toHaveLength(9);
    expect(within(progressList).getByText('Completada')).toBeInTheDocument();
    expect(within(progressList).getByText('Etapa completada')).toBeInTheDocument();
    expect(within(progressList).getByText('Fallida')).toBeInTheDocument();
    expect(within(progressList).getByText('Procesando · 3 de 5 preguntas')).toBeInTheDocument();
    expect(within(progressList).queryByText(/Trial \d/)).not.toBeInTheDocument();
    expect(within(progressList).getByText('El proveedor no respondió.')).toBeInTheDocument();
    const activeItem = within(progressList).getByText('2. Estrategia 2').closest('li');
    expect(activeItem).toHaveAttribute('aria-current', 'step');
    expect(within(progressDialog).getByText('Trial 2 de hasta 25 · pregunta 3 de 5')).toBeInTheDocument();
    expect(within(progressDialog).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '18');
    expect(within(progressDialog).queryByRole('button', { name: 'Cerrar' })).not.toBeInTheDocument();
  });

  it('analyses explicit context and applies only selected suggestions to the frozen plan', async () => {
    vi.mocked(ragApi.analyzeCalibrationExperimentContext).mockResolvedValue({
      context: {
        original_description: 'Soporte interno', normalized_summary: 'Asistente de soporte interno.', objectives: ['Priorizar calidad'], priority_question_types: ['procedural'], origin: 'user', accepted_suggestion_ids: [],
        suggestions: [
          { suggestion_id: 'suggestion_1', field: 'weights.privacy', current_value: 0.1, proposed_value: 0.15, rationale: 'La privacidad es prioritaria.' },
          { suggestion_id: 'suggestion_3', field: 'weights.cost', current_value: 0.15, proposed_value: 0.1, rationale: 'El coste cede cinco puntos.' },
          { suggestion_id: 'suggestion_2', field: 'weights.stability', current_value: 0.05, proposed_value: 0.1, rationale: 'Se priorizan ejecuciones sin fallos.' },
        ],
      },
    });
    render(<CalibrationWorkbench />, { wrapper });
    const strategy = await screen.findByRole('checkbox', { name: /BM25/i });
    await waitFor(() => expect(strategy).toBeChecked());
    const runButton = screen.getByRole('button', { name: 'RUN' });
    await waitFor(() => expect(runButton).toBeEnabled());
    fireEvent.click(runButton);
    const dialog = await screen.findByRole('dialog', { name: 'RAG Optimizer' });
    fireEvent.change(within(dialog).getByLabelText('Contexto de uso opcional'), { target: { value: 'Soporte interno' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Aceptar' }));
    expect(await within(dialog).findByText('Asistente de soporte interno.')).toBeInTheDocument();
    expect(within(dialog).getByText('2. Plan')).toHaveClass('border-[#c74634]');
    expect(within(dialog).queryByLabelText('Contexto de uso opcional')).not.toBeInTheDocument();
    const guidance = within(dialog).getByText((_text, element) => element?.tagName === 'P' && element.textContent?.startsWith('Marque las sugerencias') === true);
    expect(guidance).toHaveClass('text-sm', 'leading-6', 'text-slate-700');
    expect(guidance).not.toHaveClass('text-xs');
    expect(guidance).toHaveTextContent('misma escala porcentual 0–100');
    expect(guidance).toHaveTextContent('Una prioridad de 55 % o 90 % no equivale a ese porcentaje de precisión');
    expect(guidance).toHaveTextContent('Estabilidad prioriza ejecuciones completadas sin error');
    expect(within(dialog).queryByRole('note')).not.toBeInTheDocument();
    expect(within(dialog).getByRole('checkbox', { name: /Estabilidad.*5 %.*10 %/i })).not.toBeChecked();
    const suggestion = within(dialog).getByRole('checkbox', { name: /Privacidad.*10 %.*15 %/i });
    expect(suggestion).not.toBeChecked();
    fireEvent.click(suggestion);
    const distributionStatus = within(dialog).getByRole('status');
    const contextBlock = within(dialog).getByRole('region', { name: 'Contexto preparado' });
    expect(distributionStatus).toHaveTextContent('105 %');
    expect(contextBlock).not.toContainElement(distributionStatus);
    expect(contextBlock.nextElementSibling).toBe(distributionStatus);
    expect(within(dialog).getByRole('button', { name: 'Iniciar optimización' })).toBeDisabled();
    const finalWeights = within(dialog).getByRole('group', { name: 'Distribución final' });
    expect(within(finalWeights).getByRole('spinbutton', { name: 'Privacidad: porcentaje final' })).toHaveValue(15);
    const finalCost = within(finalWeights).getByRole('spinbutton', { name: 'Coste: porcentaje final' });
    expect(finalCost).toHaveValue(15);
    expect(finalCost).toHaveAttribute('max', '15');
    fireEvent.change(finalCost, { target: { value: '10' } });
    expect(within(dialog).getByRole('status')).toHaveTextContent('100 %');
    const start = within(dialog).getByRole('button', { name: 'Iniciar optimización' });
    expect(start).toBeEnabled();
    fireEvent.click(start);
    await waitFor(() => expect(ragApi.createCalibrationExperiment).toHaveBeenCalledWith('project-a', expect.objectContaining({
      optimization_mode: 'auto',
      calibration: expect.objectContaining({ sample_size: 5, weights: expect.objectContaining({ privacy: 0.15, cost: 0.1 }) }),
      use_case_context: expect.objectContaining({ accepted_suggestion_ids: ['suggestion_1'] }),
    })));
    await waitFor(() => expect(ragApi.approveCalibrationExperiment).toHaveBeenCalledWith('experiment_1', 'plan_hash_1'));
    const progressDialog = screen.getByRole('dialog', { name: 'RAG Optimizer' });
    expect(within(progressDialog).queryByLabelText('Contexto de uso opcional')).not.toBeInTheDocument();
    expect(within(progressDialog).getByTestId('calibration-loading-overlay')).toBeInTheDocument();
    expect(screen.queryByText('Contexto incorporado')).not.toBeInTheDocument();
  });

  it('places a clear fallback explanation below the prepared context', async () => {
    vi.mocked(ragApi.analyzeCalibrationExperimentContext).mockResolvedValue({
      context: {
        original_description: 'Soporte interno', normalized_summary: 'Soporte interno.', objectives: [], priority_question_types: [], origin: 'user', accepted_suggestion_ids: [], suggestions: [],
      },
      fallback: true,
    });
    render(<CalibrationWorkbench />, { wrapper });
    const strategy = await screen.findByRole('checkbox', { name: /BM25/i });
    await waitFor(() => expect(strategy).toBeChecked());
    fireEvent.click(screen.getByRole('button', { name: 'RUN' }));
    const dialog = await screen.findByRole('dialog', { name: 'RAG Optimizer' });
    fireEvent.change(within(dialog).getByLabelText('Contexto de uso opcional'), { target: { value: 'Soporte interno' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Aceptar' }));

    const contextBlock = await within(dialog).findByRole('region', { name: 'Contexto preparado' });
    const alert = within(dialog).getByRole('alert');
    expect(alert).toHaveTextContent('El asesor no pudo generar recomendaciones verificables para este contexto.');
    expect(alert).toHaveTextContent('no se cambiaron los pesos ni la latencia automáticamente');
    expect(contextBlock).not.toContainElement(alert);
    expect(contextBlock.nextElementSibling).toBe(alert);
  });

  it('locks the use-case field and shows a spinner while context analysis is pending', async () => {
    vi.mocked(ragApi.analyzeCalibrationExperimentContext).mockImplementation(() => new Promise(() => {}));
    render(<CalibrationWorkbench />, { wrapper });
    const strategy = await screen.findByRole('checkbox', { name: /BM25/i });
    await waitFor(() => expect(strategy).toBeChecked());
    fireEvent.click(screen.getByRole('button', { name: 'RUN' }));
    const dialog = await screen.findByRole('dialog', { name: 'RAG Optimizer' });
    const useCaseInput = within(dialog).getByLabelText('Contexto de uso opcional');
    fireEvent.change(useCaseInput, { target: { value: 'Soporte interno' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Aceptar' }));

    const loadingButton = await within(dialog).findByRole('button', { name: 'Analizando contexto' });
    expect(useCaseInput).toBeDisabled();
    expect(loadingButton).toBeDisabled();
    expect(loadingButton).toHaveAttribute('aria-busy', 'true');
    expect(loadingButton.querySelector('.animate-spin')).toBeInTheDocument();
  });

  it('does not enable RUN until the configured advisor is available', async () => {
    vi.mocked(ragApi.getProviderSettings).mockResolvedValue({ openai: { configured: false, masked_key: null }, cohere: { configured: false, masked_key: null }, calibration_advisor: { model: null, available_models: [], generation_model: 'generator-model', evaluation_model: 'judge-model' } });
    render(<CalibrationWorkbench />, { wrapper });
    await screen.findByRole('checkbox', { name: /BM25/i });
    expect(await screen.findByRole('button', { name: 'RUN' })).toBeDisabled();
    expect(screen.getByRole('alert')).toHaveTextContent(/Seleccione en Settings un modelo del asesor/i);
  });

  it('shows strategy parameters only when its selected card is expanded', async () => {
    render(<CalibrationWorkbench />, { wrapper });
    const strategy = await screen.findByRole('checkbox', { name: /BM25/i });
    await waitFor(() => expect(strategy).toBeChecked());

    const toggle = screen.getByRole('button', { name: 'Recuperación Léxica — BM25' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('spinbutton', { name: 'Top-k' })).not.toBeInTheDocument();

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByRole('region', { name: 'Parámetros de Recuperación Léxica — BM25' })).toBeInTheDocument();
    expect(screen.getByRole('spinbutton', { name: 'Top-k' })).toHaveValue(10);

    fireEvent.click(toggle);
    expect(screen.queryByRole('spinbutton', { name: 'Top-k' })).not.toBeInTheDocument();
  });

  it('hydrates applied strategy parameters without overwriting unrelated local edits', async () => {
    const view = render(<CalibrationWorkbench appliedCalibration={null} />, { wrapper });
    const strategy = await screen.findByRole('checkbox', { name: /BM25/i });
    await waitFor(() => expect(strategy).toBeChecked());
    const quality = screen.getByRole('spinbutton', { name: /Calidad/i });
    fireEvent.click(screen.getByRole('button', { name: 'Recuperación Léxica — BM25' }));
    const topK = screen.getByRole('spinbutton', { name: 'Top-k' });
    fireEvent.change(quality, { target: { value: '40' } });

    view.rerender(<CalibrationWorkbench appliedCalibration={{
      projectId: 'project-a', revision: 1,
      calibration: {
        evaluation_file: null, strategies: ['lexical_bm25'], sample_size: 5,
        weights: { quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 },
        max_p95_ms: null, allow_external_reranking: false, allow_agentic_processing: false,
        strategy_configs: { lexical_bm25: { top_k: 20, candidate_k: 20 } },
      },
    }} />);

    await waitFor(() => expect(topK).toHaveValue(20));
    expect(quality).toHaveValue(40);
  });

  it('keeps a valid 100 percent distribution while weights are redistributed', async () => {
    render(<CalibrationWorkbench />, { wrapper });
    const strategy = await screen.findByRole('checkbox', { name: /BM25/i });
    await waitFor(() => expect(strategy).toBeChecked());
    const quality = screen.getByRole('spinbutton', { name: 'Calidad: porcentaje de prioridad' });
    const latency = screen.getByRole('spinbutton', { name: 'Latencia: porcentaje de prioridad' });
    const run = screen.getByRole('button', { name: 'RUN' });

    expect(quality).toHaveAttribute('max', '50');
    expect(within(quality.parentElement!).getByText('%')).toBeInTheDocument();
    expect(run).toBeEnabled();

    fireEvent.change(quality, { target: { value: '52' } });
    expect(quality).toHaveValue(50);
    expect(screen.getByText(/Total asignado:/)).toHaveTextContent('100 %. Distribución válida.');

    fireEvent.change(quality, { target: { value: '49' } });
    expect(screen.getByText(/Total asignado:/)).toHaveTextContent('99 %');
    expect(latency).toHaveAttribute('max', '21');
    expect(run).toBeDisabled();

    fireEvent.change(latency, { target: { value: '21' } });
    expect(screen.getByText(/Total asignado:/)).toHaveTextContent('100 %');
    expect(run).toBeEnabled();
  });

  it('does not expose top-k for agentic strategies that ignore it', async () => {
    vi.mocked(ragApi.listStrategies).mockResolvedValue([{ id: 'agentic_dense', label: 'Agentic Dense', description: 'Iterativa', requires_dense: true, reranker: 'none', agentic: true, remote_context: true, available: true }]);
    vi.mocked(ragApi.getCalibrationConfig).mockResolvedValue({
      evaluation_file: null, strategies: ['agentic_dense'], sample_size: 5,
      weights: { quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 },
      max_p95_ms: null, allow_external_reranking: false, allow_agentic_processing: true,
      strategy_configs: { agentic_dense: { top_k: 10, candidate_k: 10, agentic_max_tool_calls: 20, agentic_timeout_seconds: 60, agentic_token_budget: 32000 } },
    });
    render(<CalibrationWorkbench />, { wrapper });
    const agentic = await screen.findByRole('checkbox', { name: /Documents \(Dense\)/i });
    await waitFor(() => expect(agentic).toBeChecked());
    fireEvent.click(screen.getByRole('button', { name: 'Recuperación Agéntica — Documents (Dense)' }));
    expect(screen.queryByRole('spinbutton', { name: 'Top-k' })).not.toBeInTheDocument();
    expect(screen.getByRole('spinbutton', { name: 'Llamadas' })).toBeInTheDocument();
  });

  it('coloca ayuda contextual junto a cada parámetro inicial', async () => {
    vi.mocked(ragApi.listStrategies).mockResolvedValue([
      { id: 'lexical_bm25', label: 'BM25', description: 'Exacta', requires_dense: false, reranker: 'none', agentic: false, remote_context: false, available: true, location: 'local' },
      { id: 'hybrid_rrf', label: 'RRF', description: 'Híbrida', requires_dense: false, reranker: 'none', agentic: false, remote_context: false, available: true, location: 'local' },
      { id: 'agentic_dense', label: 'Agéntica', description: 'Agéntica', requires_dense: true, reranker: 'none', agentic: true, remote_context: true, available: true, location: 'remote' },
    ]);
    render(<CalibrationWorkbench />, { wrapper });
    await screen.findAllByRole('checkbox');

    ['Calidad', 'Latencia', 'Coste', 'Privacidad', 'Estabilidad'].forEach((label) => expect(screen.getByRole('button', { name: `Ayuda sobre ${label}` })).toBeInTheDocument());
    expect(screen.getAllByText(/Asignado: .*máximo disponible:/)).toHaveLength(5);
    expect(screen.getByText('Asignado: 50 % · máximo disponible: 50 %')).toBeInTheDocument();
    const cost = screen.getByRole('spinbutton', { name: 'Coste: porcentaje de prioridad' });
    expect(cost).toHaveValue(15);
    expect(within(cost.parentElement!).getByText('%')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Ayuda sobre Corpus' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Ayuda sobre Preguntas del benchmark' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Ayuda sobre Latencia p95 máxima' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Ayuda sobre Muestra JSONL' })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Ayuda sobre Recuperación Léxica — BM25' })).toBeInTheDocument();

    const lexical = screen.getByRole('checkbox', { name: 'Seleccionar Recuperación Léxica — BM25' });
    await waitFor(() => expect(lexical).toBeChecked());
    fireEvent.click(screen.getByRole('button', { name: 'Recuperación Léxica — BM25' }));
    expect(screen.getAllByRole('button', { name: 'Ayuda sobre Top-k' }).length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole('checkbox', { name: 'Seleccionar Recuperación Híbrida por Fusión — RRF' }));
    fireEvent.click(screen.getByRole('button', { name: 'Recuperación Híbrida por Fusión — RRF' }));
    expect(screen.getAllByRole('button', { name: 'Ayuda sobre Candidatos' }).length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole('checkbox', { name: 'Seleccionar Recuperación Agéntica — Documents (Dense)' }));
    fireEvent.click(screen.getByRole('button', { name: 'Recuperación Agéntica — Documents (Dense)' }));
    expect(screen.getAllByRole('button', { name: 'Ayuda sobre Llamadas' }).length).toBeGreaterThan(0);
    expect(screen.getAllByRole('button', { name: 'Ayuda sobre Timeout (s)' }).length).toBeGreaterThan(0);
    expect(screen.getAllByRole('button', { name: 'Ayuda sobre Tokens' }).length).toBeGreaterThan(0);
  });
});
