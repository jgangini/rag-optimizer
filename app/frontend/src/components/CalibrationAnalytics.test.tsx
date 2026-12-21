import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { ReactNode } from 'react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { ragApi } from '../api';
import { CalibrationAnalyticsPanel } from './CalibrationAnalyticsPanel';

vi.mock('../api', () => ({
  ragApi: {
    listProjects: vi.fn(),
    listStrategies: vi.fn(),
    listCalibrations: vi.fn(),
    listCalibrationHistory: vi.fn(),
    deleteCalibration: vi.fn(),
    deleteCalibrationHistory: vi.fn(),
  },
}));

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } });
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

const project = {
  id: 'corpus-demo',
  name: 'Corpus demo',
  corpus_path: 'D:/fixture',
  created_at: '2026-07-07T00:00:00Z',
  index_revision: 'revision-a',
  corpus_revision: 'revision-a',
  lexical_ready: true,
  dense_ready: true,
};

function calibration(id: string, status: 'completed' | 'incomplete', revision = 'revision-a') {
  return {
    id,
    project_id: project.id,
    kind: 'calibration' as const,
    status,
    config: { sample_size: 5, weights: { quality: 50 } },
    error: null,
    progress: { completed_queries: 5, total_queries: 5 },
    pipeline_snapshot: null,
    created_at: '2026-07-07T00:00:00Z',
    updated_at: id === 'run-latest' ? '2026-07-07T01:00:00Z' : '2026-07-06T01:00:00Z',
    result: {
      project_id: project.id,
      sample_size: 5,
      incomplete: status === 'incomplete',
      metrics: [
        {
          strategy_id: 'lexical_bm25', correctness: 0.8, completeness: 0.75, recall_at_10: 0.7, ndcg_at_10: 0.65,
          latency_p50_ms: 15, latency_p95_ms: 25, average_tokens: 0, average_remote_calls: 0, external_context_chars: 0,
          failure_rate: 0, stability: 1, cost_proxy: 0,
        },
        {
          strategy_id: 'hybrid_rrf_bge', correctness: 0.75, completeness: 0.72, recall_at_10: 0.76, ndcg_at_10: 0.7,
          latency_p50_ms: 40, latency_p95_ms: 55, average_tokens: 0, average_remote_calls: 0, external_context_chars: 0,
          failure_rate: 0.02, stability: 0.9, cost_proxy: 0.1,
        },
      ],
      recommendation: { recommended_strategy: 'hybrid_rrf_bge', alternative_strategy: 'lexical_bm25', pareto_front: ['hybrid_rrf_bge'], scores: { lexical_bm25: 0.72, hybrid_rrf_bge: 0.79 }, excluded: {}, rationale: 'quality first' },
      benchmark: { corpus_revision: revision, query_ids_hash: 'queries-a', generation_model: 'generator-a', evaluation_model: 'judge-a', rubric_version: 'v1' },
    },
  };
}

describe('CalibrationAnalytics', () => {
  beforeEach(() => {
    vi.mocked(ragApi.listStrategies).mockResolvedValue([
      { id: 'lexical_bm25', label: 'Recuperacion Lexica - BM25' },
      { id: 'hybrid_rrf_bge', label: 'Recuperación Híbrida con Reranking — BGE' },
    ] as never);
    vi.mocked(ragApi.listCalibrationHistory).mockResolvedValue([
      calibration('run-latest', 'completed'),
      calibration('run-incomplete', 'incomplete', 'revision-b'),
    ] as never);
  });

  it('stays hidden when history has no terminal calibrations', async () => {
    vi.mocked(ragApi.listCalibrationHistory).mockResolvedValue([]);
    render(<CalibrationAnalyticsPanel />, { wrapper });

    await waitFor(() => expect(ragApi.listCalibrationHistory).toHaveBeenCalledTimes(1));
    expect(screen.queryByRole('heading', { name: 'Reportes para decidir la estrategia RAG' })).not.toBeInTheDocument();
  });

  it('preselects the most recent calibration and colors a single run by strategy', async () => {
    render(<CalibrationAnalyticsPanel />, { wrapper });

    expect(await screen.findByText('Resultados completos por estrategia')).toBeInTheDocument();
    expect(screen.getByTestId('analytics-reports')).toHaveAttribute('data-color-mode', 'strategy');
    expect(screen.getByText('NDCG@10')).toBeInTheDocument();
    expect(screen.getByText(/Cada punto representa una estrategia en una ejecución/i)).toBeInTheDocument();
    const legend = screen.getByRole('list', { name: 'Leyenda del gráfico' });
    const legendEntry = within(legend).getAllByRole('button')[0];
    fireEvent.pointerEnter(legendEntry);
    expect(legendEntry).toHaveClass('bg-amber-100');
    const chart = screen.getByRole('img', { name: 'Gráfico de calidad frente a latencia' });
    expect(within(chart).getByText('Calidad', { exact: true })).toBeInTheDocument();
    fireEvent.pointerEnter(within(chart).getAllByRole('button')[0]);
    expect(within(chart).getByText('Calidad', { exact: true })).toBeInTheDocument();
    expect(within(chart).getByText('Latencia', { exact: true })).toBeInTheDocument();
    expect(within(chart).getByText('Fallos', { exact: true })).toBeInTheDocument();
    expect(within(chart).getByText('Score', { exact: true })).toBeInTheDocument();
    expect(screen.queryByText('Contrato de cada ejecución')).not.toBeInTheDocument();
  });

  it('renders manual history as a subordinate section without duplicating the analytics heading', async () => {
    render(<CalibrationAnalyticsPanel subordinate />, { wrapper });

    expect(await screen.findByRole('heading', { name: 'Comparaciones guardadas de calibraciones anteriores', level: 3 })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Reportes para decidir la estrategia RAG' })).not.toBeInTheDocument();
  });

  it('shows incomplete detail and colors multiple runs by run', async () => {
    render(<CalibrationAnalyticsPanel />, { wrapper });
    await screen.findByText('Resultados completos por estrategia');

    fireEvent.click(screen.getByLabelText('Ejecuciones para comparar'));
    const choices = screen.getAllByRole('checkbox');
    fireEvent.click(choices[1]);

    expect(screen.getByTestId('analytics-reports')).toHaveAttribute('data-color-mode', 'run');
    expect(screen.getByText('Resultados incompletos')).toBeInTheDocument();
  });

  it('filters by execution code and sorts the evaluation table', async () => {
    render(<CalibrationAnalyticsPanel />, { wrapper });
    await screen.findByText('Resultados completos por estrategia');

    expect(screen.getByRole('heading', { name: 'Cómo leer las columnas', level: 4 })).toBeInTheDocument();
    expect(screen.getByText('Recall@10 y NDCG@10')).toBeInTheDocument();
    expect(screen.getByTestId('analytics-result-filters')).toHaveClass('mt-4', 'flex', 'flex-wrap', 'gap-3');
    expect(screen.getByRole('table').parentElement).toHaveClass('analytics-table-scroll', 'overflow-x-auto');
    expect(screen.getByLabelText('Filtrar por código de ejecución').closest('label')).toHaveClass('w-full', 'sm:w-72');
    expect(screen.getByRole('columnheader', { name: /Ejecución/i })).toHaveClass('w-20', 'max-w-20');
    expect(screen.getByRole('cell', { name: 'Recuperación Híbrida con Reranking — BGE' })).toHaveClass('min-w-[28rem]', 'whitespace-nowrap');

    fireEvent.change(screen.getByRole('textbox', { name: 'Buscar por código de ejecución o estrategia' }), { target: { value: 'latest' } });
    expect(screen.getAllByText(/latest/i)).not.toHaveLength(0);
    fireEvent.click(within(screen.getByRole('table')).getByRole('button', { name: /P95/i }));
    expect(screen.getByRole('columnheader', { name: /P95/i })).toHaveAttribute('aria-sort', 'descending');
  });

  it('filters the quality bars with the same controls as the evaluation matrix', async () => {
    render(<CalibrationAnalyticsPanel />, { wrapper });
    await screen.findByText('Calidad por estrategia y ejecución');

    expect(within(screen.getByRole('img', { name: 'Barras comparativas de calidad' })).getByText('Recuperación Híbrida con Reranking — BGE')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Buscar en barras de calidad'), { target: { value: 'sin coincidencias' } });
    expect(screen.getByRole('status')).toHaveTextContent('No hay barras que coincidan con el filtro.');
    expect(screen.getByLabelText('Filtrar barras por ejecución')).toBeInTheDocument();
  });

  it('exports the selected raw runs and normalized metrics as JSON', async () => {
    const createObjectURL = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:analytics');
    const revokeObjectURL = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => undefined);
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined);
    render(<CalibrationAnalyticsPanel />, { wrapper });
    const button = await screen.findByRole('button', { name: 'Descargar JSON de las ejecuciones seleccionadas' });

    fireEvent.click(button);

    await waitFor(() => expect(createObjectURL).toHaveBeenCalledTimes(1));
    expect(click).toHaveBeenCalledTimes(1);
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:analytics');
  });

  it('confirms before deleting selected terminal executions', async () => {
    vi.mocked(ragApi.deleteCalibrationHistory).mockResolvedValue({ status: 'deleted', run_id: 'run-latest' });
    render(<CalibrationAnalyticsPanel />, { wrapper });
    const button = await screen.findByRole('button', { name: 'Eliminar ejecuciones seleccionadas' });

    fireEvent.click(button);
    expect(screen.getByRole('dialog', { name: 'Eliminar ejecución' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Eliminar ejecución' }));

    await waitFor(() => expect(ragApi.deleteCalibrationHistory).toHaveBeenCalledWith('run-latest'));
    expect(await screen.findByTestId('toast')).toHaveTextContent('Ejecución eliminada correctamente.');
  });
});
