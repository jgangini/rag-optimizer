import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { ReactNode } from 'react';
import { Link, MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { ragApi } from '../api';
import { HomePage } from './HomePage';

vi.mock('../api', () => ({
  ragApi: {
    listProjects: vi.fn(),
    listStrategies: vi.fn(),
    deleteProject: vi.fn(),
  },
}));

vi.mock('../components/RagArchitectureFlow', () => ({
  RagArchitectureFlow: () => <div>Diagrama RAG</div>,
  ParquetLineageFlow: () => <div>Linaje Parquet</div>,
}));

vi.mock('./CalibrationPage', () => ({
  CalibrationWorkbench: ({ onExperimentCompleted }: { onExperimentCompleted?: (experimentId: string) => void }) => <div>Calibración<button type="button" onClick={() => onExperimentCompleted?.('experiment_new')}>Completar campaña</button></div>,
}));

vi.mock('../components/CalibrationAnalyticsPanel', () => ({
  CalibrationAnalyticsPanel: () => <div>Analytics</div>,
}));

vi.mock('../components/AgenticCalibrationAnalyticsPanel', () => ({
  AgenticCalibrationAnalyticsPanel: ({ preferredExperimentId }: { preferredExperimentId?: string | null }) => <div>Analytics agéntico{preferredExperimentId ? ` · ${preferredExperimentId}` : ''}</div>,
}));

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 }, mutations: { retry: false } } });
  return <QueryClientProvider client={client}><MemoryRouter>{children}</MemoryRouter></QueryClientProvider>;
}

const project = {
  id: 'bench-5x50',
  name: 'EnterpriseRAG Bench 5x50',
  corpus_path: 'D:/fixture',
  created_at: '2026-07-06T00:00:00Z',
  index_revision: 'revision',
  lexical_ready: true,
  dense_ready: true,
  source_kind: 'parquet' as const,
  benchmark_status: 'ready' as const,
  manifest_counts: { documents: 50, queries: 5, qrels: 7 },
  character_count: 12_500,
};
const secondProject = {
  ...project,
  id: 'bench-2',
  name: 'Segundo corpus',
  manifest_counts: { documents: 25, queries: 3, qrels: 4 },
  character_count: 2_500,
};
const lexicalStrategy = {
  id: 'lexical_bm25',
  label: 'Recuperación Léxica — BM25',
  description: 'Recuperación léxica local.',
  requires_dense: false,
  reranker: 'none' as const,
  agentic: false,
  remote_context: false,
};

describe('HomePage', () => {
  beforeEach(() => {
    vi.mocked(ragApi.listProjects).mockResolvedValue([project, secondProject]);
    vi.mocked(ragApi.listStrategies).mockResolvedValue([]);
    vi.mocked(ragApi.deleteProject).mockResolvedValue({ status: 'deleted' });
  });

  it('explains the Parquet contract and confirms deletion of the selected corpus', async () => {
    render(<HomePage />, { wrapper });

    const corpusExplanation = await screen.findByText((_text, element) => (
      element?.tagName === 'P' && element.textContent?.includes('queries.parquet identifica las preguntas')
    ));
    expect(corpusExplanation).toHaveClass('w-full');
    expect(corpusExplanation).not.toHaveClass('max-w-4xl');
    const summary = screen.getByRole('group', { name: 'Resumen de corpus' });
    expect(summary).toHaveClass('mb-4');
    expect(within(summary).getByText('2')).toBeInTheDocument();
    expect(summary).toHaveTextContent(/Documentos\s*50/);
    expect(summary).toHaveTextContent(/Preguntas\s*5/);
    expect(summary).toHaveTextContent(/Juicios\s*7/);
    expect(within(summary).getByText('75')).toBeInTheDocument();
    expect(within(summary).getByText('15.000')).toBeInTheDocument();
    expect(screen.getByRole('combobox', { name: 'Corpus' }).closest('div')).toHaveClass('w-full', 'md:w-1/2');
    fireEvent.click(screen.getByRole('button', { name: 'Eliminar EnterpriseRAG Bench 5x50' }));

    const dialog = await screen.findByRole('dialog', { name: 'Eliminar corpus' });
    expect(within(dialog).getByText(/índices, calibraciones e historial de chat/i)).toBeInTheDocument();
    expect(within(dialog).queryByText(/se solicitará su cancelación/i)).not.toBeInTheDocument();
    expect(ragApi.deleteProject).not.toHaveBeenCalled();
    fireEvent.click(within(dialog).getByRole('button', { name: 'Aceptar' }));

    await waitFor(() => expect(ragApi.deleteProject).toHaveBeenCalledWith('bench-5x50', true));
    expect(await screen.findByTestId('toast')).toHaveTextContent('Corpus eliminado correctamente.');
  });

  it('waits for an active run cancellation before completing deletion', async () => {
    vi.mocked(ragApi.deleteProject)
      .mockResolvedValueOnce({ status: 'cancellation_requested', run_ids: ['run_1'] })
      .mockResolvedValueOnce({ status: 'deleted' });
    render(<HomePage />, { wrapper });

    fireEvent.click(await screen.findByRole('button', { name: 'Eliminar EnterpriseRAG Bench 5x50' }));
    fireEvent.click(screen.getByRole('button', { name: 'Aceptar' }));

    expect(await screen.findByRole('status')).toHaveTextContent('Esperando la cancelación de la ejecución activa…');
    await waitFor(() => expect(ragApi.deleteProject).toHaveBeenCalledTimes(2));
  });

  it('does not render a redundant empty-corpus message or summary', async () => {
    vi.mocked(ragApi.listProjects).mockResolvedValue([]);
    vi.mocked(ragApi.listStrategies).mockResolvedValue([lexicalStrategy]);
    render(<HomePage />, { wrapper });

    await waitFor(() => expect(ragApi.listProjects).toHaveBeenCalled());
    expect(screen.queryByText('Importe el primer corpus para navegar sus artefactos.')).not.toBeInTheDocument();
    expect(screen.queryByRole('group', { name: 'Resumen de corpus' })).not.toBeInTheDocument();
    expect(screen.queryByText('Calibración')).not.toBeInTheDocument();
    expect(await screen.findByText('Diagrama RAG')).toBeInTheDocument();
  });

  it('shows the detailed explanation for the selected strategy', async () => {
    vi.mocked(ragApi.listStrategies).mockResolvedValue([{
      id: 'agentic_dense',
      label: 'Recuperación Agéntica — Documents (Dense)',
      description: 'Resumen del backend.',
      requires_dense: true,
      reranker: 'none',
      agentic: true,
      remote_context: true,
    }]);
    render(<HomePage />, { wrapper });

    expect(await screen.findByText(/dirige búsquedas iterativas sobre Documents Dense/i)).toBeInTheDocument();
  });

  it('follows a calibration link when its target mounts without scrolling on strategy changes', async () => {
    vi.mocked(ragApi.listStrategies).mockResolvedValue([lexicalStrategy, {
      ...lexicalStrategy,
      id: 'dense_openai',
      label: 'Dense OpenAI',
      remote_context: true,
    }]);
    const original = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'scrollIntoView');
    const scrollIntoView = vi.fn(function (this: HTMLElement) { return this.id; });
    Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { configurable: true, value: scrollIntoView });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });

    try {
      render(
        <QueryClientProvider client={client}>
          <MemoryRouter initialEntries={['/home#calibration']}>
            <Link to="/home#corpus-import">Ir al corpus</Link>
            <HomePage />
          </MemoryRouter>
        </QueryClientProvider>,
      );

      const bm25 = await screen.findByRole('tab', { name: /BM25/ });
      await waitFor(() => expect(bm25).toHaveAttribute('aria-selected', 'true'));
      await waitFor(() => expect(scrollIntoView).toHaveReturnedWith('calibration'));
      scrollIntoView.mockClear();

      const dense = screen.getByRole('tab', { name: /Dense.*API/ });
      fireEvent.click(dense);
      expect(dense).toHaveAttribute('aria-selected', 'true');
      expect(scrollIntoView).not.toHaveBeenCalled();

      fireEvent.click(screen.getByRole('link', { name: 'Ir al corpus' }));
      expect(scrollIntoView).toHaveReturnedWith('corpus-import');
    } finally {
      if (original) Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', original);
      else Reflect.deleteProperty(HTMLElement.prototype, 'scrollIntoView');
    }
  });

  it('forwards the newly completed experiment to Analytics', async () => {
    render(<HomePage />, { wrapper });

    fireEvent.click(await screen.findByRole('button', { name: 'Completar campaña' }));
    expect(await screen.findByText('Analytics agéntico · experiment_new')).toBeInTheDocument();
  });
});
