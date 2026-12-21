import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { ragApi } from '../api';
import { CorpusImportForm } from './CorpusImportForm';

vi.mock('../api', () => ({
  ragApi: {
    importProject: vi.fn(),
    importNotes: vi.fn(),
    getJob: vi.fn(),
  },
}));

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient({ defaultOptions: { mutations: { retry: false } } });
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

const project = {
  id: 'new-corpus',
  name: 'Corpus nuevo',
  corpus_path: 'D:/corpus',
  created_at: '2026-07-07T00:00:00Z',
  index_revision: null,
  lexical_ready: false,
  dense_ready: false,
};

describe('CorpusImportForm', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(ragApi.importProject).mockResolvedValue({ project, job_id: 'import-parquet' });
    vi.mocked(ragApi.importNotes).mockResolvedValue({ project: { ...project, source_kind: 'markdown', benchmark_status: 'exploratory' }, job_id: 'import-markdown' });
    vi.mocked(ragApi.getJob).mockResolvedValue({
      id: 'import-parquet',
      project_id: project.id,
      kind: 'index',
      status: 'completed',
      config: {},
      result: {},
      error: null,
      created_at: '2026-07-07T00:00:00Z',
      updated_at: '2026-07-07T00:00:00Z',
    });
  });

  it('keeps the Parquet contract inside the ZIP selector and imports it', async () => {
    const onNotice = vi.fn();
    render(<><div id="corpus-browser" /><CorpusImportForm onNotice={onNotice} /></>, { wrapper });
    const scrollIntoView = vi.fn();
    Object.defineProperty(document.getElementById('corpus-browser'), 'scrollIntoView', {
      configurable: true,
      value: scrollIntoView,
    });

    const helper = screen.getByText(/Debe incluir manifest\.json, corpus\.parquet/i);
    expect(screen.getByText('ZIP del benchmark').closest('section')).toContainElement(helper);
    expect(screen.getByLabelText('Nombre del corpus').closest('div')).toHaveClass('md:grid-cols-2');
    const input = screen.getByLabelText('Archivo ZIP');
    expect(input).toHaveAttribute('aria-describedby', 'corpus-archive-help');

    fireEvent.change(screen.getByLabelText('Nombre del corpus'), { target: { value: 'Corpus nuevo' } });
    const file = new File(['zip'], 'corpus.zip', { type: 'application/zip' });
    fireEvent.change(input, { target: { files: [file] } });
    fireEvent.click(screen.getByRole('button', { name: 'Run' }));

    await waitFor(() => expect(ragApi.importProject).toHaveBeenCalledWith('Corpus nuevo', file));
    await waitFor(() => expect(ragApi.getJob).toHaveBeenCalledWith('import-parquet'));
    await waitFor(() => expect(scrollIntoView).toHaveBeenCalledWith({ behavior: 'smooth', block: 'start' }));
    expect(onNotice).toHaveBeenCalledWith({ tone: 'success', message: 'Importación completada: corpus e índices listos.' });
  });

  it('keeps the Markdown help inside its ZIP selector and imports it', async () => {
    render(<CorpusImportForm />, { wrapper });

    fireEvent.change(screen.getByLabelText('Tipo de Fuente'), { target: { value: 'markdown' } });
    const helper = screen.getByText(/Debe contener archivos/i);
    expect(screen.getByText('ZIP de notas').closest('section')).toContainElement(helper);

    fireEvent.change(screen.getByLabelText('Nombre del corpus'), { target: { value: 'Notas demo' } });
    const file = new File(['notes'], 'notes.zip', { type: 'application/zip' });
    fireEvent.change(screen.getByLabelText('Archivo ZIP'), { target: { files: [file] } });
    fireEvent.click(screen.getByRole('button', { name: 'Run' }));

    await waitFor(() => expect(ragApi.importNotes).toHaveBeenCalledWith('Notas demo', file));
  });

  it('blocks the complete import form and announces progress while the upload is running', async () => {
    vi.mocked(ragApi.importProject).mockImplementationOnce(() => new Promise(() => {}));
    render(<CorpusImportForm />, { wrapper });

    fireEvent.change(screen.getByLabelText('Nombre del corpus'), { target: { value: 'Corpus nuevo' } });
    fireEvent.change(screen.getByLabelText('Archivo ZIP'), { target: { files: [new File(['zip'], 'corpus.zip', { type: 'application/zip' })] } });
    fireEvent.click(screen.getByRole('button', { name: 'Run' }));

    const overlay = screen.getByTestId('corpus-import-loading-overlay');
    expect(overlay).toHaveClass('fixed', 'inset-0', 'z-[100]', 'bg-slate-950/40');
    expect(overlay).not.toHaveClass('absolute', 'z-10');
    expect(overlay.firstElementChild).toHaveClass('max-w-xl', 'rounded-2xl', 'bg-white', 'shadow-2xl');
    expect(overlay).toHaveTextContent(/Cargando el archivo/);
    expect(screen.getByLabelText('Nombre del corpus')).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Cambiar ZIP' })).toBeDisabled();
    expect(screen.getByRole('button', { name: /Importando/ })).toBeDisabled();
  });

  it('keeps the import form blocked while the background index is running', async () => {
    vi.mocked(ragApi.getJob).mockResolvedValueOnce({
      id: 'import-parquet',
      project_id: project.id,
      kind: 'index',
      status: 'running',
      config: {},
      result: null,
      error: null,
      progress: { stage_id: 'dense', completed_steps: 1, total_steps: 2 },
      created_at: '2026-07-07T00:00:00Z',
      updated_at: '2026-07-07T00:00:00Z',
    });
    render(<CorpusImportForm />, { wrapper });

    fireEvent.change(screen.getByLabelText('Nombre del corpus'), { target: { value: 'Corpus nuevo' } });
    fireEvent.change(screen.getByLabelText('Archivo ZIP'), { target: { files: [new File(['zip'], 'corpus.zip', { type: 'application/zip' })] } });
    fireEvent.click(screen.getByRole('button', { name: 'Run' }));

    await waitFor(() => expect(ragApi.getJob).toHaveBeenCalledWith('import-parquet'));
    expect(screen.getByRole('status')).toHaveTextContent('Loading...');
    expect(screen.getByRole('progressbar', { name: 'Progreso de indexación' })).toHaveAttribute('aria-valuenow', '50');
    expect(screen.getByRole('status')).toHaveTextContent(/paso 1 de 2/);
    expect(screen.getByLabelText('Nombre del corpus')).toBeDisabled();
  });

  it('notifies a failed index result once and keeps its detail visible', async () => {
    vi.mocked(ragApi.getJob).mockResolvedValueOnce({
      id: 'import-parquet',
      project_id: project.id,
      kind: 'index',
      status: 'failed',
      config: {},
      result: null,
      error: 'Falló el índice denso.',
      created_at: '2026-07-07T00:00:00Z',
      updated_at: '2026-07-07T00:00:00Z',
    });
    const onNotice = vi.fn();
    render(<CorpusImportForm onNotice={onNotice} />, { wrapper });

    fireEvent.change(screen.getByLabelText('Nombre del corpus'), { target: { value: 'Corpus nuevo' } });
    fireEvent.change(screen.getByLabelText('Archivo ZIP'), { target: { files: [new File(['zip'], 'corpus.zip', { type: 'application/zip' })] } });
    fireEvent.click(screen.getByRole('button', { name: 'Run' }));

    await waitFor(() => expect(onNotice).toHaveBeenCalledWith({
      tone: 'error',
      message: 'Importación fallida: revise el detalle mostrado en el formulario.',
    }));
    expect(onNotice).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('alert')).toHaveTextContent('Falló el índice denso.');
  });
});
