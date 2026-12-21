import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { ragApi } from '../api';
import { AgenticEvidenceHistoryPanel } from './AgenticEvidenceHistoryPanel';

vi.mock('../api', () => ({
  ragApi: {
    listCalibrationHistory: vi.fn(),
    listStrategies: vi.fn(),
  },
}));

function wrapper({ children }: { children: ReactNode }) {
  return <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>{children}</QueryClientProvider>;
}

const run = {
  id: 'run-0000evidence',
  project_id: 'project-1',
  corpus_name: 'Corpus archivado',
  kind: 'calibration',
  status: 'completed',
  config: {},
  result: {
    agentic_evidence: [{
      strategy_id: 'agentic_search',
      query_id: 'q-001',
      answer: 'The new cross-language streaming startup handshake sequence is CLIENT_HELLO, followed by a confirmed server acknowledgement.',
      evidence_doc_ids: ['doc-1'],
      citations: [{ doc_id: 'doc-1', title: 'Documento 1', quote: 'Cita' }],
      trace: [{ tool: 'search_documents' }, { tool: 'read_document' }, { tool: 'list_documents' }],
      latency_ms: 120,
      input_tokens: 100,
      output_tokens: 20,
      remote_calls: 1,
      external_context_chars: 200,
      cost_proxy: 0.1,
    }],
  },
  error: null,
  created_at: '2026-07-08T12:00:00Z',
  updated_at: '2026-07-08T12:00:00Z',
};

const secondRun = {
  ...run,
  id: 'run-0000second',
  result: {
    agentic_evidence: [{
      ...run.result.agentic_evidence[0],
      query_id: 'q-002',
      answer: 'La segunda consulta conserva su evidencia y permite comprobar los filtros acumulados.',
      trace: [],
    }],
  },
};

describe('AgenticEvidenceHistoryPanel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(ragApi.listCalibrationHistory).mockResolvedValue([run, secondRun] as never);
    vi.mocked(ragApi.listStrategies).mockResolvedValue([{ id: 'agentic_search', label: 'Agente SQLite' }] as never);
  });

  it('presents historical agentic evidence in a filterable table', async () => {
    render(<AgenticEvidenceHistoryPanel />, { wrapper });

    await waitFor(() => expect(screen.getByRole('heading', { name: 'Evidencia por pregunta' })).toBeInTheDocument());
    expect(screen.getByRole('heading', { name: 'Cómo leer las columnas', level: 4 })).toBeInTheDocument();
    expect(screen.getByText('Texto externo y citas')).toBeInTheDocument();
    expect(screen.getByTestId('agentic-evidence-filters')).toHaveClass('mt-4', 'flex', 'flex-wrap', 'gap-3');
    expect(screen.getByRole('table').parentElement).toHaveClass('analytics-table-scroll', 'overflow-x-auto');
    expect(screen.getByLabelText('Filtrar evidencia por ejecución').closest('label')).toHaveClass('w-full', 'sm:w-72');
    expect(screen.getByLabelText('Filtrar evidencia por ejecución')).toHaveValue('');
    expect(screen.getByRole('option', { name: 'Todas las ejecuciones' })).toBeInTheDocument();
    expect(screen.getByLabelText('Filtrar evidencia por consulta').closest('label')).toHaveClass('w-full', 'sm:w-56');
    expect(screen.getByLabelText('Filtrar evidencia por consulta')).toHaveValue('');
    expect(screen.getByRole('option', { name: 'Todas las consultas' })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Ejecución/i })).toHaveClass('w-20', 'max-w-20');
    expect(screen.getByRole('cell', { name: /evidence.*Completada/i })).toHaveClass('w-20', 'max-w-20');
    expect(screen.getByRole('columnheader', { name: 'Latencia' })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: /Estrategia/i })).toBeInTheDocument();
    expect(screen.getByRole('cell', { name: 'q-001' })).toBeInTheDocument();
    expect(screen.getByRole('cell', { name: 'q-002' })).toBeInTheDocument();
    expect(screen.getAllByRole('cell', { name: 'Recuperación Agéntica — Documents (SQLite)' })[0]).toHaveClass('min-w-[30rem]', 'whitespace-nowrap');
    expect(screen.getByRole('cell', { name: 'search_documents, read_document, list_documents' })).toHaveClass('min-w-[20rem]');
    const searchTag = screen.getByText('search_documents').closest('span');
    const readTag = screen.getByText('read_document').closest('span');
    const listTag = screen.getByText('list_documents').closest('span');
    const emptyTag = screen.getByText('Sin herramientas').closest('span');
    expect(searchTag).toHaveClass('rounded-md', 'bg-blue-50');
    expect(readTag).toHaveClass('rounded-md', 'bg-emerald-50');
    expect(listTag).toHaveClass('rounded-md', 'bg-amber-50');
    expect(emptyTag).toHaveClass('rounded-md', 'bg-slate-100');
    [searchTag, readTag, listTag, emptyTag].forEach((tag) => {
      expect(tag?.querySelector('svg')).toHaveClass('h-3', 'w-3');
      expect(tag?.querySelector('svg')).toHaveAttribute('aria-hidden', 'true');
      expect(tag?.querySelector('svg')).toHaveAttribute('focusable', 'false');
    });
    expect(screen.getByRole('cell', { name: /The new cross-language streaming startup handshake sequence/i })).toHaveClass('min-w-[40rem]');

    fireEvent.change(screen.getByLabelText('Filtrar evidencia por ejecución'), { target: { value: run.id } });
    expect(screen.getByRole('cell', { name: 'q-001' })).toBeInTheDocument();
    expect(screen.queryByRole('cell', { name: 'q-002' })).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Filtrar evidencia por ejecución'), { target: { value: '' } });
    fireEvent.change(screen.getByLabelText('Filtrar evidencia por consulta'), { target: { value: 'q-002' } });
    expect(screen.queryByRole('cell', { name: 'q-001' })).not.toBeInTheDocument();
    expect(screen.getByRole('cell', { name: 'q-002' })).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Buscar en evidencia'), { target: { value: 'sin coincidencias' } });
    expect(screen.getByRole('status')).toHaveTextContent('No hay evidencia que coincida con el filtro.');
  });
});
