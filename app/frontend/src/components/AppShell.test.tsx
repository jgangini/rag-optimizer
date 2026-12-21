import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { ragApi } from '../api';
import { AppShell } from './AppShell';

vi.mock('../api', () => ({
  ragApi: {
    listStrategies: vi.fn(),
    listConversations: vi.fn(),
    deleteConversation: vi.fn(),
  },
}));

describe('AppShell', () => {
  beforeEach(() => {
    vi.mocked(ragApi.listStrategies).mockResolvedValue([
      { id: 'agentic_search', label: 'RAG agéntico', description: 'Agente', requires_dense: true, reranker: 'none', agentic: true, remote_context: true, available: true, location: 'external', provider: 'OpenAI' },
      { id: 'hybrid_rrf_cohere', label: 'Híbrida + Cohere', description: 'Reranking', requires_dense: true, reranker: 'cohere', agentic: false, remote_context: true, available: true, location: 'mixed', provider: 'Cohere' },
    ]);
    vi.mocked(ragApi.listConversations).mockResolvedValue([
      { id: 'conv-1', project_id: 'demo', title: 'Consulta de contratos', turns: 1, last_message_preview: 'Evidencia', created_at: '2026-07-04T10:00:00Z', updated_at: '2026-07-04T10:00:00Z' },
    ]);
    vi.mocked(ragApi.deleteConversation).mockResolvedValue({ status: 'deleted' });
  });

  it('shows navigation, recent chats, settings access and the global search modal', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/home']}>
          <Routes>
            <Route element={<AppShell />}>
              <Route path="/home" element={<p>Contenido</p>} />
            </Route>
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    expect(await screen.findByText('Consulta de contratos')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Settings' })).toHaveAttribute('href', '/settings');
    expect(screen.getByRole('link', { name: 'Settings' }).querySelector('path')).toHaveAttribute(
      'd',
      expect.stringContaining('M30.015 12.97l-2.567-0.569'),
    );
    expect(screen.getAllByText('Home').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Nuevo chat').length).toBeGreaterThan(0);
    const navigation = document.querySelector<HTMLElement>('nav[aria-label="Navegación principal"]');
    expect(navigation).not.toBeNull();
    expect(Array.from(navigation!.querySelectorAll('button')).map((button) => button.textContent?.trim())).toEqual([
      'Buscar chats',
      'Nuevo chat',
    ]);
    expect(within(navigation!).getByRole('button', { name: 'Nuevo chat' }).querySelector('path')).toHaveAttribute(
      'd',
      expect.stringContaining('M19.186 2.09'),
    );
    expect(screen.queryByRole('link', { name: 'Corpus' })).not.toBeInTheDocument();
    expect(screen.getByText(/Made with/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Joel Gangini' })).toHaveAttribute('href', 'https://www.linkedin.com/in/joelgangini');
    expect(document.querySelector('aside')).toHaveClass('w-[228px]');
    expect(document.querySelector('.app-shell')).toHaveClass('w-full', 'min-w-0', 'overflow-x-hidden');
    expect(document.getElementById('main-content')).toHaveClass('min-w-0');

    fireEvent.click(screen.getAllByRole('button', { name: /Buscar chats/i })[0]);
    expect(await screen.findByRole('dialog', { name: 'Buscar chats' })).toBeInTheDocument();
    await waitFor(() => expect(ragApi.listConversations).toHaveBeenCalledWith(undefined, '', 50));

    fireEvent.click(screen.getByRole('button', { name: 'Plegar barra lateral' }));
    expect(screen.getByRole('button', { name: 'Expandir barra lateral' })).toBeInTheDocument();
    expect(screen.queryByText('RAG Optimizer')).not.toBeInTheDocument();
  });

  it('preserves the search on cancel and requests deletion only after confirmation', async () => {
    vi.mocked(ragApi.deleteConversation).mockClear();
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/home']}>
          <Routes>
            <Route element={<AppShell />}>
              <Route path="/home" element={<p>Contenido</p>} />
            </Route>
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Buscar chats' }));
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'contratos' } });
    const remove = () => screen.findByRole('button', { name: 'Eliminar Consulta de contratos' });
    fireEvent.click(await remove());
    const confirmation = screen.getByRole('dialog', { name: '¿Eliminar chat?' });
    expect(screen.getAllByRole('dialog')).toHaveLength(1);
    expect(within(confirmation).getByRole('button', { name: 'Cancelar' })).toHaveFocus();
    expect(ragApi.deleteConversation).not.toHaveBeenCalled();

    fireEvent.keyDown(confirmation, { key: 'Escape' });
    expect(screen.getByRole('searchbox')).toHaveValue('contratos');
    expect(screen.getByRole('searchbox')).toHaveFocus();
    expect(ragApi.deleteConversation).not.toHaveBeenCalled();

    fireEvent.click(await remove());
    vi.mocked(ragApi.listConversations).mockResolvedValue([]);
    fireEvent.click(screen.getByRole('button', { name: 'Eliminar chat' }));
    await waitFor(() => expect(screen.getByRole('dialog', { name: 'Buscar chats' })).toBeInTheDocument());
    expect(ragApi.deleteConversation).toHaveBeenCalledExactlyOnceWith('conv-1');
    expect(screen.queryByRole('button', { name: 'Eliminar Consulta de contratos' })).not.toBeInTheDocument();
  });
});
