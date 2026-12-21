import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { ragApi } from '../api';
import type { ChatResponse, ConversationDetail } from '../types';
import { ChatPage } from './ChatPage';

vi.mock('../api', () => ({
  ragApi: {
    listProjects: vi.fn(),
    listStrategies: vi.fn(),
    listConversations: vi.fn(),
    getConversation: vi.fn(),
    listBenchmarkQuestions: vi.fn(),
    chat: vi.fn(),
    compareChat: vi.fn(),
    compareChatStream: vi.fn(),
  },
}));

const response = (overrides: Partial<ChatResponse> = {}): ChatResponse => ({
  answer: 'Respuesta de la API.',
  strategy_id: 'hybrid_rrf_cohere',
  conversation_id: 'conv_1',
  run_id: 'run_1',
  citations: [],
  metrics: {
    retrieval_ms: 12,
    rerank_ms: 8,
    generation_ms: 30,
    total_ms: 50,
    input_tokens: 10,
    output_tokens: 6,
    external_context_chars: 120,
  },
  trace: [],
  ...overrides,
});

function conversation(messages: ConversationDetail['messages']): ConversationDetail {
  return {
    id: 'conv_1',
    project_id: 'demo',
    title: 'Evidencia del corpus',
    created_at: '2026-07-03T00:00:00Z',
    updated_at: '2026-07-03T00:00:01Z',
    messages,
  };
}

function renderPage(initialEntry = '/chat?new=1') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  const invalidateQueries = vi.spyOn(client, 'invalidateQueries');
  const view = render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[initialEntry]}>
        <ChatPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return { ...view, client, invalidateQueries };
}

describe('ChatPage', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(ragApi.listProjects).mockResolvedValue([
      { id: 'demo', name: 'Proyecto demo', corpus_path: 'D:/corpus', created_at: '2026-07-03T00:00:00Z', index_revision: 'rev-1', lexical_ready: true, dense_ready: true },
    ]);
    vi.mocked(ragApi.listStrategies).mockResolvedValue([
      { id: 'lexical_bm25', label: 'Lexical BM25', description: 'Local', requires_dense: false, reranker: 'none', agentic: false, remote_context: false, available: true, location: 'local', provider: 'SQLite FTS5' },
      { id: 'hybrid_rrf_cohere', label: 'Hybrid + Cohere', description: 'Rerank', requires_dense: true, reranker: 'cohere', agentic: false, remote_context: true, available: true, location: 'mixed', provider: 'Cohere' },
    ]);
    vi.mocked(ragApi.listConversations).mockResolvedValue([]);
    vi.mocked(ragApi.getConversation).mockResolvedValue(conversation([]));
    vi.mocked(ragApi.listBenchmarkQuestions).mockResolvedValue([
      { query_id: 'query_1', text: 'Pregunta de prueba uno' },
      { query_id: 'query_2', text: 'Pregunta de prueba dos' },
      { query_id: 'query_3', text: 'Pregunta de prueba tres' },
    ]);
    vi.mocked(ragApi.compareChat).mockResolvedValue({ conversation_id: 'conv_1', responses: [] });
    vi.mocked(ragApi.compareChatStream).mockResolvedValue({ conversation_id: 'conv_1', responses: [] });
  });

  it('loads the active conversation from the server and renders persisted assistant evidence', async () => {
    const persistedResponse = response({
      answer: 'Respuesta persistida.',
      citations: [{ doc_id: 'doc-1', title: 'Contrato', path: '/corpus/contrato.parquet', source_type: 'parquet', quote: 'Evidencia verificable.' }],
    });
    vi.mocked(ragApi.getConversation).mockResolvedValue(conversation([
      { id: 1, role: 'user', content: '¿Qué evidencia existe?', strategy_id: 'hybrid_rrf_cohere', run_id: null, created_at: '2026-07-03T00:00:00Z', response: null },
      { id: 2, role: 'assistant', content: 'Respuesta persistida.', strategy_id: 'hybrid_rrf_cohere', run_id: 'run_1', created_at: '2026-07-03T00:00:01Z', response: persistedResponse },
    ]));

    renderPage('/chat?conversation_id=conv_1');

    expect(await screen.findByText('Respuesta persistida.')).toBeInTheDocument();
    expect(ragApi.getConversation).toHaveBeenCalledWith('conv_1');
    expect(screen.getByText('Evidencia verificable.')).toBeInTheDocument();
    expect(screen.getByText('run run_1')).toBeInTheDocument();
    await waitFor(() => expect(screen.getByLabelText('Proyecto del chat')).toHaveValue('demo'));
  });

  it('renders persisted assistant answers as Markdown', async () => {
    vi.mocked(ragApi.getConversation).mockResolvedValue(conversation([
      { id: 1, role: 'assistant', content: '## Resumen\n\n1. **Criterio principal** con [referencia](https://example.com).\n\n<span data-testid="unsafe-markdown">No renderizar</span>', strategy_id: 'hybrid_rrf_cohere', run_id: 'run_1', created_at: '2026-07-03T00:00:01Z', response: response() },
    ]));

    renderPage('/chat?conversation_id=conv_1');

    expect(await screen.findByRole('heading', { name: 'Resumen', level: 2 })).toBeInTheDocument();
    expect(screen.getByText('Criterio principal').tagName).toBe('STRONG');
    expect(screen.getByRole('list')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'referencia' })).toHaveAttribute('href', 'https://example.com');
    expect(screen.queryByTestId('unsafe-markdown')).not.toBeInTheDocument();
  });

  it('uses the compact composer, grows it, and sends Enter except for Shift or IME composition', async () => {
    const persistedResponse = response({ answer: 'Respuesta persistida por el servidor.' });
    vi.mocked(ragApi.chat).mockResolvedValue(response({ answer: 'No se renderiza directamente.' }));
    vi.mocked(ragApi.getConversation).mockResolvedValue(conversation([
      { id: 1, role: 'user', content: '¿Qué evidencia existe?', strategy_id: 'hybrid_rrf_cohere', run_id: null, created_at: '2026-07-03T00:00:00Z', response: null },
      { id: 2, role: 'assistant', content: 'Respuesta persistida por el servidor.', strategy_id: 'hybrid_rrf_cohere', run_id: 'run_1', created_at: '2026-07-03T00:00:01Z', response: persistedResponse },
    ]));
    const { invalidateQueries } = renderPage('/chat?new=171');

    await waitFor(() => expect(screen.getByLabelText('Proyecto del chat')).toHaveValue('demo'));
    const composer = screen.getByLabelText('Pregunta');
    Object.defineProperty(composer, 'scrollHeight', { configurable: true, value: 80 });
    fireEvent.change(composer, { target: { value: '¿Qué evidencia existe?' } });

    await waitFor(() => expect(composer).toHaveStyle({ height: '80px' }));
    expect(screen.queryByText('Chat comparativo')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Autorizar procesamiento externo para el chat')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Enviar pregunta' })).toHaveClass('rounded-full');

    fireEvent.keyDown(composer, { key: 'Enter', shiftKey: true });
    fireEvent.keyDown(composer, { key: 'Enter', isComposing: true });
    expect(ragApi.chat).not.toHaveBeenCalled();

    fireEvent.keyDown(composer, { key: 'Enter' });

    await waitFor(() => expect(ragApi.chat).toHaveBeenCalledWith('demo', expect.objectContaining({
      question: '¿Qué evidencia existe?',
      strategy_id: 'lexical_bm25',
      allow_external_processing: true,
      conversation_id: undefined,
    })));
    expect(await screen.findByText('Respuesta persistida por el servidor.')).toBeInTheDocument();
    expect(screen.queryByText('No se renderiza directamente.')).not.toBeInTheDocument();
    expect(invalidateQueries).toHaveBeenCalledWith({ queryKey: ['conversations'] });
    expect(invalidateQueries).toHaveBeenCalledWith({ queryKey: ['conversation', 'conv_1'] });
  });

  it('sends one question to each checked strategy for comparison', async () => {
    let continueStream = () => {};
    const streamPaused = new Promise<void>((resolve) => { continueStream = resolve; });
    const lexicalResponse = response({ strategy_id: 'lexical_bm25', run_id: 'run_lexical', answer: 'Respuesta léxica.' });
    const cohereResponse = response({ run_id: 'run_cohere', answer: 'Respuesta Cohere.' });
    vi.mocked(ragApi.compareChatStream).mockImplementation(async (_projectId, _payload, onEvent) => {
      onEvent({ type: 'started', conversation_id: 'conv_1', strategy_ids: ['lexical_bm25', 'hybrid_rrf_cohere'], total_strategies: 2 });
      onEvent({ type: 'strategy_started', conversation_id: 'conv_1', strategy_id: 'lexical_bm25', strategy_index: 1, total_strategies: 2 });
      await streamPaused;
      vi.mocked(ragApi.getConversation).mockResolvedValue(conversation([
        { id: 1, role: 'user', content: 'Compare esta evidencia', strategy_id: null, run_id: null, created_at: '2026-07-03T00:00:00Z', response: null },
        { id: 2, role: 'assistant', content: lexicalResponse.answer, strategy_id: 'lexical_bm25', run_id: lexicalResponse.run_id, created_at: '2026-07-03T00:00:01Z', response: lexicalResponse },
      ]));
      onEvent({ type: 'strategy_completed', conversation_id: 'conv_1', strategy_id: 'lexical_bm25', strategy_index: 1, total_strategies: 2, response: lexicalResponse });
      onEvent({ type: 'strategy_started', conversation_id: 'conv_1', strategy_id: 'hybrid_rrf_cohere', strategy_index: 2, total_strategies: 2 });
      vi.mocked(ragApi.getConversation).mockResolvedValue(conversation([
        { id: 1, role: 'user', content: 'Compare esta evidencia', strategy_id: null, run_id: null, created_at: '2026-07-03T00:00:00Z', response: null },
        { id: 2, role: 'assistant', content: lexicalResponse.answer, strategy_id: 'lexical_bm25', run_id: lexicalResponse.run_id, created_at: '2026-07-03T00:00:01Z', response: lexicalResponse },
        { id: 3, role: 'assistant', content: cohereResponse.answer, strategy_id: 'hybrid_rrf_cohere', run_id: cohereResponse.run_id, created_at: '2026-07-03T00:00:02Z', response: cohereResponse },
      ]));
      onEvent({ type: 'strategy_completed', conversation_id: 'conv_1', strategy_id: 'hybrid_rrf_cohere', strategy_index: 2, total_strategies: 2, response: cohereResponse });
      onEvent({ type: 'completed', conversation_id: 'conv_1', total_strategies: 2, success: true });
      return { conversation_id: 'conv_1', responses: [lexicalResponse, cohereResponse] };
    });
    renderPage();

    fireEvent.click(await screen.findByLabelText('Selector de estrategias'));
    const lexical = await screen.findByRole('checkbox', { name: 'Recuperación Léxica — BM25' });
    const cohere = screen.getByRole('checkbox', { name: 'Recuperación Híbrida con Reranking — Cohere' });
    expect(lexical).toBeChecked();
    fireEvent.click(cohere);
    expect(cohere).toBeChecked();

    fireEvent.change(screen.getByLabelText('Pregunta'), { target: { value: 'Compare esta evidencia' } });
    fireEvent.click(screen.getByRole('button', { name: 'Enviar pregunta' }));

    await waitFor(() => expect(ragApi.compareChatStream).toHaveBeenCalledWith('demo', {
      question: 'Compare esta evidencia',
      strategy_ids: ['lexical_bm25', 'hybrid_rrf_cohere'],
      allow_external_processing: true,
      conversation_id: undefined,
      top_k: 10,
    }, expect.any(Function)));
    expect(screen.queryByRole('heading', { name: 'RAG Optimizer' })).not.toBeInTheDocument();
    expect(screen.getByText('Compare esta evidencia')).toBeInTheDocument();
    expect(await screen.findByText(/Procesando Recuperación Léxica/)).toBeInTheDocument();
    expect(screen.getByText('Pendiente')).toBeInTheDocument();

    continueStream();

    expect(await screen.findByText('Respuesta léxica.')).toBeInTheDocument();
    expect(await screen.findByText('Respuesta Cohere.')).toBeInTheDocument();
  });

  it('keeps failed and skipped strategy states visible in the chat', async () => {
    vi.mocked(ragApi.compareChatStream).mockImplementation(async (_projectId, _payload, onEvent) => {
      onEvent({ type: 'started', conversation_id: 'conv_1', strategy_ids: ['lexical_bm25', 'hybrid_rrf_cohere'], total_strategies: 2 });
      onEvent({ type: 'strategy_started', conversation_id: 'conv_1', strategy_id: 'lexical_bm25', strategy_index: 1, total_strategies: 2 });
      onEvent({ type: 'strategy_failed', conversation_id: 'conv_1', strategy_id: 'lexical_bm25', strategy_index: 1, total_strategies: 2, error: 'Proveedor no disponible' });
      onEvent({ type: 'completed', conversation_id: 'conv_1', total_strategies: 2, success: false });
      throw new Error('Proveedor no disponible');
    });
    renderPage();

    fireEvent.click(await screen.findByLabelText('Selector de estrategias'));
    fireEvent.click(screen.getByRole('checkbox', { name: /Cohere/ }));
    fireEvent.change(screen.getByLabelText('Pregunta'), { target: { value: 'Compare esta evidencia' } });
    fireEvent.click(screen.getByRole('button', { name: 'Enviar pregunta' }));

    expect(await screen.findByText('Con error')).toBeInTheDocument();
    expect(screen.getByText('No ejecutada')).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent('Proveedor no disponible');
  });

  it('uses corpus test questions on the new-chat surface and leaves strategy metadata with the answer only', async () => {
    const initial = renderPage();

    expect(screen.queryByText('¿Qué quieres consultar?')).not.toBeInTheDocument();
    expect(await screen.findByText('Pregunta de prueba uno')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Pregunta de prueba uno' }));
    expect(screen.getByLabelText('Pregunta')).toHaveValue('Pregunta de prueba uno');
    expect(screen.getByRole('button', { name: 'Cambiar pregunta sugerida 1' })).toBeInTheDocument();
    expect(screen.queryByText('Formula una pregunta para recuperar evidencia verificable del corpus seleccionado.')).not.toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: '¿En qué trabajas?' })).not.toBeInTheDocument();
    expect(screen.getByLabelText('Pregunta')).toBeInTheDocument();
    initial.unmount();

    vi.mocked(ragApi.getConversation).mockResolvedValue(conversation([
      { id: 1, role: 'user', content: 'Pregunta anterior', strategy_id: 'hybrid_rrf_cohere', run_id: null, created_at: '2026-07-03T00:00:00Z', response: null },
      { id: 2, role: 'assistant', content: 'Respuesta anterior', strategy_id: 'hybrid_rrf_cohere', run_id: 'run_1', created_at: '2026-07-03T00:00:01Z', response: response() },
    ]));
    renderPage('/chat?conversation_id=conv_1');

    expect(await screen.findByText('Respuesta anterior')).toBeInTheDocument();
    expect(screen.queryByText('Pregunta', { selector: 'span' })).not.toBeInTheDocument();
    expect(screen.queryByText('Respuesta', { selector: 'span' })).not.toBeInTheDocument();
  });

  it('keeps multi-strategy selection inside a compact dropdown', async () => {
    renderPage();

    const selector = await screen.findByLabelText('Selector de estrategias');
    expect(selector).toHaveTextContent('Recuperación Léxica — BM25');
    fireEvent.click(selector);

    const cohere = screen.getByRole('checkbox', { name: 'Recuperación Híbrida con Reranking — Cohere' });
    fireEvent.click(cohere);
    expect(selector).toHaveTextContent('2 estrategias seleccionadas');
  });

  it('replaces a suggested question without repeating the visible ones', async () => {
    vi.mocked(ragApi.listBenchmarkQuestions).mockReset();
    vi.mocked(ragApi.listBenchmarkQuestions)
      .mockResolvedValueOnce([
        { query_id: 'query_1', text: 'Pregunta de prueba uno' },
        { query_id: 'query_2', text: 'Pregunta de prueba dos' },
        { query_id: 'query_3', text: 'Pregunta de prueba tres' },
      ])
      .mockResolvedValueOnce([{ query_id: 'query_4', text: 'Pregunta renovada' }]);
    renderPage();

    await screen.findByText('Pregunta de prueba dos');
    fireEvent.click(screen.getByRole('button', { name: 'Cambiar pregunta sugerida 2' }));

    await waitFor(() => expect(ragApi.listBenchmarkQuestions).toHaveBeenLastCalledWith(
      'demo',
      1,
      ['query_1', 'query_2', 'query_3'],
    ));
    expect(await screen.findByText('Pregunta renovada')).toBeInTheDocument();
  });

  it('shows a compact high-contrast alert when no corpus exists', async () => {
    vi.mocked(ragApi.listProjects).mockResolvedValue([]);
    renderPage();

    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Importe un corpus en Home para comenzar a conversar.');
    expect(screen.getByRole('heading', { name: 'RAG Optimizer', level: 1 })).toBeInTheDocument();
    expect(alert).toHaveClass('m-0', 'w-full', 'rounded-none', 'bg-[#c74634]/95', 'text-white');
    expect(alert).not.toHaveClass('m-4', 'rounded-lg');
    expect(screen.queryByRole('link', { name: /Importar corpus/i })).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Proyecto del chat')).not.toBeInTheDocument();
    expect(screen.queryByRole('group', { name: 'Estrategias para comparar' })).not.toBeInTheDocument();
  });

  it('continues the active server conversation when the send button is used', async () => {
    vi.mocked(ragApi.getConversation).mockResolvedValue(conversation([
      { id: 1, role: 'user', content: 'Pregunta anterior', strategy_id: 'lexical_bm25', run_id: null, created_at: '2026-07-03T00:00:00Z', response: null },
    ]));
    vi.mocked(ragApi.chat).mockResolvedValue(response());
    renderPage('/chat?conversation_id=conv_1');

    expect(await screen.findByText('Pregunta anterior')).toBeInTheDocument();
    const composer = screen.getByLabelText('Pregunta');
    fireEvent.change(composer, { target: { value: 'Continuar análisis' } });
    fireEvent.click(screen.getByRole('button', { name: 'Enviar pregunta' }));

    await waitFor(() => expect(ragApi.chat).toHaveBeenCalledWith('demo', expect.objectContaining({
      question: 'Continuar análisis',
      conversation_id: 'conv_1',
      allow_external_processing: true,
    })));
  });

  it('disables dense strategies when the selected project only has a lexical index', async () => {
    vi.mocked(ragApi.listProjects).mockResolvedValue([
      { id: 'lexical', name: 'Solo léxico', corpus_path: 'D:/corpus', created_at: '2026-07-03T00:00:00Z', index_revision: 'rev-1', lexical_ready: true, dense_ready: false },
    ]);
    renderPage();

    const denseOption = await screen.findByTitle('requiere índice denso');
    expect(denseOption.querySelector('input')).toBeDisabled();
    await waitFor(() => expect(screen.getByRole('checkbox', { name: 'Recuperación Léxica — BM25' })).toBeChecked());
    expect(screen.queryByText(/Autorizar procesamiento externo/i)).not.toBeInTheDocument();
  });

  it('disables strategies whose provider is unavailable and shows the API reason', async () => {
    vi.mocked(ragApi.listStrategies).mockResolvedValue([
      { id: 'lexical_bm25', label: 'Lexical BM25', description: 'Local', requires_dense: false, reranker: 'none', agentic: false, remote_context: false, available: true, location: 'local' },
      { id: 'hybrid_rrf_cohere', label: 'Hybrid + Cohere', description: 'Rerank', requires_dense: true, reranker: 'cohere', agentic: false, remote_context: true, available: false, unavailable_reason: 'Cohere no está configurado', location: 'mixed', provider: 'Cohere' },
    ]);
    renderPage();

    const unavailable = await screen.findByTitle('Cohere no está configurado');
    expect(unavailable.querySelector('input')).toBeDisabled();
    expect(screen.queryByText(/Autorizar procesamiento externo/i)).not.toBeInTheDocument();
  });
});
