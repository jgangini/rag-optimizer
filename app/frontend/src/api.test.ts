import { afterEach, describe, expect, it, vi } from 'vitest';

import { ragApi } from './api';

describe('ragApi.previewArtifact', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('requests ten rows and forwards the selected query_id', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ artifact: 'corpus', columns: [], rows: [], total_rows: 0, query_ids: [] }),
    });
    vi.stubGlobal('fetch', fetchMock);

    await ragApi.previewArtifact('project id', 'corpus', 10, 'query/2');

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe(
      '/api/projects/project%20id/artifacts/corpus/preview?limit=10&query_id=query%2F2',
    );
  });

  it('requests the requested preview page offset', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ artifact: 'corpus', columns: [], rows: [], total_rows: 0, query_ids: [] }),
    });
    vi.stubGlobal('fetch', fetchMock);

    await ragApi.previewArtifact('project id', 'corpus', 10, undefined, 10);

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe(
      '/api/projects/project%20id/artifacts/corpus/preview?limit=10&offset=10',
    );
  });

  it('forwards a content search for server-side filtering', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ artifact: 'corpus', columns: [], rows: [], total_rows: 0, query_ids: [] }),
    });
    vi.stubGlobal('fetch', fetchMock);

    await ragApi.previewArtifact('project id', 'corpus', 10, undefined, 0, 'terms / notes');

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe(
      '/api/projects/project%20id/artifacts/corpus/preview?limit=10&search=terms+%2F+notes',
    );
  });
});

describe('ragApi.listBenchmarkQuestions', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('requests random benchmark questions and excludes visible ones', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => [] });
    vi.stubGlobal('fetch', fetchMock);

    await ragApi.listBenchmarkQuestions('project id', 1, ['query/1', 'query 2']);

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe(
      '/api/projects/project%20id/benchmark-questions?limit=1&exclude_query_id=query%2F1&exclude_query_id=query+2',
    );
  });
});

describe('ragApi.compareChat', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('sends one question to the selected strategies for comparison', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ conversation_id: 'conv_1', responses: [] }),
    });
    vi.stubGlobal('fetch', fetchMock);

    await ragApi.compareChat('project id', {
      question: 'Compare this evidence',
      strategy_ids: ['lexical_bm25', 'hybrid_rrf'],
      allow_external_processing: true,
      top_k: 10,
    });

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe(
      '/api/projects/project%20id/chat/compare',
    );
    expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({
      method: 'POST',
      body: JSON.stringify({
        question: 'Compare this evidence',
        strategy_ids: ['lexical_bm25', 'hybrid_rrf'],
        allow_external_processing: true,
        top_k: 10,
      }),
    });
  });
});

describe('ragApi.compareChatStream', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('parses progress events split across response chunks', async () => {
    const encoder = new TextEncoder();
    const payload = [
      JSON.stringify({ type: 'started', conversation_id: 'conv_1', strategy_ids: ['lexical_bm25'], total_strategies: 1 }),
      JSON.stringify({
        type: 'strategy_completed',
        conversation_id: 'conv_1',
        strategy_id: 'lexical_bm25',
        strategy_index: 1,
        total_strategies: 1,
        response: {
          answer: 'Respuesta con evidencia.',
          strategy_id: 'lexical_bm25',
          conversation_id: 'conv_1',
          run_id: 'run_1',
          citations: [],
          metrics: {
            retrieval_ms: 1,
            rerank_ms: 0,
            generation_ms: 2,
            total_ms: 3,
            input_tokens: 4,
            output_tokens: 5,
            external_context_chars: 6,
          },
          trace: [],
        },
      }),
      JSON.stringify({ type: 'completed', conversation_id: 'conv_1', total_strategies: 1, success: true }),
    ].join('\n') + '\n';
    const bytes = encoder.encode(payload);
    const chunks = [bytes.slice(0, 37), bytes.slice(37, 163), bytes.slice(163)];
    let chunkIndex = 0;
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      body: {
        getReader: () => ({
          read: async () => chunkIndex < chunks.length
            ? { done: false, value: chunks[chunkIndex++] }
            : { done: true, value: undefined },
        }),
      },
    });
    vi.stubGlobal('fetch', fetchMock);
    const onEvent = vi.fn();

    const result = await ragApi.compareChatStream('project id', {
      question: 'Compare this evidence',
      strategy_ids: ['lexical_bm25'],
      allow_external_processing: true,
      top_k: 10,
    }, onEvent);

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe(
      '/api/projects/project%20id/chat/compare/stream',
    );
    expect(onEvent).toHaveBeenCalledTimes(3);
    expect(result.conversation_id).toBe('conv_1');
    expect(result.responses[0]?.answer).toBe('Respuesta con evidencia.');
  });
});

describe('ragApi calibration experiments', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('creates an experiment with automatic optimization and frozen context', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ id: 'experiment_1', project_id: 'project id', status: 'awaiting_approval' }),
    });
    vi.stubGlobal('fetch', fetchMock);
    const calibration = {
      strategies: ['lexical_bm25'],
      sample_size: 30,
      weights: { quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 },
      allow_external_reranking: false,
      allow_agentic_processing: false,
    };

    const useCaseContext = {
      original_description: 'Soporte', normalized_summary: 'Soporte interno', objectives: ['Calidad'], priority_question_types: [], suggestions: [], accepted_suggestion_ids: [], origin: 'user' as const,
    };
    await ragApi.createCalibrationExperiment('project id', {
      calibration,
      optimization_mode: 'auto',
      advisor_model: 'gpt-5.5',
      use_case_context: useCaseContext,
    });

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe('/api/projects/project%20id/calibration-experiments');
    expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({
      method: 'POST',
      body: JSON.stringify({ calibration, optimization_mode: 'auto', advisor_model: 'gpt-5.5', use_case_context: useCaseContext }),
    });
  });

  it('analyses use-case context without creating an experiment', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ context: { normalized_summary: 'Soporte interno' } }) });
    vi.stubGlobal('fetch', fetchMock);
    const calibration = { strategies: ['lexical_bm25'], sample_size: 30, weights: { quality: 0.5, latency: 0.2, cost: 0.15, privacy: 0.1, stability: 0.05 }, allow_external_reranking: false, allow_agentic_processing: false };

    await ragApi.analyzeCalibrationExperimentContext('project id', { calibration, advisor_model: 'gpt-5.5', description: 'Soporte interno' });

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe('/api/projects/project%20id/calibration-experiments/context-analysis');
    expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({ method: 'POST', body: JSON.stringify({ calibration, advisor_model: 'gpt-5.5', description: 'Soporte interno' }) });
  });

  it('applies only explicitly selected recommendation ids', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ experiment_id: 'experiment/1', calibration: {}, applied_recommendation_ids: ['recommendation_1'] }) });
    vi.stubGlobal('fetch', fetchMock);

    await ragApi.applyCalibrationExperimentRecommendations('experiment/1', ['recommendation_1']);

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe('/api/calibration-experiments/experiment%2F1/recommendations/apply');
    expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({ method: 'POST', body: JSON.stringify({ recommendation_ids: ['recommendation_1'] }) });
  });

  it('sends advisor messages only to the selected experiment', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ experiment_id: 'experiment/1', message: 'Respuesta', referenced_trial_ids: [], proposal: null, fallback: false }),
    });
    vi.stubGlobal('fetch', fetchMock);

    await ragApi.sendCalibrationExperimentAdvisorMessage('experiment/1', { message: 'Explica el resultado', report_ids: ['experiment/1', 'experiment/2'] });

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe('/api/calibration-experiments/experiment%2F1/advisor/messages');
    expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({
      method: 'POST',
      body: JSON.stringify({ message: 'Explica el resultado', report_ids: ['experiment/1', 'experiment/2'] }),
    });
  });

  it.each(['approve', 'reject'] as const)('sends the %s advisor decision with its proposal id', async (decision) => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ experiment_id: 'experiment_1', proposal_id: 'proposal_1', requires_approval: false }),
    });
    vi.stubGlobal('fetch', fetchMock);

    await ragApi.sendCalibrationExperimentAdvisorMessage('experiment_1', {
      proposal_id: 'proposal_1',
      decision,
    });

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe('/api/calibration-experiments/experiment_1/advisor/messages');
    expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({
      method: 'POST',
      body: JSON.stringify({ proposal_id: 'proposal_1', decision }),
    });
  });

  it('approves exactly the plan hash shown to the user', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ id: 'experiment_1', project_id: 'project-a', status: 'pending' }),
    });
    vi.stubGlobal('fetch', fetchMock);

    await ragApi.approveCalibrationExperiment('experiment_1', 'plan_hash_1');

    expect(String(fetchMock.mock.calls[0]?.[0])).toBe('/api/calibration-experiments/experiment_1/approve');
    expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({
      method: 'POST',
      body: JSON.stringify({ plan_hash: 'plan_hash_1' }),
    });
  });
});
