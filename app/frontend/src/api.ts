import type {
  ApplyRecommendationsResponse,
  BenchmarkQuestion,
  CalibrationExperiment,
  CalibrationRequest,
  CalibrationResult,
  ContextAnalysisRequest,
  ChatComparisonEvent,
  ChatComparisonRequest,
  ChatComparisonResponse,
  ChatRequest,
  ChatResponse,
  ConversationDetail,
  ConversationSummary,
  ExperimentAdvisorRequest,
  ExperimentAdvisorResponse,
  ExperimentReport,
  ExperimentRequest,
  JobRun,
  ParquetArtifact,
  ParquetArtifactPreview,
  Project,
  ProviderSettings,
  StrategyProfile,
  UseCaseAnalysis,
} from './types';

const API_BASE = String(import.meta.env.VITE_API_BASE || '/api').replace(/\/$/, '');

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API_BASE + path, {
    ...init,
    headers: {
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  });

  const payload = await response.json().catch(() => null) as unknown;
  if (!response.ok) {
    const detail =
      payload && typeof payload === 'object' && 'detail' in payload
        ? String((payload as { detail: unknown }).detail)
        : response.statusText || 'La solicitud no pudo completarse.';
    throw new Error(detail);
  }
  return payload as T;
}

async function requestText(path: string): Promise<string> {
  const response = await fetch(API_BASE + path);
  if (!response.ok) {
    const payload = await response.json().catch(() => null) as unknown;
    const detail = payload && typeof payload === 'object' && 'detail' in payload
      ? String((payload as { detail: unknown }).detail)
      : response.statusText || 'La solicitud no pudo completarse.';
    throw new Error(detail);
  }
  return response.text();
}

async function streamRequest<T>(
  path: string,
  init: RequestInit,
  onEvent: (event: T) => void,
): Promise<void> {
  const response = await fetch(API_BASE + path, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...init.headers,
    },
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null) as unknown;
    const detail = payload && typeof payload === 'object' && 'detail' in payload
      ? String((payload as { detail: unknown }).detail)
      : response.statusText || 'La solicitud no pudo completarse.';
    throw new Error(detail);
  }
  if (!response.body) throw new Error('El navegador no pudo abrir el flujo de progreso.');

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { done, value } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';
    lines.filter((line) => line.trim()).forEach((line) => onEvent(JSON.parse(line) as T));
    if (done) break;
  }
  if (buffer.trim()) onEvent(JSON.parse(buffer) as T);
}

function id(value: string): string {
  return encodeURIComponent(value);
}

export const ragApi = {
  health: () => request<{ status: string }>('/health'),
  getProviderSettings: () => request<ProviderSettings>('/settings/providers'),
  refreshProviderModels: () => request<ProviderSettings>('/settings/providers?refresh_models=true'),
  saveProviderSettings: (payload: {
    openai_api_key?: string;
    cohere_api_key?: string;
    calibration_advisor_model?: string | null;
    benchmark_generation_model?: string | null;
    benchmark_evaluation_model?: string | null;
    calibration_advisor_retry_limit?: number;
  }) =>
    request<ProviderSettings>('/settings/providers', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  listStrategies: () => request<StrategyProfile[]>('/strategies'),
  listProjects: () => request<Project[]>('/projects'),
  deleteProject: (projectId: string, cancelActive = false) =>
    request<{ status: string; run_ids?: string[] }>('/projects/' + id(projectId) + (cancelActive ? '?cancel_active=true' : ''), { method: 'DELETE' }),
  createProject: (name: string, corpusPath: string) =>
    request<Project>('/projects', {
      method: 'POST',
      body: JSON.stringify({ name, corpus_path: corpusPath }),
    }),
  importProject: (name: string, archive: File) =>
    request<{ project: Project; job_id: string }>(
      '/projects/import?name=' + encodeURIComponent(name),
      {
        method: 'POST',
        body: archive,
        headers: { 'Content-Type': 'application/zip' },
      },
    ),
  importNotes: (name: string, archive: File) =>
    request<{ project: Project; job_id: string }>(
      '/projects/import-notes?name=' + encodeURIComponent(name),
      {
        method: 'POST',
        body: archive,
        headers: { 'Content-Type': 'application/zip' },
      },
    ),
  uploadEvaluation: (projectId: string, archive: File) =>
    request<{ project: Project; job_id: string }>(
      '/projects/' + id(projectId) + '/evaluation',
      {
        method: 'POST',
        body: archive,
        headers: { 'Content-Type': 'application/zip' },
      },
    ),
  startIndex: (projectId: string, dense = true, force = false, openaiDense = false) =>
    request<{ job_id: string }>('/projects/' + id(projectId) + '/index', {
      method: 'POST',
      body: JSON.stringify({ dense, force, openai_dense: openaiDense }),
    }),
  getJob: (jobId: string) => request<JobRun>('/jobs/' + id(jobId)),
  previewArtifact: (projectId: string, artifact: ParquetArtifact, limit = 10, queryId?: string, offset = 0, search = '') => {
    const query = new URLSearchParams({ limit: String(limit) });
    if (queryId?.trim()) query.set('query_id', queryId.trim());
    if (offset > 0) query.set('offset', String(offset));
    if (search.trim()) query.set('search', search.trim());
    return request<ParquetArtifactPreview>(
      '/projects/' + id(projectId) + '/artifacts/' + artifact + '/preview?' + query.toString(),
    );
  },
  listBenchmarkQuestions: (projectId: string, limit = 3, excludedQueryIds: string[] = []) => {
    const query = new URLSearchParams({ limit: String(limit) });
    excludedQueryIds.forEach((queryId) => {
      if (queryId.trim()) query.append('exclude_query_id', queryId.trim());
    });
    return request<BenchmarkQuestion[]>('/projects/' + id(projectId) + '/benchmark-questions?' + query.toString());
  },
  listConversations: (projectId?: string, search = '', limit = 20) => {
    const query = new URLSearchParams({ limit: String(limit) });
    if (projectId) query.set('project_id', projectId);
    if (search.trim()) query.set('search', search.trim());
    return request<ConversationSummary[]>('/conversations?' + query.toString());
  },
  getConversation: (conversationId: string) =>
    request<ConversationDetail>('/conversations/' + id(conversationId)),
  deleteConversation: (conversationId: string) =>
    request<{ status: string }>('/conversations/' + id(conversationId), { method: 'DELETE' }),
  chat: (projectId: string, payload: ChatRequest) =>
    request<ChatResponse>('/projects/' + id(projectId) + '/chat', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  compareChat: (projectId: string, payload: ChatComparisonRequest) =>
    request<ChatComparisonResponse>('/projects/' + id(projectId) + '/chat/compare', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  compareChatStream: async (
    projectId: string,
    payload: ChatComparisonRequest,
    onEvent: (event: ChatComparisonEvent) => void,
  ): Promise<ChatComparisonResponse> => {
    let conversationId = '';
    let failure = '';
    const responses: ChatResponse[] = [];
    await streamRequest<ChatComparisonEvent>(
      '/projects/' + id(projectId) + '/chat/compare/stream',
      { method: 'POST', body: JSON.stringify(payload) },
      (event) => {
        conversationId = event.conversation_id || conversationId;
        if (event.type === 'strategy_completed' && event.response) {
          responses.push(event.response);
        }
        if (event.type === 'strategy_failed') failure = event.error || 'La estrategia falló.';
        onEvent(event);
      },
    );
    if (failure) throw new Error(failure);
    if (!conversationId) throw new Error('El servidor no devolvió la conversación iniciada.');
    return { conversation_id: conversationId, responses };
  },
  startCalibration: (projectId: string, payload: CalibrationRequest) =>
    request<{ run_id: string }>('/projects/' + id(projectId) + '/calibrations', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listCalibrations: (projectId: string) =>
    request<JobRun<CalibrationResult>[]>('/projects/' + id(projectId) + '/calibrations'),
  listCalibrationHistory: () => request<JobRun<CalibrationResult>[]>('/calibrations'),
  deleteCalibration: (projectId: string, runId: string) =>
    request<{ status: string; run_id: string }>('/projects/' + id(projectId) + '/calibrations/' + id(runId), {
      method: 'DELETE',
    }),
  deleteCalibrationHistory: (runId: string) =>
    request<{ status: string; run_id: string }>('/calibrations/' + id(runId), {
      method: 'DELETE',
    }),
  getCalibrationConfig: (projectId: string) =>
    request<CalibrationRequest>('/projects/' + id(projectId) + '/calibration-config'),
  uploadCalibrationSample: (projectId: string, sample: File) =>
    request<{ evaluation_file: string; query_count: number }>(
      '/projects/' + id(projectId) + '/calibration-samples',
      {
        method: 'POST',
        body: sample,
        headers: { 'Content-Type': 'application/x-ndjson' },
      },
    ),
  saveCalibrationConfig: (projectId: string, payload: CalibrationRequest) =>
    request<CalibrationRequest>('/projects/' + id(projectId) + '/calibration-config', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  getCalibration: (projectId: string, runId: string) =>
    request<JobRun<CalibrationResult>>(
      '/projects/' + id(projectId) + '/calibrations/' + id(runId),
    ),
  cancelCalibration: (projectId: string, runId: string) =>
    request<{ status: string }>(
      '/projects/' + id(projectId) + '/calibrations/' + id(runId) + '/cancel',
      { method: 'POST' },
    ),
  createCalibrationExperiment: (projectId: string, payload: ExperimentRequest) =>
    request<CalibrationExperiment>('/projects/' + id(projectId) + '/calibration-experiments', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  analyzeCalibrationExperimentContext: (projectId: string, payload: ContextAnalysisRequest) =>
    request<UseCaseAnalysis>('/projects/' + id(projectId) + '/calibration-experiments/context-analysis', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listProjectCalibrationExperiments: (projectId: string) =>
    request<CalibrationExperiment[]>('/projects/' + id(projectId) + '/calibration-experiments'),
  listCalibrationExperiments: () => request<CalibrationExperiment[]>('/calibration-experiments'),
  getCalibrationExperiment: (experimentId: string) =>
    request<CalibrationExperiment>('/calibration-experiments/' + id(experimentId)),
  approveCalibrationExperiment: (experimentId: string, planHash: string) =>
    request<CalibrationExperiment>('/calibration-experiments/' + id(experimentId) + '/approve', {
      method: 'POST',
      body: JSON.stringify({ plan_hash: planHash }),
    }),
  pauseCalibrationExperiment: (experimentId: string) =>
    request<CalibrationExperiment>('/calibration-experiments/' + id(experimentId) + '/pause', { method: 'POST' }),
  resumeCalibrationExperiment: (experimentId: string) =>
    request<CalibrationExperiment>('/calibration-experiments/' + id(experimentId) + '/resume', { method: 'POST' }),
  cancelCalibrationExperiment: (experimentId: string) =>
    request<CalibrationExperiment>('/calibration-experiments/' + id(experimentId) + '/cancel', { method: 'POST' }),
  sendCalibrationExperimentAdvisorMessage: (experimentId: string, payload: ExperimentAdvisorRequest) =>
    request<ExperimentAdvisorResponse>('/calibration-experiments/' + id(experimentId) + '/advisor/messages', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  clearCalibrationExperimentAdvisorMessages: (experimentId: string) =>
    request<{ deleted: number }>('/calibration-experiments/' + id(experimentId) + '/advisor/messages', { method: 'DELETE' }),
  getCalibrationExperimentReport: (experimentId: string, format: 'json'): Promise<ExperimentReport> =>
    request<ExperimentReport>('/calibration-experiments/' + id(experimentId) + '/report?format=' + format),
  getCalibrationExperimentReportMarkdown: (experimentId: string) =>
    requestText('/calibration-experiments/' + id(experimentId) + '/report?format=markdown'),
  applyCalibrationExperimentRecommendations: (experimentId: string, recommendationIds: string[]) =>
    request<ApplyRecommendationsResponse>('/calibration-experiments/' + id(experimentId) + '/recommendations/apply', {
      method: 'POST',
      body: JSON.stringify({ recommendation_ids: recommendationIds }),
    }),
  deleteCalibrationExperiment: (experimentId: string) =>
    request<{ status: string; experiment_id?: string }>('/calibration-experiments/' + id(experimentId), { method: 'DELETE' }),
};
