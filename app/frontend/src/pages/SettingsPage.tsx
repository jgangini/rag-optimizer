import { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { ragApi } from '../api';
import type { ProviderCredentialStatus } from '../types';

type ProviderId = 'openai' | 'cohere';
type SettingsTab = ProviderId | 'agent';

const providers: Record<ProviderId, {
  name: string;
  inputLabel: string;
  model: string;
  apiKeysUrl: string;
}> = {
  openai: {
    name: 'OpenAI',
    inputLabel: 'OpenAI API Key',
    model: 'text-embedding-3-small y gpt-5.4-nano',
    apiKeysUrl: 'https://platform.openai.com/api-keys',
  },
  cohere: {
    name: 'Cohere',
    inputLabel: 'Cohere API Key',
    model: 'rerank-v4.0-fast',
    apiKeysUrl: 'https://dashboard.cohere.com/api-keys',
  },
};

function StatusPill({ status }: { status?: ProviderCredentialStatus }) {
  const configured = status?.configured;
  return (
    <span className={'status-pill border ' + (configured
      ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
      : 'border-slate-200 bg-slate-50 text-slate-700')}>
      Estado: {configured ? 'Configurada' : 'No configurada'}
    </span>
  );
}

function ParameterHelp({ label, description, id, align = 'start' }: { label: string; description: string; id: string; align?: 'start' | 'end' }) {
  return (
    <span className="group relative inline-flex shrink-0 items-center self-center leading-none">
      <button type="button" aria-label={`Ayuda sobre ${label}`} aria-describedby={id} className="inline-flex h-5 w-5 items-center justify-center rounded-full border border-slate-300 text-[11px] font-bold text-slate-500 transition-colors hover:border-primary hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40">
        <span aria-hidden="true">?</span>
      </button>
      <span id={id} className="sr-only">{description}</span>
      <span aria-hidden="true" className={'pointer-events-none absolute top-full z-30 mt-2 w-72 rounded-lg bg-slate-900 px-3 py-2 text-xs font-normal leading-5 text-white opacity-0 shadow-lg transition-opacity group-hover:opacity-100 group-focus-within:opacity-100 ' + (align === 'end' ? 'right-0' : 'left-0')}>{description}</span>
    </span>
  );
}

export function SettingsPage() {
  const queryClient = useQueryClient();
  const [activeTab, setActiveTab] = useState<SettingsTab>('openai');
  const [keys, setKeys] = useState<Record<ProviderId, string>>({ openai: '', cohere: '' });
  const [advisorModel, setAdvisorModel] = useState<string | null>(null);
  const [generationModel, setGenerationModel] = useState<string | null>(null);
  const [evaluationModel, setEvaluationModel] = useState<string | null>(null);
  const [advisorRetryLimit, setAdvisorRetryLimit] = useState<number | null>(null);
  const settingsQuery = useQuery({ queryKey: ['provider-settings'], queryFn: ragApi.getProviderSettings, retry: false });
  const advisor = settingsQuery.data?.calibration_advisor;
  const availableModels = advisor?.available_models ?? [];
  const hasModelCatalog = availableModels.length > 0;

  useEffect(() => {
    if (!settingsQuery.data) return;
    const preferredAdvisor = advisor?.model
      ?? (availableModels.includes('gpt-5.5') ? 'gpt-5.5' : '');
    if (advisorModel === null || (!advisorModel && preferredAdvisor)) setAdvisorModel(preferredAdvisor);
    if (generationModel === null) setGenerationModel(advisor?.generation_model ?? '');
    if (evaluationModel === null) setEvaluationModel(advisor?.evaluation_model ?? '');
    if (advisorRetryLimit === null) setAdvisorRetryLimit(advisor?.retry_limit ?? 1);
  }, [advisor?.evaluation_model, advisor?.generation_model, advisor?.model, advisor?.retry_limit, advisorModel, advisorRetryLimit, availableModels, evaluationModel, generationModel, settingsQuery.data]);

  const advisorModelChanged = advisorModel !== null && advisorModel !== (advisor?.model ?? '');
  const generationModelChanged = generationModel !== null && generationModel !== (advisor?.generation_model ?? '');
  const evaluationModelChanged = evaluationModel !== null && evaluationModel !== (advisor?.evaluation_model ?? '');
  const advisorRetryLimitChanged = advisorRetryLimit !== null && advisorRetryLimit !== (advisor?.retry_limit ?? 1);
  const selectedModelUnavailable = hasModelCatalog && [advisorModel, generationModel, evaluationModel].some(
    (model) => Boolean(model && !availableModels.includes(model)),
  );
  const activeProvider = activeTab === 'agent' ? null : { id: activeTab, ...providers[activeTab] };
  const status = activeProvider ? settingsQuery.data?.[activeProvider.id] : settingsQuery.data?.openai;
  const savedKeyMask = activeProvider ? status?.masked_key?.replace(/•/g, '*') : undefined;
  const hasChanges = Boolean(
    keys.openai
    || keys.cohere
    || (advisorModelChanged && advisorModel)
    || (generationModelChanged && generationModel)
    || (evaluationModelChanged && evaluationModel)
    || advisorRetryLimitChanged,
  );

  const save = useMutation({
    mutationFn: () => ragApi.saveProviderSettings({
      ...(keys.openai ? { openai_api_key: keys.openai } : {}),
      ...(keys.cohere ? { cohere_api_key: keys.cohere } : {}),
      ...(advisorModelChanged && advisorModel ? { calibration_advisor_model: advisorModel } : {}),
      ...(generationModelChanged && generationModel ? { benchmark_generation_model: generationModel } : {}),
      ...(evaluationModelChanged && evaluationModel ? { benchmark_evaluation_model: evaluationModel } : {}),
      ...(advisorRetryLimitChanged && advisorRetryLimit !== null ? { calibration_advisor_retry_limit: advisorRetryLimit } : {}),
    }),
    onSuccess: (settings) => {
      setKeys({ openai: '', cohere: '' });
      queryClient.setQueryData(['provider-settings'], settings);
      void queryClient.invalidateQueries({ queryKey: ['strategies'] });
    },
  });
  const refreshModels = useMutation({
    mutationFn: ragApi.refreshProviderModels,
    onSuccess: (settings) => queryClient.setQueryData(['provider-settings'], settings),
  });

  return (
    <form
      className="space-y-6"
      onSubmit={(event) => {
        event.preventDefault();
        if (hasChanges) save.mutate();
      }}
    >
      <header className="grid items-start gap-4 sm:grid-cols-[minmax(0,1fr)_auto]">
        <div className="min-w-0">
          <p className="eyebrow">Configuracion</p>
          <h1 className="mt-1 text-3xl font-bold tracking-tight text-ink">Settings</h1>
          <p className="mt-2 text-sm leading-6 text-slate-600">
            {import.meta.env.MODE === 'unir'
              ? 'Los ajustes se comparten con todos los usuarios del tribunal. Las consultas, la indexación remota y las calibraciones pueden generar cargos en las cuentas configuradas.'
              : 'Configure las API keys y el comportamiento del Agent. Las claves se guardan solo en el estado local de Docker y nunca vuelven a mostrarse en esta interfaz.'}
          </p>
        </div>
        <button type="submit" className="btn-primary justify-self-end" disabled={!hasChanges || save.isPending}>
          {save.isPending ? 'Saving...' : 'Save'}
        </button>
      </header>

      <section className="panel p-5 sm:p-6" aria-label="Configuracion de IA">
        <nav className="flex gap-2 border-b border-line" aria-label="Configuración de IA">
          {(Object.keys(providers) as ProviderId[]).map((id) => (
            <button
              key={id}
              type="button"
              aria-pressed={activeTab === id}
              aria-controls="provider-settings-panel"
              className={'-mb-px border-b-2 px-4 py-2 text-sm font-semibold transition-colors ' + (activeTab === id
                ? 'border-[#c74634] text-[#c74634]'
                : 'border-transparent text-slate-500 hover:text-ink')}
              onClick={() => setActiveTab(id)}
            >
              {providers[id].name}
            </button>
          ))}
          <button
            type="button"
            aria-pressed={activeTab === 'agent'}
            aria-controls="agent-settings-panel"
            className={'-mb-px border-b-2 px-4 py-2 text-sm font-semibold transition-colors ' + (activeTab === 'agent'
              ? 'border-[#c74634] text-[#c74634]'
              : 'border-transparent text-slate-500 hover:text-ink')}
            onClick={() => setActiveTab('agent')}
          >
            Agent
          </button>
        </nav>

        {activeProvider ? <section id="provider-settings-panel" className="mt-5 space-y-5" aria-labelledby={`${activeProvider.id}-settings-title`}>
          <div className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-line bg-slate-50 p-4">
            <h2 id={`${activeProvider.id}-settings-title`} className="text-lg font-semibold text-ink">{activeProvider.name} API</h2>
            <StatusPill status={status} />
          </div>

          <div>
            <label htmlFor={`${activeProvider.id}-api-key`} className="field-label">{activeProvider.inputLabel}</label>
            <input
              id={`${activeProvider.id}-api-key`}
              className="field font-mono"
              type="password"
              autoComplete="off"
              value={keys[activeProvider.id]}
              onChange={(event) => setKeys((current) => ({ ...current, [activeProvider.id]: event.target.value }))}
              placeholder={savedKeyMask ?? 'Introduzca la API key'}
            />
            <p className="mt-2 text-xs text-slate-600">Modelo predeterminado: <strong className="text-ink">{activeProvider.model}</strong></p>
            <a className="mt-2 inline-block text-sm font-medium text-red-800 underline underline-offset-4 hover:text-red-950" href={activeProvider.apiKeysUrl} target="_blank" rel="noopener noreferrer">
              Crear una clave API en {activeProvider.name} <span className="text-xs font-normal">(nueva pestaña)</span>
            </a>
          </div>
        </section> : <section id="agent-settings-panel" className="mt-5 space-y-5" aria-labelledby="agent-settings-title">
          <div className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-line bg-slate-50 p-4">
            <div>
              <h2 id="agent-settings-title" className="text-lg font-semibold text-ink">Agent</h2>
              <p id="agent-settings-help" className="mt-1 max-w-3xl text-sm leading-6 text-slate-600">
                Configure el asesor y los modelos del benchmark. Si el análisis del caso de uso no devuelve una respuesta verificable, se reintenta dentro del límite indicado y luego se conserva el fallback seguro; la calibración no se repite.
              </p>
            </div>
            <StatusPill status={status} />
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <div>
              <div className="flex items-center gap-1"><label htmlFor="calibration-advisor-model" className="field-label mb-0">Modelo del asesor de calibración</label><ParameterHelp label="Modelo del asesor de calibración" id="calibration-advisor-model-help" description="Analiza el contexto del caso de uso y propone recomendaciones opcionales. No ejecuta la calibración ni cambia los pesos sin confirmación." /></div>
              <select
                id="calibration-advisor-model"
                className="field mt-1.5"
                value={advisorModel ?? ''}
                disabled={settingsQuery.isPending || availableModels.length === 0}
                aria-describedby="agent-settings-help calibration-advisor-model-help agent-availability"
                onChange={(event) => setAdvisorModel(event.target.value)}
              >
                <option value="">Seleccione un modelo disponible</option>
                {advisorModel && !availableModels.includes(advisorModel) ? <option value={advisorModel} disabled>{advisorModel}{hasModelCatalog ? ' (no disponible)' : ''}</option> : null}
                {availableModels.map((model) => <option key={model} value={model}>{model}</option>)}
              </select>
            </div>

            <div>
              <div className="flex items-center gap-1"><label htmlFor="benchmark-generation-model" className="field-label mb-0">Generador del benchmark</label><ParameterHelp label="Generador del benchmark" id="benchmark-generation-model-help" align="end" description="Genera las respuestas con las que se evalúan las estrategias seleccionadas en las nuevas calibraciones." /></div>
              <select
                id="benchmark-generation-model"
                className="field mt-1.5"
                value={generationModel ?? ''}
                disabled={settingsQuery.isPending || availableModels.length === 0}
                aria-describedby="agent-settings-help benchmark-generation-model-help agent-availability"
                onChange={(event) => setGenerationModel(event.target.value)}
              >
                <option value="">Seleccione un modelo disponible</option>
                {generationModel && !availableModels.includes(generationModel) ? <option value={generationModel} disabled>{generationModel}{hasModelCatalog ? ' (no disponible)' : ''}</option> : null}
                {availableModels.map((model) => <option key={model} value={model}>{model}</option>)}
              </select>
            </div>

            <div>
              <div className="flex items-center gap-1"><label htmlFor="benchmark-evaluation-model" className="field-label mb-0">Juez del benchmark</label><ParameterHelp label="Juez del benchmark" id="benchmark-evaluation-model-help" description="Evalúa la calidad de las respuestas generadas frente a la evidencia del benchmark en las nuevas calibraciones." /></div>
              <select
                id="benchmark-evaluation-model"
                className="field mt-1.5"
                value={evaluationModel ?? ''}
                disabled={settingsQuery.isPending || availableModels.length === 0}
                aria-describedby="agent-settings-help benchmark-evaluation-model-help agent-availability"
                onChange={(event) => setEvaluationModel(event.target.value)}
              >
                <option value="">Seleccione un modelo disponible</option>
                {evaluationModel && !availableModels.includes(evaluationModel) ? <option value={evaluationModel} disabled>{evaluationModel}{hasModelCatalog ? ' (no disponible)' : ''}</option> : null}
                {availableModels.map((model) => <option key={model} value={model}>{model}</option>)}
              </select>
            </div>

            <div>
              <div className="flex items-center gap-1"><label htmlFor="calibration-advisor-retry-limit" className="field-label mb-0">Reintentos del análisis de contexto</label><ParameterHelp label="Reintentos del análisis de contexto" id="calibration-advisor-retry-limit-help" align="end" description="Indica cuántas veces más se analiza el contexto si el asesor responde de forma no verificable. Al agotarlos se usa el fallback seguro; la calibración no se repite." /></div>
              <select
                id="calibration-advisor-retry-limit"
                className="field mt-1.5"
                value={advisorRetryLimit ?? 1}
                disabled={settingsQuery.isPending}
                aria-describedby="agent-settings-help calibration-advisor-retry-limit-help"
                onChange={(event) => setAdvisorRetryLimit(Number(event.target.value))}
              >
                <option value="0">0 — usar el fallback de inmediato</option>
                <option value="1">1 — un nuevo intento (predeterminado)</option>
                <option value="2">2 — hasta tres intentos totales</option>
                <option value="3">3 — hasta cuatro intentos totales</option>
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <p id="agent-availability" role="status" className={'text-sm ' + (hasModelCatalog || settingsQuery.isFetching || refreshModels.isPending ? 'text-slate-600' : 'text-amber-800')}>
              {refreshModels.isPending ? 'Consultando los modelos de OpenAI…'
                : refreshModels.isError ? 'No se pudo actualizar el catálogo. Vuelva a intentarlo.'
                : hasModelCatalog ? `${availableModels.length} modelos accesibles con la credencial actual.`
                : settingsQuery.isFetching ? 'Consultando los modelos de OpenAI…'
                : settingsQuery.isError ? 'No se pudo consultar la configuración del backend local.'
                : status?.configured ? 'La clave de OpenAI está guardada, pero el catálogo no devolvió modelos. Vuelva a consultar el catálogo.'
                : 'Guarde una clave API en la pestaña OpenAI para consultar sus modelos.'}
            </p>
            {status?.configured || settingsQuery.isError ? (
              <button type="button" className="btn-quiet" disabled={settingsQuery.isFetching || refreshModels.isPending || save.isPending} onClick={() => refreshModels.mutate()}>
                Actualizar modelos
              </button>
            ) : null}
          </div>
          {selectedModelUnavailable ? <p role="alert" className="text-sm text-red-700">Un modelo guardado ya no está disponible. Seleccione uno accesible antes de guardar.</p> : null}
        </section>}

        {save.isSuccess ? <p className="mt-5 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-900" role="status">La configuracion se aplico al backend local.</p> : null}
        {activeProvider && settingsQuery.isError ? <p className="mt-5 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800" role="alert">No se pudo consultar la configuración del backend local.</p> : null}
        {save.error ? <p className="mt-5 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800" role="alert">No se pudo guardar la configuración. Compruebe el backend local y vuelva a intentar.</p> : null}
      </section>
    </form>
  );
}
