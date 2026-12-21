import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import ReactMarkdown from 'react-markdown';
import { Link, useSearchParams } from 'react-router-dom';

import { ragApi } from '../api';
import { strategyLabel } from '../ragPipelines';
import type { BenchmarkQuestion, ChatComparisonEvent, ChatComparisonResponse, ChatResponse, Project, StrategyProfile } from '../types';

type UserMessage = {
  id: string;
  role: 'user';
  content: string;
  strategyId: string;
};

type AssistantMessage = {
  id: string;
  role: 'assistant';
  content: string;
  strategyId: string;
  response?: ChatResponse | null;
};

type Message = UserMessage | AssistantMessage;
type ChatMutationVariables = {
  targetProjectId: string;
  targetStrategyIds: string[];
  text: string;
  conversationId: string | null;
};
type StrategyProgressStatus = 'pending' | 'processing' | 'completed' | 'error' | 'skipped';
type StrategyProgress = {
  strategyId: string;
  status: StrategyProgressStatus;
  response?: ChatResponse;
  error?: string;
};
type PendingTurn = {
  question: string;
  conversationId: string | null;
  initialMessageCount: number;
  strategies: StrategyProgress[];
};

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'No se pudo completar la pregunta.';
}

function formatMs(value: number): string {
  if (value < 1_000) return Math.round(value) + ' ms';
  return (value / 1_000).toFixed(2) + ' s';
}

function StrategyBadge({ id, strategies }: { id: string; strategies: Map<string, StrategyProfile> }) {
  const strategy = strategies.get(id);
  return (
    <span className="status-pill border-blue-200 bg-blue-50 text-primary">
      {strategyLabel(id, strategy?.label)}
      {strategy?.remote_context ? <span className="text-[10px] text-amber-700">procesamiento externo</span> : null}
    </span>
  );
}

function progressLabel(status: StrategyProgressStatus): string {
  if (status === 'processing') return 'Procesando';
  if (status === 'completed') return 'Completada';
  if (status === 'error') return 'Con error';
  if (status === 'skipped') return 'No ejecutada';
  return 'Pendiente';
}

function StrategyProgressPanel({ turn, strategies }: { turn: PendingTurn; strategies: Map<string, StrategyProfile> }) {
  const activeIndex = turn.strategies.findIndex((item) => item.status === 'processing');
  const completed = turn.strategies.filter((item) => item.status === 'completed').length;
  const active = activeIndex >= 0 ? turn.strategies[activeIndex] : null;
  return (
    <section className="mx-auto w-full max-w-4xl rounded-xl border border-amber-200 bg-amber-50 p-4 shadow-sm" aria-label="Progreso de estrategias" aria-live="polite">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <p className="font-semibold text-amber-950">
            {active
              ? `Procesando ${strategyLabel(active.strategyId, strategies.get(active.strategyId)?.label)}`
              : completed === turn.strategies.length
                ? 'Comparación completada'
                : 'Comparación detenida'}
          </p>
          <p className="mt-1 text-xs text-amber-800">{completed} de {turn.strategies.length} estrategias completadas</p>
        </div>
        {active ? <span className="font-mono text-xs font-semibold text-amber-800">{activeIndex + 1} / {turn.strategies.length}</span> : null}
      </div>
      <ol className="mt-3 grid gap-2 sm:grid-cols-2" aria-label="Estado por estrategia">
        {turn.strategies.map((item) => (
          <li key={item.strategyId} className="flex min-w-0 items-center gap-2 rounded-lg border border-amber-200/80 bg-white/80 px-3 py-2 text-xs">
            <span aria-hidden="true" className={'h-2.5 w-2.5 shrink-0 rounded-full ' + (item.status === 'processing' ? 'motion-safe:animate-pulse bg-[#c74634]' : item.status === 'completed' ? 'bg-green-600' : item.status === 'error' ? 'bg-red-600' : item.status === 'skipped' ? 'bg-slate-400' : 'bg-amber-300')} />
            <span className="min-w-0 flex-1 break-words font-medium text-slate-800">{strategyLabel(item.strategyId, strategies.get(item.strategyId)?.label)}</span>
            <span className="shrink-0 text-slate-600">{progressLabel(item.status)}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}

function RefreshIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" className="h-4 w-4 fill-none stroke-current" strokeWidth="1.8">
      <path d="M20 11a8 8 0 0 0-14.9-4M4 7V3m0 4h4M4 13a8 8 0 0 0 14.9 4M20 17v4m0-4h-4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function unavailableReason(project: Project | undefined, strategy: StrategyProfile | undefined): string | null {
  if (!strategy) return 'estrategia no disponible';
  if (strategy.available === false) return strategy.unavailable_reason || 'proveedor no disponible';
  if (strategy.agentic && strategy.available !== true) return strategy.unavailable_reason || 'requiere un proveedor OpenAI disponible';
  if (!project) return 'seleccione un proyecto';
  if (!project.lexical_ready) return 'requiere índice léxico';
  const usesOpenAiDense = ['dense_openai', 'hybrid_rrf_openai', 'agentic_dense'].includes(strategy.id);
  if (usesOpenAiDense && !project.openai_dense_ready) return 'requiere índice Dense de OpenAI';
  if (strategy.requires_dense && !usesOpenAiDense && !project.dense_ready) return 'requiere índice denso';
  return null;
}

function AssistantEvidence({ response }: { response: ChatResponse }) {
  const metrics = response.metrics;
  return (
    <div className="mt-4 space-y-3">
      <div className="flex flex-wrap gap-2 text-xs">
        <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-700">total {formatMs(metrics.total_ms)}</span>
        <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-700">retrieval {formatMs(metrics.retrieval_ms)}</span>
        {metrics.rerank_ms > 0 ? <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-700">rerank {formatMs(metrics.rerank_ms)}</span> : null}
        <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-700">{metrics.input_tokens + metrics.output_tokens} tokens</span>
        <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-700">run {response.run_id}</span>
      </div>

      {response.citations.length ? (
        <details className="rounded-lg border border-slate-300 bg-slate-100 p-3">
          <summary className="font-semibold text-[#c74634]">Fuentes consultadas ({response.citations.length})</summary>
          <ol className="mt-3 space-y-3">
            {response.citations.map((citation, index) => (
              <li key={citation.doc_id + '-' + index} className="rounded-lg border border-slate-200 bg-white p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="font-semibold text-ink">{citation.title || citation.doc_id}</p>
                  <span className="font-mono text-[11px] text-slate-500">{citation.source_type || 'documento'}</span>
                </div>
                {citation.quote ? <blockquote className="mt-2 border-l-2 border-[#c74634] pl-3 text-sm leading-6 text-slate-700">{citation.quote}</blockquote> : null}
                {citation.path ? <p className="mt-2 break-all font-mono text-[11px] text-slate-500">{citation.path}</p> : null}
              </li>
            ))}
          </ol>
        </details>
      ) : null}

      {response.trace.length ? (
        <details className="rounded-lg border border-slate-200 bg-slate-50 p-3">
          <summary className="font-semibold text-slate-700">Traza técnica ({response.trace.length})</summary>
          <pre className="mt-3 max-h-64 overflow-auto whitespace-pre-wrap break-words font-mono text-xs text-slate-700">{JSON.stringify(response.trace, null, 2)}</pre>
        </details>
      ) : null}
    </div>
  );
}

export function ChatBubble({ item, strategyMap }: { item: Message; strategyMap: Map<string, StrategyProfile> }) {
  return (
    <article className={'flex ' + (item.role === 'user' ? 'justify-end' : 'justify-start')}>
      <div className={'min-w-0 max-w-4xl [overflow-wrap:anywhere] rounded-xl border p-4 shadow-sm ' + (item.role === 'user' ? 'border-primary bg-primary text-white' : 'border-line bg-white text-ink')}>
        {item.role === 'assistant' && item.strategyId ? <div className="mb-3 flex flex-wrap items-center gap-2"><StrategyBadge id={item.strategyId} strategies={strategyMap} /></div> : null}
        {item.role === 'assistant' ? (
          <div className="space-y-3 text-sm leading-7 [&_a]:font-semibold [&_a]:text-primary [&_a]:underline [&_blockquote]:border-l-4 [&_blockquote]:border-slate-200 [&_blockquote]:pl-4 [&_code]:rounded [&_code]:bg-slate-100 [&_code]:px-1 [&_code]:py-0.5 [&_code]:font-mono [&_code]:text-[0.8125rem] [&_h1]:text-xl [&_h1]:font-bold [&_h2]:text-lg [&_h2]:font-bold [&_h3]:font-semibold [&_ol]:list-decimal [&_ol]:space-y-1 [&_ol]:pl-6 [&_pre]:overflow-x-auto [&_pre]:rounded-lg [&_pre]:bg-slate-950 [&_pre]:p-3 [&_pre]:text-slate-100 [&_ul]:list-disc [&_ul]:space-y-1 [&_ul]:pl-6">
            <ReactMarkdown>{item.content}</ReactMarkdown>
          </div>
        ) : <p className="whitespace-pre-wrap text-sm leading-7">{item.content}</p>}
        {item.role === 'assistant' && item.response ? <AssistantEvidence response={item.response} /> : null}
      </div>
    </article>
  );
}

export function ChatPage() {
  const queryClient = useQueryClient();
  const [searchParams, setSearchParams] = useSearchParams();
  const activeConversationId = searchParams.has('new') ? null : searchParams.get('conversation_id');
  const projectsQuery = useQuery({ queryKey: ['projects'], queryFn: ragApi.listProjects });
  const strategiesQuery = useQuery({ queryKey: ['strategies'], queryFn: ragApi.listStrategies });
  const conversationQuery = useQuery({
    queryKey: ['conversation', activeConversationId],
    queryFn: () => ragApi.getConversation(activeConversationId!),
    enabled: Boolean(activeConversationId),
  });
  const [projectId, setProjectId] = useState('');
  const [strategyIds, setStrategyIds] = useState<string[]>(['hybrid_rrf']);
  const [question, setQuestion] = useState('');
  const [suggestedQuestions, setSuggestedQuestions] = useState<BenchmarkQuestion[]>([]);
  const [suggestionProjectId, setSuggestionProjectId] = useState('');
  const [pendingTurn, setPendingTurn] = useState<PendingTurn | null>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const strategyPickerRef = useRef<HTMLDetailsElement>(null);

  useEffect(() => {
    const closeOutside = (event: PointerEvent) => {
      const picker = strategyPickerRef.current;
      if (picker?.open && event.target instanceof Node && !picker.contains(event.target)) picker.open = false;
    };
    document.addEventListener('pointerdown', closeOutside);
    return () => document.removeEventListener('pointerdown', closeOutside);
  }, []);

  const projects = projectsQuery.data ?? [];
  const strategies = strategiesQuery.data ?? [];
  const strategyMap = useMemo(() => new Map(strategies.map((strategy) => [strategy.id, strategy])), [strategies]);
  const strategySelectionLabel = strategyIds.length === 1
    ? strategyLabel(strategyIds[0], strategyMap.get(strategyIds[0])?.label)
    : strategyIds.length
      ? `${strategyIds.length} estrategias seleccionadas`
      : 'Seleccione estrategias';
  const messages = useMemo<Message[]>(() => (conversationQuery.data?.messages ?? []).map((message) => {
    const strategyIdForMessage = message.strategy_id ?? message.response?.strategy_id ?? '';
    if (message.role === 'assistant') {
      return {
        id: message.run_id ? 'response-' + message.run_id : 'history-' + message.id,
        role: 'assistant',
        content: message.content,
        strategyId: strategyIdForMessage,
        response: message.response,
      };
    }
    return {
      id: 'history-' + message.id,
      role: 'user',
      content: message.content,
      strategyId: strategyIdForMessage,
    };
  }), [conversationQuery.data?.messages]);
  const visibleMessages = useMemo<Message[]>(() => {
    if (!pendingTurn) return messages;
    const output = [...messages];
    const persistedMessageCount = conversationQuery.data?.messages.length ?? 0;
    if (persistedMessageCount <= pendingTurn.initialMessageCount) {
      output.push({
        id: 'pending-user',
        role: 'user',
        content: pendingTurn.question,
        strategyId: '',
      });
    }
    const persistedRuns = new Set(
      messages
        .filter((message): message is AssistantMessage => message.role === 'assistant')
        .map((message) => message.response?.run_id)
        .filter((runId): runId is string => Boolean(runId)),
    );
    pendingTurn.strategies.forEach((progress) => {
      if (!progress.response || persistedRuns.has(progress.response.run_id)) return;
      output.push({
        id: 'response-' + progress.response.run_id,
        role: 'assistant',
        content: progress.response.answer,
        strategyId: progress.strategyId,
        response: progress.response,
      });
    });
    return output;
  }, [conversationQuery.data?.messages.length, messages, pendingTurn]);
  const currentProject = projects.find((project) => project.id === projectId);
  const selectedStrategyUnavailable = strategyIds
    .map((strategyId) => unavailableReason(currentProject, strategyMap.get(strategyId)))
    .find((reason): reason is string => Boolean(reason)) ?? null;
  const isNewChat = !activeConversationId && visibleMessages.length === 0;
  const suggestedQuestionsQuery = useQuery({
    queryKey: ['benchmark-questions', projectId],
    queryFn: () => ragApi.listBenchmarkQuestions(projectId),
    enabled: Boolean(isNewChat && currentProject?.lexical_ready && currentProject.benchmark_status !== 'exploratory'),
  });

  useEffect(() => {
    if (conversationQuery.data) {
      setProjectId(conversationQuery.data.project_id);
    } else if (!activeConversationId && !projectId && projects.length) {
      setProjectId((projects.find((project) => project.lexical_ready) ?? projects[0]).id);
    }
  }, [activeConversationId, conversationQuery.data, projectId, projects]);

  useEffect(() => {
    if (!projectId || suggestionProjectId === projectId || !suggestedQuestionsQuery.data) return;
    setSuggestedQuestions(suggestedQuestionsQuery.data);
    setSuggestionProjectId(projectId);
  }, [projectId, suggestedQuestionsQuery.data, suggestionProjectId]);

  useEffect(() => {
    const available = strategies.filter((strategy) => !unavailableReason(currentProject, strategy));
    const nextStrategyIds = strategyIds.filter((strategyId) => available.some((strategy) => strategy.id === strategyId));
    if (!nextStrategyIds.length && available.length) nextStrategyIds.push(available[0].id);
    if (nextStrategyIds.length !== strategyIds.length || nextStrategyIds.some((strategyId, index) => strategyId !== strategyIds[index])) {
      setStrategyIds(nextStrategyIds);
    }
  }, [currentProject, strategies, strategyIds]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView?.({ behavior: 'smooth', block: 'nearest' });
  }, [pendingTurn, visibleMessages.length]);

  useEffect(() => {
    setPendingTurn((current) => current?.conversationId && current.conversationId !== activeConversationId
      ? null
      : current);
  }, [activeConversationId]);

  useEffect(() => {
    const input = composerRef.current;
    if (!input) return;
    input.style.height = 'auto';
    input.style.height = Math.max(32, Math.min(input.scrollHeight, 224)) + 'px';
  }, [question]);

  const handleComparisonEvent = (event: ChatComparisonEvent) => {
    if (event.type === 'started') {
      setSearchParams({ conversation_id: event.conversation_id }, { replace: true });
      void queryClient.invalidateQueries({ queryKey: ['conversations'] });
      void queryClient.invalidateQueries({ queryKey: ['conversation', event.conversation_id] });
    }
    if (event.type === 'strategy_completed') {
      void queryClient.invalidateQueries({ queryKey: ['conversations'] });
      void queryClient.invalidateQueries({ queryKey: ['conversation', event.conversation_id] });
    }
    setPendingTurn((current) => {
      if (!current) return current;
      const strategies = current.strategies.map((item) => {
        if (event.type === 'completed' && event.success === false && item.status === 'pending') {
          return { ...item, status: 'skipped' as const };
        }
        if (!event.strategy_id || item.strategyId !== event.strategy_id) return item;
        if (event.type === 'strategy_started') return { ...item, status: 'processing' as const };
        if (event.type === 'strategy_completed') {
          return { ...item, status: 'completed' as const, response: event.response };
        }
        if (event.type === 'strategy_failed') {
          return { ...item, status: 'error' as const, error: event.error };
        }
        return item;
      });
      return { ...current, conversationId: event.conversation_id, strategies };
    });
  };

  const send = useMutation<ChatResponse | ChatComparisonResponse, Error, ChatMutationVariables>({
    mutationFn: ({
      targetProjectId,
      targetStrategyIds,
      text,
      conversationId,
    }: ChatMutationVariables) => targetStrategyIds.length === 1
      ? ragApi.chat(targetProjectId, {
        question: text,
        strategy_id: targetStrategyIds[0],
        allow_external_processing: true,
        conversation_id: conversationId ?? undefined,
        top_k: 10,
      })
      : ragApi.compareChatStream(targetProjectId, {
        question: text,
        strategy_ids: targetStrategyIds,
        allow_external_processing: true,
        conversation_id: conversationId ?? undefined,
        top_k: 10,
      }, handleComparisonEvent),
    onSuccess: async (response) => {
      if ('strategy_id' in response) {
        setPendingTurn((current) => current ? {
          ...current,
          conversationId: response.conversation_id,
          strategies: current.strategies.map((item) => item.strategyId === response.strategy_id
            ? { ...item, status: 'completed', response }
            : item),
        } : current);
      }
      setSearchParams({ conversation_id: response.conversation_id }, { replace: true });
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ['conversations'] }),
        queryClient.invalidateQueries({ queryKey: ['conversation', response.conversation_id] }),
      ]);
    },
    onError: (error) => {
      setPendingTurn((current) => current ? {
        ...current,
        strategies: current.strategies.map((item) => item.status === 'processing'
          ? { ...item, status: 'error', error: error.message }
          : item.status === 'pending'
            ? { ...item, status: 'skipped' }
            : item),
      } : current);
    },
  });

  const replaceSuggestedQuestion = useMutation({
    mutationFn: ({ index, targetProjectId, excludedQueryIds }: { index: number; targetProjectId: string; excludedQueryIds: string[] }) =>
      ragApi.listBenchmarkQuestions(targetProjectId, 1, excludedQueryIds),
    onSuccess: (questions, { index, targetProjectId }) => {
      if (targetProjectId !== projectId || !questions[0]) return;
      setSuggestedQuestions((current) => current.map((question, questionIndex) => questionIndex === index ? questions[0] : question));
    },
  });

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const text = question.trim();
    if (!text || !projectId || !strategyIds.length || send.isPending || selectedStrategyUnavailable || (activeConversationId && !conversationQuery.data)) return;
    setPendingTurn({
      question: text,
      conversationId: activeConversationId,
      initialMessageCount: conversationQuery.data?.messages.length ?? 0,
      strategies: strategyIds.map((strategyId, index) => ({
        strategyId,
        status: index === 0 ? 'processing' : 'pending',
      })),
    });
    setQuestion('');
    send.mutate({
      targetProjectId: projectId,
      targetStrategyIds: strategyIds,
      text,
      conversationId: activeConversationId,
    });
  };

  const toggleStrategy = (strategyId: string) => {
    setStrategyIds((current) => current.includes(strategyId)
      ? current.filter((selectedStrategyId) => selectedStrategyId !== strategyId)
      : [...current, strategyId]);
  };

  return (
    <section className="chat-panel-surface flex h-full flex-col overflow-hidden" aria-label="Chat RAG">
      {projects.length ? (
        <div className="flex shrink-0 flex-col gap-3 border-b border-white/10 bg-[#191614] p-3 lg:flex-row lg:items-end">
          <label className="min-w-0 lg:w-80">
            <span className="sr-only">Proyecto</span>
            <select
              aria-label="Proyecto del chat"
              className="chat-header-select field border-white/15 bg-white/5 py-2 text-sm text-white"
              value={projectId}
              onChange={(event) => {
                setProjectId(event.target.value);
                if (activeConversationId) setSearchParams({ new: '1' }, { replace: true });
              }}
            >
              <option value="">Seleccione un proyecto</option>
              {projects.map((project: Project) => <option key={project.id} value={project.id}>{project.name}{project.dense_ready && project.openai_dense_ready ? ' · léxico + Dense + Dense API' : project.openai_dense_ready ? ' · léxico + Dense API' : project.dense_ready ? ' · léxico + denso' : project.lexical_ready ? ' · solo léxico' : ' · sin índice'}</option>)}
            </select>
          </label>
          <details
            ref={strategyPickerRef}
            className="chat-strategy-picker relative min-w-0 flex-1"
            onKeyDown={(event) => {
              if (event.key !== 'Escape' || !event.currentTarget.open) return;
              event.preventDefault();
              event.currentTarget.open = false;
              event.currentTarget.querySelector('summary')?.focus();
            }}
          >
            <summary aria-label="Selector de estrategias" className="flex min-h-10 cursor-pointer list-none items-center justify-between gap-3 rounded-md border border-white/15 bg-white/5 px-3 py-2 text-sm text-white transition-colors hover:bg-white/10 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white [&::-webkit-details-marker]:hidden">
              <span className="truncate">{strategySelectionLabel}</span>
              <svg aria-hidden="true" viewBox="0 0 24 24" className="h-4 w-4 shrink-0 fill-none stroke-current" strokeWidth="2"><path d="m7 10 5 5 5-5" strokeLinecap="round" strokeLinejoin="round" /></svg>
            </summary>
            <fieldset className="chat-strategy-options absolute left-0 top-full z-20 mt-2 max-h-[50vh] w-full min-w-0 overflow-y-auto rounded-xl border border-white/15 bg-[#211c19] p-3 shadow-xl" aria-label="Estrategias para comparar">
              <legend className="sr-only">Estrategias para comparar</legend>
              <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
              {strategies.map((strategy) => {
                const reason = unavailableReason(currentProject, strategy);
                const checked = strategyIds.includes(strategy.id);
                return (
                  <label
                    key={strategy.id}
                    title={reason ?? strategyLabel(strategy.id, strategy.label)}
                    className={'flex min-h-9 items-center gap-2 rounded-md border px-2 py-1 text-xs font-medium transition-colors ' + (reason ? 'cursor-not-allowed border-white/10 text-white/35' : checked ? 'cursor-pointer border-[#c74634] bg-[#c74634]/20 text-white' : 'cursor-pointer border-white/15 bg-white/5 text-white/80 hover:bg-white/10')}
                  >
                    <input
                      type="checkbox"
                      className="h-4 w-4 accent-[#c74634]"
                      checked={checked}
                      disabled={Boolean(reason)}
                      onChange={() => toggleStrategy(strategy.id)}
                    />
                    <span className="min-w-0 truncate">{strategyLabel(strategy.id, strategy.label)}</span>
                    {reason ? <span className="sr-only">: {reason}</span> : null}
                  </label>
                );
              })}
              </div>
            </fieldset>
          </details>
        </div>
      ) : null}

      {!projectsQuery.isPending && projects.length === 0 ? (
        <p role="alert" className="m-0 w-full rounded-none bg-[#c74634]/95 px-4 py-2 text-center text-sm font-semibold text-white">Importe un corpus en Home para comenzar a conversar.</p>
      ) : currentProject && (!currentProject.lexical_ready || !strategyIds.length || selectedStrategyUnavailable) ? (
        <div role="status" className="chat-status flex shrink-0 flex-wrap items-baseline gap-x-3 gap-y-1 border-b border-white/10 px-4 py-3 text-sm text-white/85">
          {!currentProject.lexical_ready ? (
            <>
              <span><strong className="font-semibold text-amber-200">Falta el índice del corpus.</strong> Prepárelo en Home para enviar preguntas.</span>
              <Link to="/home#calibration" className="font-medium text-amber-200 underline underline-offset-4 hover:text-white">Ir a calibración</Link>
            </>
          ) : !strategyIds.length ? 'Seleccione al menos una estrategia para comparar.' : `Una estrategia seleccionada ${selectedStrategyUnavailable}.`}
        </div>
      ) : null}

      <div className={'min-h-0 flex-1 overflow-y-auto ' + (isNewChat ? 'chat-start-surface flex items-center justify-center px-6' : 'space-y-5 bg-[#f7f3ef] p-4 sm:p-6')} aria-live="polite">
        {activeConversationId && conversationQuery.isPending && !pendingTurn ? (
          <div role="status" className="grid min-h-[24rem] place-items-center text-sm font-medium text-slate-600">Cargando conversación…</div>
        ) : conversationQuery.error && !pendingTurn ? (
          <div role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{errorMessage(conversationQuery.error)}</div>
        ) : isNewChat ? (
          <div className="flex w-full max-w-3xl flex-col items-center gap-6 text-center">
            <h1 className="text-4xl font-semibold tracking-tight text-white sm:text-5xl">RAG Optimizer</h1>
            {currentProject?.lexical_ready ? (
              <section className="w-full">
                {suggestedQuestionsQuery.isPending ? (
                  <p role="status" className="text-sm text-white/70">Cargando preguntas de prueba…</p>
                ) : suggestedQuestions.length ? (
                  <div className="grid w-full gap-2 sm:grid-cols-3" aria-label="Preguntas sugeridas del corpus">
                    {suggestedQuestions.map((suggestion, index) => (
                      <div key={suggestion.query_id} className="relative h-20">
                        <button
                          type="button"
                          title={suggestion.text}
                          className="flex h-full w-full items-center rounded-lg border border-white/20 bg-black/20 px-3 py-2 pr-10 text-left text-sm leading-5 text-white shadow-sm transition hover:-translate-y-0.5 hover:border-[#c74634] hover:bg-white/10 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
                          onClick={() => setQuestion(suggestion.text)}
                        >
                          <span className="line-clamp-3">{suggestion.text}</span>
                        </button>
                        <button
                          type="button"
                          aria-label={`Cambiar pregunta sugerida ${index + 1}`}
                          title="Cambiar pregunta"
                          className="absolute bottom-2 right-2 grid h-7 w-7 place-items-center rounded-md text-white/75 transition hover:bg-white/15 hover:text-white focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white disabled:cursor-not-allowed disabled:opacity-40"
                          disabled={replaceSuggestedQuestion.isPending}
                          onClick={(event) => {
                            event.stopPropagation();
                            replaceSuggestedQuestion.mutate({
                              index,
                              targetProjectId: projectId,
                              excludedQueryIds: suggestedQuestions.map((question) => question.query_id),
                            });
                          }}
                        >
                          <RefreshIcon />
                        </button>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="mt-3 text-sm text-white/70">No hay preguntas de prueba disponibles para este corpus.</p>
                )}
              </section>
            ) : null}
            <form onSubmit={submit} className="w-full">
              {send.error ? <p role="alert" className="mb-3 rounded-lg bg-red-50 p-3 text-left text-sm text-red-700">{errorMessage(send.error)}</p> : null}
              <div className="flex items-center gap-2 rounded-2xl bg-white px-3 py-2 shadow-[0_14px_34px_rgba(49,45,42,0.18)]">
                <textarea
                  ref={composerRef}
                  aria-label="Pregunta"
                  rows={1}
                  className="chat-composer-input max-h-56 min-h-8 min-w-0 flex-1 resize-none border-0 bg-transparent py-1 text-left text-sm leading-6 text-slate-900 outline-none placeholder:text-slate-500"
                  value={question}
                  disabled={send.isPending}
                  onChange={(event) => setQuestion(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                      event.preventDefault();
                      event.currentTarget.form?.requestSubmit();
                    }
                  }}
                  placeholder="¿Qué documentos respaldan esta respuesta?"
                />
                <button type="submit" aria-label="Enviar pregunta" title="Enviar" className="grid h-11 w-11 shrink-0 place-items-center rounded-full bg-[#c74634] text-white shadow-sm transition-colors duration-200 hover:bg-[#b63d2e] disabled:cursor-not-allowed disabled:opacity-40" disabled={!question.trim() || !strategyIds.length || send.isPending || Boolean(selectedStrategyUnavailable)}>
                  {send.isPending ? <span aria-hidden="true" className="h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent" /> : <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="1.8"><path d="m21 3-8.2 18-2.4-7.4L3 11.2z" strokeLinecap="round" strokeLinejoin="round" /><path d="M10.4 13.6 21 3" strokeLinecap="round" /></svg>}
                </button>
              </div>
            </form>
          </div>
        ) : visibleMessages.map((item) => (
          <ChatBubble key={item.id} item={item} strategyMap={strategyMap} />
        ))}
        {pendingTurn && !isNewChat ? <StrategyProgressPanel turn={pendingTurn} strategies={strategyMap} /> : null}
        <div ref={messagesEndRef} />
      </div>

      {!isNewChat ? <form onSubmit={submit} className="chat-composer-footer shrink-0 p-3 sm:p-4">
        {send.error ? <p role="alert" className="mb-3 rounded-lg bg-red-50 p-3 text-sm text-red-700">{errorMessage(send.error)}</p> : null}
        <div className="flex items-center gap-2 rounded-2xl bg-white px-3 py-2 shadow-sm">
          <textarea
            ref={composerRef}
            aria-label="Pregunta"
            rows={1}
            className="chat-composer-input max-h-56 min-h-8 min-w-0 flex-1 resize-none overflow-y-auto border-0 bg-transparent py-1 text-sm leading-6 text-slate-900 outline-none placeholder:text-slate-500"
            value={question}
            disabled={send.isPending}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
            placeholder="¿Qué documentos respaldan esta respuesta?"
          />
          <button
            type="submit"
            aria-label="Enviar pregunta"
            title="Enviar"
            className="grid h-11 w-11 shrink-0 place-items-center rounded-full bg-[#c74634] text-white shadow-sm transition-colors duration-200 hover:bg-[#b63d2e] disabled:cursor-not-allowed disabled:opacity-40"
            disabled={!question.trim() || !strategyIds.length || send.isPending || Boolean(selectedStrategyUnavailable) || Boolean(activeConversationId && !conversationQuery.data)}
          >
            {send.isPending ? (
              <span aria-hidden="true" className="h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent" />
            ) : (
              <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="1.8"><path d="m21 3-8.2 18-2.4-7.4L3 11.2z" strokeLinecap="round" strokeLinejoin="round" /><path d="M10.4 13.6 21 3" strokeLinecap="round" /></svg>
            )}
          </button>
          </div>
      </form> : null}
    </section>
  );
}
