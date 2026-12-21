import { useEffect, useMemo, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useLocation } from 'react-router-dom';

import { ragApi } from '../api';
import { AgenticCalibrationAnalyticsPanel } from '../components/AgenticCalibrationAnalyticsPanel';
import { CorpusImportForm } from '../components/CorpusImportForm';
import { Modal } from '../components/Modal';
import { ParquetLineageFlow, RagArchitectureFlow } from '../components/RagArchitectureFlow';
import { Toast, useToast } from '../components/Toast';
import { strategyExplanation, strategyLabel } from '../ragPipelines';
import type { CalibrationRequest, Project } from '../types';
import { CalibrationWorkbench } from './CalibrationPage';

function manifestCount(project: Project, aliases: string[]) {
  return aliases.map((alias) => project.manifest_counts?.[alias]).find((count): count is number => typeof count === 'number') ?? 0;
}

export function HomePage() {
  const queryClient = useQueryClient();
  const { hash, key: navigationKey } = useLocation();
  const projectsQuery = useQuery({ queryKey: ['projects'], queryFn: ragApi.listProjects });
  const strategiesQuery = useQuery({ queryKey: ['strategies'], queryFn: ragApi.listStrategies });
  const projects = projectsQuery.data ?? [];
  const strategies = strategiesQuery.data ?? [];
  const [corpusId, setCorpusId] = useState('');
  const [strategyId, setStrategyId] = useState('');
  const [appliedCalibration, setAppliedCalibration] = useState<{ projectId: string; calibration: CalibrationRequest; revision: number } | null>(null);
  const [completedExperimentId, setCompletedExperimentId] = useState<string | null>(null);
  const [projectToDelete, setProjectToDelete] = useState<Project | null>(null);
  const [deletionPhase, setDeletionPhase] = useState<'deleting' | 'cancelling'>('deleting');
  const { toast, showToast, dismissToast } = useToast();
  const deleteProject = useMutation({
    mutationFn: async (projectId: string) => {
      let result = await ragApi.deleteProject(projectId, true);
      while (result.status === 'cancellation_requested') {
        setDeletionPhase('cancelling');
        await new Promise<void>((resolve) => window.setTimeout(resolve, 500));
        result = await ragApi.deleteProject(projectId, true);
      }
      return result;
    },
    onMutate: () => setDeletionPhase('deleting'),
    onSuccess: (_result, projectId) => {
      setProjectToDelete(null);
      setCorpusId((current) => current === projectId ? '' : current);
      queryClient.setQueryData<Project[]>(['projects'], (current = []) => current.filter((project) => project.id !== projectId));
      void queryClient.invalidateQueries({ queryKey: ['projects'] });
      void queryClient.invalidateQueries({ queryKey: ['conversations'] });
      showToast({ tone: 'success', message: 'Corpus eliminado correctamente.' });
    },
    onError: () => showToast({ tone: 'error', message: 'No se pudo eliminar el corpus.' }),
    onSettled: () => setDeletionPhase('deleting'),
  });
  const strategyMap = useMemo(
    () => new Map(strategies.map((strategy) => [strategy.id, strategy])),
    [strategies],
  );
  const selectedCorpus = projects.find((project) => project.id === corpusId) ?? projects[0];
  const selectedStrategy = strategyMap.get(strategyId);
  const totalDocuments = projects.reduce((total, project) => total + Number(project.manifest_counts?.documents ?? 0), 0);
  const totalCharacters = projects.reduce((total, project) => total + Number(project.character_count ?? 0), 0);
  useEffect(() => {
    if (!corpusId && projects[0]) setCorpusId(projects[0].id);
  }, [corpusId, projects]);
  useEffect(() => {
    if (!strategyId && strategies[0]) setStrategyId(strategies[0].id);
  }, [strategies, strategyId]);
  useEffect(() => {
    const targetId = hash.slice(1);
    if (targetId !== 'corpus-import' && targetId !== 'calibration' && targetId !== 'agentic-analytics') return;

    const scrollToTarget = () => {
      const target = document.getElementById(targetId);
      target?.scrollIntoView({ block: 'start' });
      return Boolean(target);
    };
    if (scrollToTarget()) return;

    // Calibration and reports can mount after their data arrives.
    const observer = new MutationObserver(() => {
      if (scrollToTarget()) observer.disconnect();
    });
    observer.observe(document.getElementById('main-content') ?? document.body, { childList: true, subtree: true });
    return () => observer.disconnect();
  }, [hash, navigationKey]);

  return (
    <div className="space-y-8">
      {toast ? <Toast toast={toast} onDismiss={dismissToast} /> : null}
      <section className="home-hero overflow-hidden rounded-2xl px-6 py-8 text-white sm:px-9 sm:py-10">
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.18em] text-[#f1b8af]">RAG Optimizer</p>
        <h1 className="mt-3 text-3xl font-bold tracking-tight sm:text-4xl">RAG Optimizer: Marco De Evaluación Para Identificar La Estrategia RAG Más Efectiva</h1>
        <p className="mt-4 text-sm leading-7 text-white/75 sm:text-base">
          Importe un corpus, inspeccione sus relaciones, compare estrategias y calibre la misma evidencia con requisitos explícitos.
        </p>
      </section>

      <section className="panel p-5 sm:p-6" aria-labelledby="corpus-title">
        <p className="eyebrow">Corpus</p>
        <h2 id="corpus-title" className="mt-1 text-2xl font-bold text-ink">Importar Y Navegar El Corpus</h2>
        <p className="mt-2 text-sm leading-6 text-slate-600">
          Un benchmark separa consultas, juicios y documentos para comparar todas las estrategias sobre la misma evidencia.
        </p>
        <div id="corpus-import" className="mt-5">
          <CorpusImportForm onNotice={showToast} />
        </div>
        {selectedCorpus ? (
          <details id="corpus-browser" className="mt-5 scroll-mt-6 rounded-xl border border-line bg-slate-50/50 p-4" open>
            <summary className="min-h-11 list-none rounded-lg font-semibold text-ink">Navegador De Corpus</summary>
            <p className="mt-2 w-full text-sm leading-6 text-slate-600">
              <span className="font-mono font-semibold text-ink">queries.parquet</span> identifica las preguntas que se envían a cada estrategia;
              <span className="font-mono font-semibold text-ink"> qrels.parquet</span> enlaza cada pregunta con los documentos relevantes y su juicio;
              y <span className="font-mono font-semibold text-ink"> corpus.parquet</span> contiene los documentos recuperables. Esta estructura separa
              consulta, relevancia y evidencia para depurar filtros, validar relaciones y comparar estrategias reproduciblemente sobre el mismo conjunto.
            </p>
            <div className="mt-4 flex w-full items-end gap-2 md:w-1/2">
              <label className="min-w-0 flex-1">
                <span className="field-label">Corpus</span>
                <select className="field" value={selectedCorpus.id} onChange={(event) => setCorpusId(event.target.value)}>
                  {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
                </select>
              </label>
              <button
                type="button"
                className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-lg border border-red-300 bg-white text-red-700 transition-colors hover:border-red-700 hover:bg-red-50 disabled:cursor-not-allowed disabled:opacity-50"
                onClick={() => { deleteProject.reset(); setProjectToDelete(selectedCorpus); }}
                disabled={deleteProject.isPending}
                aria-label={`Eliminar ${selectedCorpus.name}`}
                title="Eliminar corpus seleccionado"
              >
                <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="1.8"><path d="M5 7h14m-9 4v6m4-6v6M9 7l.7-3h4.6l.7 3m-8.2 0 .7 13h9.2l.7-13" strokeLinecap="round" strokeLinejoin="round" /></svg>
              </button>
            </div>
            <dl role="group" aria-label="Resumen de corpus" className="mb-4 mt-3 flex flex-wrap gap-2 text-xs">
              <div className="inline-flex items-center gap-1.5 rounded-md border border-line bg-white px-2 py-1 text-slate-700"><dt className="font-semibold text-ink">Corpus</dt><dd className="font-mono">{projects.length.toLocaleString('es-ES')}</dd></div>
              <div className="inline-flex items-center gap-1.5 rounded-md border border-line bg-white px-2 py-1 text-slate-700"><dt className="font-semibold text-ink">Documentos</dt><dd className="font-mono">{manifestCount(selectedCorpus, ['corpus', 'documents', 'document_count']).toLocaleString('es-ES')}</dd></div>
              <div className="inline-flex items-center gap-1.5 rounded-md border border-line bg-white px-2 py-1 text-slate-700"><dt className="font-semibold text-ink">Preguntas</dt><dd className="font-mono">{manifestCount(selectedCorpus, ['queries', 'query_count']).toLocaleString('es-ES')}</dd></div>
              <div className="inline-flex items-center gap-1.5 rounded-md border border-line bg-white px-2 py-1 text-slate-700"><dt className="font-semibold text-ink">Juicios</dt><dd className="font-mono">{manifestCount(selectedCorpus, ['qrels', 'qrel_count']).toLocaleString('es-ES')}</dd></div>
              <div className="inline-flex items-center gap-1.5 rounded-md border border-line bg-white px-2 py-1 text-slate-700"><dt className="font-semibold text-ink">Documentos</dt><dd className="font-mono">{totalDocuments.toLocaleString('es-ES')}</dd></div>
              <div className="inline-flex items-center gap-1.5 rounded-md border border-line bg-white px-2 py-1 text-slate-700"><dt className="font-semibold text-ink">Caracteres</dt><dd className="font-mono">{totalCharacters.toLocaleString('es-ES')}</dd></div>
            </dl>
            {deleteProject.error ? <p role="alert" className="mt-4 rounded-lg bg-red-50 p-3 text-sm text-red-700">{deleteProject.error instanceof Error ? deleteProject.error.message : 'No se pudo eliminar el corpus.'}</p> : null}
            {selectedCorpus.source_kind === 'markdown' ? (
              <p className="mt-4 rounded-lg border border-line bg-white p-4 text-sm text-slate-600">
                El corpus Markdown está en modo {selectedCorpus.benchmark_status === 'exploratory' ? 'exploratorio' : 'listo'}.
              </p>
            ) : (
              <ParquetLineageFlow project={selectedCorpus} />
            )}
          </details>
        ) : null}
      </section>

      <Modal
        open={Boolean(projectToDelete)}
        onClose={() => { if (!deleteProject.isPending) setProjectToDelete(null); }}
        title="Eliminar corpus"
        description="Esta acción elimina los datos locales del corpus."
        footer={<div className="flex w-full flex-col-reverse gap-3 sm:flex-row sm:justify-end"><button type="button" className="btn-quiet" onClick={() => setProjectToDelete(null)} disabled={deleteProject.isPending}>Cancelar</button><button type="button" className="inline-flex min-h-11 items-center justify-center rounded-lg bg-red-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-red-800 disabled:opacity-50" onClick={() => projectToDelete && deleteProject.mutate(projectToDelete.id)} disabled={deleteProject.isPending}>{deleteProject.isPending ? deletionPhase === 'cancelling' ? 'Cancelando ejecución…' : 'Eliminando…' : 'Aceptar'}</button></div>}
      >
        {projectToDelete ? <div className="space-y-3 text-sm leading-6 text-slate-700"><p>Se eliminarán el corpus <strong>{projectToDelete.name}</strong>, sus índices, calibraciones e historial de chat. Si fue importado por esta aplicación, también se eliminará su bundle local.</p>{deleteProject.isPending ? <p role="status" className="font-semibold text-slate-700">{deletionPhase === 'cancelling' ? 'Esperando la cancelación de la ejecución activa…' : 'Eliminando el corpus…'}</p> : null}</div> : null}
      </Modal>

      <section className="panel p-5 sm:p-6" aria-labelledby="strategies-title">
        <p className="eyebrow">RAG Strategies</p>
        <h2 id="strategies-title" className="mt-1 text-2xl font-bold text-ink">Comparar Estrategias RAG</h2>
        <div className="mt-4 grid gap-2 sm:grid-cols-2 xl:grid-cols-3" role="tablist" aria-label="Arquitecturas RAG">
          {strategies.map((strategy) => (
            <button
              key={strategy.id}
              type="button"
              role="tab"
              aria-selected={strategy.id === strategyId}
              className={'flex min-h-14 items-center justify-between gap-3 rounded-lg border px-3 py-2 text-left text-sm font-semibold ' + (
                strategy.id === strategyId
                  ? 'border-amber-400 bg-amber-50 text-amber-950'
                  : 'border-line bg-slate-100 text-ink hover:border-slate-400'
              )}
              onClick={() => setStrategyId(strategy.id)}
            >
              <span>{strategyLabel(strategy.id, strategy.label)}</span>
              <span className={'rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold ' + (strategy.remote_context ? 'border-emerald-300 bg-emerald-100 text-emerald-800' : 'border-blue-300 bg-blue-100 text-blue-800')}>{strategy.remote_context ? 'API' : 'CPU'}</span>
            </button>
          ))}
        </div>
        {selectedStrategy ? (
          <div className="mt-5 rounded-xl border border-line bg-slate-50/50 p-4">
            <h3 className="font-bold text-ink">{strategyLabel(selectedStrategy.id, selectedStrategy.label)}</h3>
            <p className="mt-1 text-sm leading-6 text-slate-600">{strategyExplanation(selectedStrategy.id, selectedStrategy.description)}</p>
            <div className="mt-4">
              <RagArchitectureFlow strategyId={selectedStrategy.id} />
            </div>
          </div>
        ) : null}
      </section>

      {selectedCorpus ? <div id="calibration">
        <CalibrationWorkbench
          corpusId={selectedCorpus.id}
          onCorpusChange={setCorpusId}
          appliedCalibration={appliedCalibration}
          onExperimentCompleted={setCompletedExperimentId}
        />
      </div> : null}

      <AgenticCalibrationAnalyticsPanel
        preferredExperimentId={completedExperimentId}
        onRecommendationsApplied={(projectId, calibration) => setAppliedCalibration({ projectId, calibration, revision: Date.now() })}
      />
    </div>
  );
}
