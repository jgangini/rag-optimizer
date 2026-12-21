import { useEffect, useRef, useState, type FormEvent } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { ragApi } from '../api';
import type { ToastNotice } from './Toast';

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'No se pudo importar el corpus.';
}

function isTerminalJob(status: string | undefined): boolean {
  return status === 'completed' || status === 'failed' || status === 'cancelled';
}

function indexStageLabel(stageId: string | null | undefined): string {
  return {
    lexical: 'Creando índice léxico',
    dense: 'Creando índice denso local',
    dense_openai: 'Creando índice denso de OpenAI',
  }[stageId ?? ''] ?? 'Preparando índices';
}

export function CorpusImportForm({ onNotice }: { onNotice?: (notice: ToastNotice) => void } = {}) {
  const queryClient = useQueryClient();
  const [importKind, setImportKind] = useState<'parquet' | 'markdown'>('parquet');
  const [name, setName] = useState('');
  const [archive, setArchive] = useState<File | null>(null);
  const [indexJobId, setIndexJobId] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const terminalNoticeJob = useRef<string | null>(null);

  const importProject = useMutation({
    mutationFn: () => importKind === 'markdown'
      ? ragApi.importNotes(name.trim(), archive!)
      : ragApi.importProject(name.trim(), archive!),
    onSuccess: ({ job_id }) => {
      setIndexJobId(job_id);
      void queryClient.invalidateQueries({ queryKey: ['projects'] });
    },
    onError: () => onNotice?.({ tone: 'error', message: 'No se pudo importar el corpus. Revise el detalle mostrado en el formulario.' }),
  });
  const indexJob = useQuery({
    queryKey: ['jobs', indexJobId],
    queryFn: () => ragApi.getJob(indexJobId!),
    enabled: Boolean(indexJobId),
    refetchInterval: (query) => isTerminalJob(query.state.data?.status) ? false : 1_500,
  });
  const isImporting = importProject.isPending || Boolean(indexJobId && !isTerminalJob(indexJob.data?.status));
  const progress = indexJob.data?.progress;
  const loadingStageLabel = importProject.isPending
    ? 'Cargando el archivo…'
    : indexJob.data?.status === 'pending'
      ? 'Preparando la indexación…'
      : indexStageLabel(progress?.stage_id);
  const totalSteps = progress?.total_steps ?? 0;
  const completedSteps = Math.min(progress?.completed_steps ?? 0, totalSteps);
  const indexPercentage = totalSteps > 0
    ? Math.min(indexJob.data?.status === 'completed' ? 100 : 99, Math.round((completedSteps / totalSteps) * 100))
    : null;

  useEffect(() => {
    const status = indexJob.data?.status;
    if (!indexJobId || !isTerminalJob(status) || terminalNoticeJob.current === indexJobId) return;
    terminalNoticeJob.current = indexJobId;
    if (status !== 'completed') {
      onNotice?.({
        tone: 'error',
        message: status === 'cancelled'
          ? 'Importación cancelada: no se generaron todos los índices.'
          : 'Importación fallida: revise el detalle mostrado en el formulario.',
      });
      return;
    }
    onNotice?.({ tone: 'success', message: 'Importación completada: corpus e índices listos.' });
    setName('');
    setArchive(null);
    setIndexJobId(null);
    void queryClient.invalidateQueries({ queryKey: ['projects'] }).then(() => {
      const browser = document.getElementById('corpus-browser');
      if (!browser || typeof browser.scrollIntoView !== 'function') return;
      const reducedMotion = typeof window.matchMedia === 'function'
        && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      browser.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'start' });
    });
  }, [indexJob.data?.status, indexJobId, onNotice, queryClient]);

  const chooseFile = (file: File | undefined) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.zip')) {
      setArchive(null);
      return;
    }
    setArchive(file);
    if (!name.trim()) setName(file.name.replace(/\.zip$/i, '').replace(/[-_]+/g, ' '));
  };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (isImporting || !name.trim() || !archive) return;
    terminalNoticeJob.current = null;
    setIndexJobId(null);
    importProject.reset();
    importProject.mutate();
  };

  return (
    <section className="relative rounded-xl border border-line bg-slate-50/50 p-4" aria-labelledby="corpus-import-title" aria-busy={isImporting}>
      <h3 id="corpus-import-title" className="font-bold text-ink">Importar Corpus</h3>
      <p className="mt-1 text-sm leading-6 text-slate-600">
        {importKind === 'markdown'
          ? 'Los archivos Markdown quedan disponibles para exploración agéntica y se normalizan sin convertir Parquet a Markdown.'
          : 'El bundle Parquet crea un benchmark reproducible para comparar las estrategias con las mismas preguntas, documentos y criterios de relevancia.'}
      </p>
      <form id="corpus-import-form" onSubmit={submit} className="mt-4">
        <fieldset disabled={isImporting} className={'space-y-5' + (isImporting ? ' opacity-50' : '')}>
        <div className="grid gap-4 md:grid-cols-2">
          <label>
            <span className="field-label">Nombre del corpus</span>
            <input aria-label="Nombre del corpus" className="field" value={name} onChange={(event) => setName(event.target.value)} placeholder="Nombre descriptivo del corpus" required />
          </label>
          <label>
            <span className="field-label">Tipo de Fuente</span>
            <select aria-label="Tipo de Fuente" className="field" value={importKind} onChange={(event) => { setImportKind(event.target.value as 'parquet' | 'markdown'); setArchive(null); }}>
              <option value="parquet">Bundle Parquet</option>
              <option value="markdown">Colección Markdown</option>
            </select>
          </label>
        </div>
        <section className="rounded-xl border border-line bg-slate-50 p-4">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <p className="field-label">{importKind === 'markdown' ? 'ZIP de notas' : 'ZIP del benchmark'}</p>
              <p className="text-sm text-slate-600">{archive?.name ?? (importKind === 'markdown' ? 'Seleccione un ZIP que contenga notes/.' : 'Seleccione el ZIP del corpus para importarlo.')}</p>
            </div>
            <input ref={inputRef} aria-label="Archivo ZIP" aria-describedby="corpus-archive-help" className="sr-only" type="file" accept=".zip,application/zip" onChange={(event) => chooseFile(event.target.files?.[0])} />
            <button type="button" className="btn-secondary" onClick={() => inputRef.current?.click()}>{archive ? 'Cambiar ZIP' : 'Seleccionar ZIP'}</button>
          </div>
          {importKind === 'markdown' ? (
            <p id="corpus-archive-help" className="mt-3 border-t border-line pt-3 text-xs leading-5 text-slate-500">
              Debe contener archivos <span className="font-mono">.md</span> dentro de <span className="font-mono">notes/</span>. Cada archivo conserva su ruta como identificador documental y el corpus inicia en modo exploratorio.
            </p>
          ) : (
            <p id="corpus-archive-help" className="mt-3 border-t border-line pt-3 text-xs leading-5 text-slate-500">
              Debe incluir manifest.json, corpus.parquet, queries.parquet, qrels.parquet y gold.parquet. <a className="font-semibold text-[#c74634] underline" href="/rag-corpus-ejemplo.zip" download>Descargar ZIP de ejemplo</a>.
            </p>
          )}
        </section>
        {importProject.error || indexJob.data?.status === 'failed' || indexJob.isError ? <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{indexJob.data?.error ?? errorMessage(importProject.error ?? indexJob.error)}</p> : null}
        <div className="flex justify-end border-t border-line pt-4">
          <button type="submit" className="btn-primary" disabled={!name.trim() || !archive || isImporting}>
            {importProject.isPending ? 'Importando…' : 'Run'}
          </button>
        </div>
        </fieldset>
      </form>
      {isImporting ? (
        <div data-testid="corpus-import-loading-overlay" className="fixed inset-0 z-[100] flex items-center justify-center bg-slate-950/40 p-6 text-center backdrop-blur-[1px]" role="status" aria-live="polite" aria-atomic="true">
          <div className="w-full max-w-xl rounded-2xl bg-white p-6 shadow-2xl sm:p-8">
            <span aria-hidden="true" className="mx-auto block h-12 w-12 animate-spin rounded-full border-4 border-[#c74634] border-t-transparent motion-reduce:animate-none" />
            <p className="mt-4 font-semibold text-ink">Loading...</p>
            <p className="mt-1 text-sm text-slate-600">{loadingStageLabel}</p>
            {indexPercentage !== null ? <div className="mx-auto mt-4 max-w-sm text-left"><div className="flex items-center justify-between gap-3 text-xs text-slate-600"><span>Progreso de indexación</span><span className="font-mono font-semibold text-ink">{indexPercentage}%</span></div><div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-200" role="progressbar" aria-label="Progreso de indexación" aria-valuemin={0} aria-valuemax={100} aria-valuenow={indexPercentage}><div className="h-full rounded-full bg-[#c74634] transition-[width] duration-200" style={{ width: `${indexPercentage}%` }} /></div><p className="mt-2 text-xs text-slate-500">Progreso aproximado · paso {completedSteps} de {totalSteps}</p></div> : null}
          </div>
        </div>
      ) : null}
    </section>
  );
}
