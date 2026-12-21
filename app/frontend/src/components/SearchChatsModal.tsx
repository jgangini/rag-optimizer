import type { ReactNode } from 'react';

import type { ConversationSummary } from '../types';
import { Modal } from './Modal';

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'No se pudo cargar el historial.';
}

function formatDateTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  return new Intl.DateTimeFormat('es', {
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(date);
}

function highlight(text: string, search: string): ReactNode {
  const query = search.trim();
  if (!query) return text;
  const index = text.toLocaleLowerCase().indexOf(query.toLocaleLowerCase());
  if (index < 0) return text;
  return (
    <>
      {text.slice(0, index)}
      <mark className="rounded bg-amber-100 px-0.5 text-inherit">{text.slice(index, index + query.length)}</mark>
      {text.slice(index + query.length)}
    </>
  );
}

export function SearchChatsModal({
  open,
  onClose,
  conversations,
  loading,
  error,
  search,
  onSearch,
  onOpen,
  onDelete,
  confirmation,
}: {
  open: boolean;
  onClose: () => void;
  conversations: ConversationSummary[];
  loading: boolean;
  error?: unknown;
  search: string;
  onSearch: (value: string) => void;
  onOpen: (conversation: ConversationSummary) => void;
  onDelete: (conversation: ConversationSummary) => void;
  confirmation?: {
    title: string;
    pending: boolean;
    error?: unknown;
    onCancel: () => void;
    onConfirm: () => void;
  };
}) {
  return (
    <Modal
      open={open}
      onClose={confirmation?.onCancel ?? onClose}
      title={confirmation ? '¿Eliminar chat?' : 'Buscar chats'}
      description={confirmation ? 'Se eliminarán la conversación y sus mensajes del historial.' : 'Encuentre y retome una conversación guardada.'}
      dismissible={!confirmation?.pending}
      focusKey={confirmation ? 'confirm' : 'search'}
      size={confirmation ? 'md' : 'lg'}
      animated
      footer={confirmation ? (
        <>
          <button type="button" className="btn-quiet" data-autofocus disabled={confirmation.pending} onClick={confirmation.onCancel}>Cancelar</button>
          <button type="button" className="btn-primary bg-red-700 hover:bg-red-800" disabled={confirmation.pending} onClick={confirmation.onConfirm}>
            {confirmation.pending ? 'Eliminando…' : 'Eliminar chat'}
          </button>
        </>
      ) : undefined}
    >
      {confirmation ? (
        <div>
          <p className="break-words text-sm font-semibold text-ink">{confirmation.title}</p>
          {confirmation.error ? <p role="alert" className="mt-3 text-sm text-red-800">No se pudo eliminar el chat. Vuelva a intentarlo.</p> : null}
        </div>
      ) : (
        <div className="space-y-4">
          <label>
            <span className="sr-only">Buscar en el historial</span>
            <div className="relative">
              <svg
                aria-hidden="true"
                viewBox="0 0 24 24"
                className="pointer-events-none absolute left-3 top-1/2 h-5 w-5 -translate-y-1/2 fill-none stroke-slate-500"
                strokeWidth="1.8"
              >
                <circle cx="11" cy="11" r="7" />
                <path d="m16.2 16.2 4.3 4.3" strokeLinecap="round" />
              </svg>
              <input
                type="search"
                className="field pl-10"
                placeholder="Buscar por título o contenido…"
                value={search}
                onChange={(event) => onSearch(event.target.value)}
                data-autofocus
              />
            </div>
          </label>

          <div className="max-h-[60vh] overflow-y-auto rounded-xl border border-line bg-white">
            {loading ? (
              <div role="status" className="flex min-h-32 items-center justify-center gap-3 p-6 text-sm font-medium text-slate-600">
                <span className="h-5 w-5 animate-spin rounded-full border-2 border-secondary border-t-transparent" />
                Cargando chats…
              </div>
            ) : error ? (
              <p role="alert" className="m-4 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                {errorMessage(error)}
              </p>
            ) : conversations.length === 0 ? (
              <div className="p-8 text-center">
                <p className="font-semibold text-ink">No se encontraron chats</p>
                <p className="mt-1 text-sm text-slate-600">Pruebe con otro término de búsqueda.</p>
              </div>
            ) : (
              <ul className="divide-y divide-line">
                {conversations.map((conversation) => (
                  <li key={conversation.id} className="flex min-w-0 items-center gap-2 p-2 transition-colors hover:bg-blue-50/60">
                    <button
                      type="button"
                      onClick={() => onOpen(conversation)}
                      className="min-w-0 flex-1 rounded-lg px-3 py-2 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
                    >
                      <span className="block truncate text-sm font-semibold text-ink">
                        {highlight(conversation.title || 'Chat sin título', search)}
                      </span>
                      <span className="mt-0.5 block truncate text-xs text-slate-600">
                        {highlight(conversation.last_message_preview || 'Sin mensajes', search)}
                      </span>
                      <span className="mt-1 block text-[11px] text-slate-500">
                        {conversation.turns} {conversation.turns === 1 ? 'turno' : 'turnos'}
                        {formatDateTime(conversation.updated_at) ? ` · ${formatDateTime(conversation.updated_at)}` : ''}
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onDelete(conversation)}
                      className="inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-lg text-red-600 transition-colors hover:bg-red-50"
                      aria-label={`Eliminar ${conversation.title || 'chat'}`}
                      title="Eliminar chat"
                    >
                      <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="1.8">
                        <path d="M5 7h14M9 7V4h6v3m-8 0 1 13h8l1-13M10 11v5m4-5v5" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </Modal>
  );
}
