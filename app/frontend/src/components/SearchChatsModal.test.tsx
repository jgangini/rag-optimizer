import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { ConversationSummary } from '../types';
import { SearchChatsModal } from './SearchChatsModal';

const conversation: ConversationSummary = {
  id: 'conv-1',
  project_id: 'project-1',
  title: 'Análisis de contratos',
  turns: 2,
  last_message_preview: '¿Qué cláusulas respaldan la respuesta?',
  created_at: '2026-07-04T10:00:00Z',
  updated_at: '2026-07-04T10:05:00Z',
};

describe('SearchChatsModal', () => {
  it('searches, opens and deletes a persisted conversation', () => {
    const onSearch = vi.fn();
    const onOpen = vi.fn();
    const onDelete = vi.fn();
    render(
      <SearchChatsModal
        open
        onClose={vi.fn()}
        conversations={[conversation]}
        loading={false}
        search="contratos"
        onSearch={onSearch}
        onOpen={onOpen}
        onDelete={onDelete}
      />,
    );

    const search = screen.getByRole('searchbox', { name: 'Buscar en el historial' });
    expect(search).toHaveFocus();
    expect(screen.getByText('contratos', { selector: 'mark' })).toBeInTheDocument();
    fireEvent.change(search, { target: { value: 'cláusulas' } });
    expect(onSearch).toHaveBeenCalledWith('cláusulas');

    fireEvent.click(screen.getByRole('button', { name: /^Análisis de contratos/i }));
    expect(onOpen).toHaveBeenCalledWith(conversation);
    fireEvent.click(screen.getByRole('button', { name: 'Eliminar Análisis de contratos' }));
    expect(onDelete).toHaveBeenCalledWith(conversation);
  });

  it('exposes loading and error states', () => {
    const props = {
      open: true,
      onClose: vi.fn(),
      conversations: [],
      search: '',
      onSearch: vi.fn(),
      onOpen: vi.fn(),
      onDelete: vi.fn(),
    };
    const { rerender } = render(<SearchChatsModal {...props} loading />);
    expect(screen.getByRole('status')).toHaveTextContent('Cargando chats');

    rerender(<SearchChatsModal {...props} loading={false} error={new Error('Historial no disponible')} />);
    expect(screen.getByRole('alert')).toHaveTextContent('Historial no disponible');
  });
});
