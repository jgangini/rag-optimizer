import { fireEvent, render, screen } from '@testing-library/react';
import { useState } from 'react';
import { describe, expect, it, vi } from 'vitest';

import { Modal } from './Modal';

function ModalHarness() {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>Abrir</button>
      <Modal open={open} onClose={() => setOpen(false)} title="Configurar prueba" description="Descripción del modal">
        <input aria-label="Nombre" autoFocus data-autofocus />
      </Modal>
    </>
  );
}

describe('Modal', () => {
  it('moves focus inside, closes with Escape and restores the launcher focus', () => {
    render(<ModalHarness />);
    const launcher = screen.getByRole('button', { name: 'Abrir' });
    launcher.focus();
    fireEvent.click(launcher);

    const dialog = screen.getByRole('dialog', { name: 'Configurar prueba' });
    expect(dialog).toBeInTheDocument();
    expect(dialog).not.toHaveClass('border', 'border-line');
    expect(dialog).toHaveClass('max-h-[calc(100vh-5rem)]', 'sm:max-h-[calc(100vh-8rem)]');
    expect(dialog.parentElement).toHaveClass('items-center');
    expect(screen.getByLabelText('Nombre')).toHaveFocus();
    expect(document.body.style.overflow).toBe('hidden');

    fireEvent.keyDown(document, { key: 'Escape' });

    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(launcher).toHaveFocus();
    expect(document.body.style.overflow).toBe('');
  });

  it('closes only when the backdrop itself is pressed', () => {
    render(<ModalHarness />);
    fireEvent.click(screen.getByRole('button', { name: 'Abrir' }));
    const dialog = screen.getByRole('dialog');

    fireEvent.mouseDown(dialog);
    expect(dialog).toBeInTheDocument();

    fireEvent.mouseDown(dialog.parentElement!);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  it('keeps a non-dismissible dialog open without exposing a close action', () => {
    const onClose = vi.fn();
    render(
      <Modal open onClose={onClose} title="Procesando" dismissible={false}>
        <p>Trabajo en curso</p>
      </Modal>,
    );
    const dialog = screen.getByRole('dialog', { name: 'Procesando' });

    expect(dialog).toHaveFocus();
    expect(screen.queryByRole('button', { name: 'Cerrar' })).not.toBeInTheDocument();
    fireEvent.keyDown(document, { key: 'Escape' });
    fireEvent.mouseDown(dialog.parentElement!);

    expect(dialog).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
  });
});
