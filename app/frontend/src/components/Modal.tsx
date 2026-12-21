import {
  useEffect,
  useId,
  useRef,
  useState,
  type MouseEvent,
  type ReactNode,
} from 'react';
import { createPortal } from 'react-dom';

type ModalSize = 'md' | 'lg' | 'xl';

const sizeClassNames: Record<ModalSize, string> = {
  md: 'max-w-lg',
  lg: 'max-w-3xl',
  xl: 'max-w-5xl',
};

const focusableSelector = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
].join(',');

export function Modal({
  open,
  onClose,
  title,
  description,
  children,
  footer,
  size = 'md',
  inline = false,
  dismissible = true,
  animated = false,
  focusKey,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  description?: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
  size?: ModalSize;
  inline?: boolean;
  dismissible?: boolean;
  animated?: boolean;
  focusKey?: string;
}) {
  const titleId = useId();
  const descriptionId = useId();
  const panelRef = useRef<HTMLDivElement>(null);
  const onCloseRef = useRef(onClose);
  const dismissibleRef = useRef(dismissible);
  const backdropRef = useRef<HTMLDivElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const wasOpenRef = useRef(false);
  const [retained, setRetained] = useState(false);
  onCloseRef.current = onClose;
  dismissibleRef.current = dismissible;

  if (open && !inline && !wasOpenRef.current) {
    previousFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    wasOpenRef.current = true;
  } else if (!open) {
    wasOpenRef.current = false;
  }

  useEffect(() => {
    if (!animated || inline) return;
    if (open) {
      setRetained(true);
      return;
    }
    const backdrop = backdropRef.current;
    if (!backdrop) return;
    const duration = window.matchMedia('(prefers-reduced-motion: reduce)').matches
      ? 0
      : Number.parseFloat(getComputedStyle(backdrop).getPropertyValue('--motion-close')) || 150;
    const timer = window.setTimeout(() => setRetained(false), duration);
    return () => window.clearTimeout(timer);
  }, [animated, inline, open]);

  useEffect(() => {
    if (!open || inline) return undefined;

    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && dismissibleRef.current) {
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.key !== 'Tab') return;

      const panel = panelRef.current;
      if (!panel) return;
      const focusable = Array.from(panel.querySelectorAll<HTMLElement>(focusableSelector));
      if (focusable.length === 0) {
        event.preventDefault();
        panel.focus();
        return;
      }

      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && (document.activeElement === first || document.activeElement === panel)) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      document.body.style.overflow = previousOverflow;
      previousFocusRef.current?.focus();
    };
  }, [inline, open]);

  useEffect(() => {
    if (!open || inline) return;
    const panel = panelRef.current;
    const target = panel?.querySelector<HTMLElement>('[data-autofocus]:not([disabled])');
    const focused = document.activeElement;
    if (target || !panel?.contains(focused) || focused?.matches(':disabled')) (target ?? panel)?.focus();
  }, [dismissible, focusKey, inline, open]);

  if (!open && !(animated && !inline && retained)) return null;

  const handleBackdropMouseDown = (event: MouseEvent<HTMLDivElement>) => {
    if (open && dismissible && event.target === event.currentTarget) onClose();
  };

  const content = (
    <div
      ref={inline ? undefined : panelRef}
      role={inline ? undefined : 'dialog'}
      aria-modal={inline ? undefined : true}
      aria-labelledby={titleId}
      aria-describedby={description ? descriptionId : undefined}
      tabIndex={inline ? undefined : -1}
      className={`flex w-full flex-col overflow-hidden rounded-2xl bg-white outline-none ${inline ? 'shadow-sm' : `max-h-[calc(100vh-5rem)] sm:max-h-[calc(100vh-8rem)] shadow-2xl ${sizeClassNames[size]}`} ${animated && !inline ? 'modal-motion-panel' : ''}`}
    >
        <header className="flex shrink-0 items-start gap-4 border-b border-[#a93427] bg-[#c74634] px-5 py-4 text-white sm:px-6">
          <div className="min-w-0 flex-1">
            <h2 id={titleId} className="text-lg font-semibold leading-6">
              {title}
            </h2>
            {description ? (
              <div id={descriptionId} className="mt-1 text-sm leading-5 text-white/80">
                {description}
              </div>
            ) : null}
          </div>
          {!inline && dismissible ? (
            <button
              type="button"
              onClick={onClose}
              className="-mr-1 inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-lg text-white/80 transition-colors hover:bg-white/10 hover:text-white"
              aria-label="Cerrar"
            >
              <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="2">
                <path d="m6 6 12 12M18 6 6 18" strokeLinecap="round" />
              </svg>
            </button>
          ) : null}
        </header>

        <div key={focusKey} className="min-h-0 flex-1 overflow-y-auto p-5 sm:p-6" data-modal-view={focusKey}>{children}</div>

        {footer ? (
          <footer className="flex shrink-0 flex-wrap items-center justify-end gap-2 border-t border-line bg-slate-50 px-5 py-4 sm:px-6">
            {footer}
          </footer>
        ) : null}
    </div>
  );

  if (inline) return <section aria-labelledby={titleId}>{content}</section>;

  return createPortal(
    <div
      ref={backdropRef}
      className={`fixed inset-0 z-50 flex items-center justify-center p-4 ${animated ? 'modal-motion-backdrop' : 'bg-slate-950/55 backdrop-blur-sm'}`}
      data-state={open ? 'open' : 'closed'}
      aria-hidden={!open || undefined}
      {...(!open ? { inert: '' } : {})}
      onMouseDown={handleBackdropMouseDown}
    >
      {content}
    </div>,
    document.body,
  );
}
