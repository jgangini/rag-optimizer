import { useCallback, useEffect, useState } from 'react';

export type ToastNotice = {
  message: string;
  tone: 'success' | 'error';
};

export function useToast() {
  const [toast, setToast] = useState<ToastNotice | null>(null);
  const dismissToast = useCallback(() => setToast(null), []);
  const showToast = useCallback((notice: ToastNotice) => setToast(notice), []);

  return { toast, showToast, dismissToast };
}

export function Toast({ toast, onDismiss }: { toast: ToastNotice; onDismiss: () => void }) {
  useEffect(() => {
    const timeoutId = window.setTimeout(onDismiss, 5_000);
    return () => window.clearTimeout(timeoutId);
  }, [onDismiss, toast]);

  const isError = toast.tone === 'error';
  return (
    <div
      data-testid="toast"
      role={isError ? 'alert' : 'status'}
      aria-live={isError ? 'assertive' : 'polite'}
      className={`fixed bottom-14 right-4 z-[120] flex max-w-[min(24rem,calc(100vw-2rem))] items-start gap-3 rounded-xl border px-4 py-3 text-sm shadow-xl ${isError ? 'border-red-200 bg-red-50 text-red-900' : 'border-emerald-200 bg-emerald-50 text-emerald-900'}`}
    >
      <p className="flex-1 font-medium">{toast.message}</p>
      <button type="button" className="font-semibold underline underline-offset-2" onClick={onDismiss} aria-label="Cerrar notificación">Cerrar</button>
    </div>
  );
}
