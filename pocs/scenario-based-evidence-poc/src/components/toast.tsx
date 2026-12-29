import { createContext, type ReactNode, use, useEffect, useState } from "react";
import { config } from "../config.ts";

type Toast = { readonly message: string; readonly tone?: "error"; readonly action?: { readonly label: string; readonly run: () => void } };

const ToastContext = createContext<(toast: Toast) => void>(() => undefined);

export function useToast() {
  return use(ToastContext);
}

export function ToastProvider({ children }: { readonly children: ReactNode }) {
  const [toast, setToast] = useState<Toast>();

  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(undefined), config.toastMs);
    return () => clearTimeout(timer);
  }, [toast]);

  const runAction = () => {
    toast?.action?.run();
    setToast(undefined);
  };

  return (
    <ToastContext value={setToast}>
      {children}
      <div className="toast-area" role="status">
        {toast && (
          <div className={toast.tone === "error" ? "toast toast-error" : "toast"}>
            <span>{toast.message}</span>
            {toast.action && <button onClick={runAction}>{toast.action.label}</button>}
          </div>
        )}
      </div>
    </ToastContext>
  );
}
