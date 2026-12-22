import type { ReactNode } from "react";

export function Pill({ tone, children }: { readonly tone: "pass" | "block" | "idle"; readonly children: ReactNode }) {
  return <span className={`pill ${tone}`}>{children}</span>;
}

export function Skeleton({ label, lines }: { readonly label: string; readonly lines: number }) {
  return (
    <output className="skeleton" aria-label={label}>
      {Array.from({ length: lines }, (_, line) => (
        <span key={line} />
      ))}
    </output>
  );
}

export function LoadError({ error, retry }: { readonly error: Error; readonly retry: () => unknown }) {
  return (
    <div className="load-error" role="alert">
      <p>{error.message}</p>
      <button type="button" onClick={() => void retry()}>
        Try again
      </button>
    </div>
  );
}
