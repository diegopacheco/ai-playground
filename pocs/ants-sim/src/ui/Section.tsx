import type { ReactNode } from "react";

type SectionProps = { readonly title: string; readonly hint?: string; readonly children: ReactNode };

export function Section({ title, hint, children }: SectionProps) {
  return (
    <section className="section">
      <header className="section-head">
        <h3>{title}</h3>
        {hint ? <span className="hint">{hint}</span> : null}
      </header>
      {children}
    </section>
  );
}

type ChipProps = { readonly label: string; readonly active?: boolean; readonly disabled?: boolean; readonly onClick: () => void };

export function Chip({ label, active = false, disabled = false, onClick }: ChipProps) {
  return (
    <button type="button" className={active ? "chip active" : "chip"} disabled={disabled} onClick={onClick}>
      {label}
    </button>
  );
}
