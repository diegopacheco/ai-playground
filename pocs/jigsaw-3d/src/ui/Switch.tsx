type SwitchProps = { readonly label: string; readonly hint: string; readonly checked: boolean; readonly onChange: (checked: boolean) => void; readonly testId: string };

export function Switch({ label, hint, checked, onChange, testId }: SwitchProps) {
  return (
    <label className="switch" data-testid={testId}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="switch-track" aria-hidden="true">
        <span className="switch-knob" />
      </span>
      <span className="switch-text">
        <span className="switch-label">{label}</span>
        <span className="switch-hint">{hint}</span>
      </span>
    </label>
  );
}
