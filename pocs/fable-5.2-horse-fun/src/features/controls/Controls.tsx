import { LANDSCAPES } from "../world/terrain";
import { TIMES, WEATHERS, type Settings } from "../settings/types";

type ControlsProps = {
  readonly settings: Settings;
  readonly onChange: (settings: Settings) => void;
};

type ToggleProps = {
  readonly label: string;
  readonly active: boolean;
  readonly onClick: () => void;
};

type ChoiceProps<T extends string> = {
  readonly title: string;
  readonly options: readonly T[];
  readonly value: T;
  readonly onPick: (value: T) => void;
};

function Toggle({ label, active, onClick }: ToggleProps) {
  return (
    <button type="button" className="toggle" aria-pressed={active} onClick={onClick}>
      {label}
    </button>
  );
}

function Choice<T extends string>({ title, options, value, onPick }: ChoiceProps<T>) {
  return (
    <section className="group">
      <h2>{title}</h2>
      <div className="row">
        {options.map((option) => (
          <Toggle key={option} label={option} active={option === value} onClick={() => onPick(option)} />
        ))}
      </div>
    </section>
  );
}

export function Controls({ settings, onChange }: ControlsProps) {
  const toggleGait = (gait: "walk" | "run") =>
    onChange({ ...settings, gait: settings.gait === gait ? "idle" : gait });

  return (
    <aside className="panel">
      <h1>Horse Fun</h1>
      <section className="group">
        <h2>Move</h2>
        <div className="row">
          <Toggle label="walk" active={settings.gait === "walk"} onClick={() => toggleGait("walk")} />
          <Toggle label="run" active={settings.gait === "run"} onClick={() => toggleGait("run")} />
          <Toggle label="jump" active={settings.jumping} onClick={() => onChange({ ...settings, jumping: !settings.jumping })} />
        </div>
      </section>
      <Choice title="Time" options={TIMES} value={settings.time} onPick={(time) => onChange({ ...settings, time })} />
      <Choice title="Weather" options={WEATHERS} value={settings.weather} onPick={(weather) => onChange({ ...settings, weather })} />
      <Choice title="Landscape" options={LANDSCAPES} value={settings.landscape} onPick={(landscape) => onChange({ ...settings, landscape })} />
      <section className="group">
        <h2>View</h2>
        <div className="row">
          <Toggle label="x-ray bones" active={settings.xray} onClick={() => onChange({ ...settings, xray: !settings.xray })} />
        </div>
      </section>
    </aside>
  );
}
