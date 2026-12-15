import { WEATHERS, type Weather } from "../sim/types";
import { SPEEDS, WEATHER_ICONS, WEATHER_LABELS } from "./options";
import { Chip } from "./Section";

type TopBarProps = {
  readonly speed: number;
  readonly weather: Weather;
  readonly settingsOpen: boolean;
  readonly onSpeed: (v: number) => void;
  readonly onWeather: (w: Weather) => void;
  readonly onSettings: () => void;
};

export function TopBar(p: TopBarProps) {
  return (
    <header className="topbar panel">
      {SPEEDS.map((s) => (
        <Chip key={s.label} label={s.label} active={p.speed === s.value} onClick={() => p.onSpeed(s.value)} />
      ))}
      <span className="divider" />
      {WEATHERS.map((w) => (
        <button type="button" key={w} className={p.weather === w ? "icon on" : "icon"} title={WEATHER_LABELS[w]} aria-label={WEATHER_LABELS[w]} onClick={() => p.onWeather(w)}>
          {WEATHER_ICONS[w]}
        </button>
      ))}
      <span className="divider" />
      <button type="button" className={p.settingsOpen ? "icon on" : "icon"} title="Settings" aria-label="Settings" onClick={p.onSettings}>
        ⚙️
      </button>
    </header>
  );
}
