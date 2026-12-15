import { WEATHERS, type Weather } from "../sim/types";
import type { CameraPreset } from "../render/stage";
import { clock } from "./EventLog";
import { SPEEDS, WEATHER_LABELS } from "./options";
import { Chip } from "./Section";

type TopBarProps = {
  readonly time: number;
  readonly speed: number;
  readonly weather: Weather;
  readonly onSpeed: (v: number) => void;
  readonly onWeather: (w: Weather) => void;
  readonly onCamera: (p: CameraPreset) => void;
};

const CAMERAS: readonly { readonly id: CameraPreset; readonly label: string }[] = [
  { id: "glass", label: "Glass" },
  { id: "surface", label: "Surface" },
  { id: "orbit", label: "Orbit" },
];

export function TopBar(p: TopBarProps) {
  return (
    <header className="topbar panel">
      <div className="brand">
        <img src="/logo.svg" alt="" width={30} height={30} />
        <div>
          <h1>Formicarium</h1>
          <span>day {Math.floor(p.time / 120) + 1} · {clock(p.time)}</span>
        </div>
      </div>
      <div className="group">
        {SPEEDS.map((s) => (
          <Chip key={s.label} label={s.label} active={p.speed === s.value} onClick={() => p.onSpeed(s.value)} />
        ))}
      </div>
      <div className="group">
        {WEATHERS.map((w) => (
          <Chip key={w} label={WEATHER_LABELS[w]} active={p.weather === w} onClick={() => p.onWeather(w)} />
        ))}
      </div>
      <div className="group">
        {CAMERAS.map((c) => (
          <Chip key={c.id} label={c.label} onClick={() => p.onCamera(c.id)} />
        ))}
      </div>
    </header>
  );
}
