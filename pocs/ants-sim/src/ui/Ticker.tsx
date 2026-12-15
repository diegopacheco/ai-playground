import type { ColonySnapshot, Snapshot } from "../sim/simulation";

export function clock(t: number): string {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

type TickerProps = {
  readonly snap: Snapshot | null;
  readonly picked: number | null;
  readonly onColony: (c: ColonySnapshot) => void;
};

export function Ticker({ snap, picked, onColony }: TickerProps) {
  if (!snap) return null;
  return (
    <footer className="ticker">
      <b>
        Day {Math.floor(snap.time / 120) + 1} <span className="muted">{clock(snap.time)}</span>
      </b>
      {snap.colonies.map((c) => (
        <button type="button" key={c.id} className={picked === c.id ? "tick-colony on" : "tick-colony"} title={`${c.name}: show details and fly to the nest`} onClick={() => onColony(c)}>
          <span className="swatch" style={{ background: c.color }} />
          {c.workers}
        </button>
      ))}
      <span className="muted">
        {snap.foods} food · {snap.predators} predators
      </span>
      {snap.events.slice(0, 3).map((e, i) => (
        <span key={e.id} className={i === 0 ? "event" : "event muted"}>
          <time>{clock(e.t)}</time> {e.text}
        </span>
      ))}
    </footer>
  );
}
