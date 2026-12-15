import type { SimEvent } from "../sim/simulation";

function clock(t: number): string {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function EventLog({ events }: { readonly events: readonly SimEvent[] }) {
  return (
    <div className="events panel">
      {events.length === 0 ? <p className="empty">Nothing has happened yet</p> : null}
      {events.slice(0, 6).map((e) => (
        <p key={e.id}>
          <time>{clock(e.t)}</time> {e.text}
        </p>
      ))}
    </div>
  );
}

export { clock };
