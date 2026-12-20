import { Pill } from "../../../shared/components/Pill";
import { MONITORS, tally } from "../monitor";
import type { CarState } from "../types";

type MonitorsProps = { readonly trace: readonly CarState[]; readonly upTo: number };

export function Monitors({ trace, upTo }: MonitorsProps) {
  const counts = tally(trace, upTo);
  return (
    <ul className="monitors">
      {MONITORS.map((m) => {
        const c = counts.find((x) => x.id === m.id);
        const checked = c?.checked ?? 0;
        const failed = c?.failed ?? 0;
        return (
          <li key={m.id}>
            <div>
              <strong>{m.title}</strong>
              <code>{m.theorem}</code>
            </div>
            {checked === 0 ? <Pill tone="wait" text="no step yet" /> : failed === 0 ? <Pill tone="ok" text={`held on ${checked} steps`} /> : <Pill tone="bad" text={`broken on ${failed} of ${checked}`} />}
          </li>
        );
      })}
    </ul>
  );
}
