import { FLOORS } from "../types";
import type { CarState } from "../types";

type ShaftProps = { readonly car: CarState; readonly onCall?: (floor: number) => void };

const FLOOR_HEIGHT = 92;

export function Shaft({ car, onCall }: ShaftProps) {
  const next = car.queue[0];
  const direction = next === undefined || next === car.floor ? "" : next > car.floor ? "up" : "down";
  return (
    <div className="building" data-testid="shaft">
      <div className="shaft-col">
      <div className="indicator" aria-label={`car at floor ${car.floor}`}>
        {car.floor}
        <small>{direction === "up" ? "going up" : direction === "down" ? "going down" : car.doorsOpen ? "doors open" : "stopped"}</small>
      </div>
      <div className="shaft" style={{ height: FLOORS.length * FLOOR_HEIGHT }}>
        {FLOORS.map((f) => (
          <div key={f} className="floor-line" style={{ top: (FLOORS.length - 1 - f) * FLOOR_HEIGHT }} />
        ))}
        <div className={`car ${car.doorsOpen ? "open" : "closed"}`} style={{ transform: `translateY(${(FLOORS.length - 1 - car.floor) * FLOOR_HEIGHT}px)` }} data-floor={car.floor}>
          <div className="car-inner">
            <span className="car-floor">{car.floor}</span>
            <span className={`car-arrow ${direction}`} aria-hidden="true" />
          </div>
          <div className="door left" />
          <div className="door right" />
        </div>
      </div>
      </div>
      <ol className="landings" style={{ height: FLOORS.length * FLOOR_HEIGHT, marginTop: 44 }}>
        {FLOORS.map((f) => {
          const pos = car.queue.indexOf(f);
          return (
            <li key={f} style={{ height: FLOOR_HEIGHT }}>
              <span className="landing-number">Floor {f}</span>
              <button type="button" className={`call ${pos >= 0 ? "lit" : ""}`} onClick={() => onCall?.(f)} disabled={!onCall} aria-label={`Call the car to floor ${f}`}>
                {pos >= 0 ? pos + 1 : "call"}
              </button>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
