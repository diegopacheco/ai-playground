import type { CarState } from "./types";
import { TOP } from "./types";

export type MonitorId = "doors" | "opens" | "one-floor" | "shaft" | "calls";

export type Monitor = { readonly id: MonitorId; readonly title: string; readonly theorem: string };

export const MONITORS: readonly Monitor[] = [
  { id: "doors", title: "Doors closed while moving", theorem: "doors-closed-while-moving" },
  { id: "opens", title: "Opens only where it stands", theorem: "opens-in-place" },
  { id: "one-floor", title: "At most one floor per step", theorem: "one-floor-at-a-time" },
  { id: "shaft", title: "Stays in floors 0 to 4", theorem: "never-leaves-the-shaft" },
  { id: "calls", title: "Never loses a call", theorem: "never-drops-a-request" },
];

export function holds(id: MonitorId, before: CarState, after: CarState): boolean {
  switch (id) {
    case "doors":
      return !before.doorsOpen || after.floor === before.floor;
    case "opens":
      return !after.doorsOpen || after.floor === before.floor;
    case "one-floor":
      return Math.abs(after.floor - before.floor) <= 1;
    case "shaft":
      return after.floor >= 0 && after.floor <= TOP;
    case "calls": {
      const same = after.queue.length === before.queue.length && after.queue.every((f, i) => f === before.queue[i]);
      const servedHead = after.doorsOpen && before.queue[0] === after.floor && after.queue.length === before.queue.length - 1 && after.queue.every((f, i) => f === before.queue[i + 1]);
      return same || servedHead;
    }
    default: {
      const unreachable: never = id;
      return unreachable;
    }
  }
}

export type MonitorTally = { readonly id: MonitorId; readonly checked: number; readonly failed: number };

export function tally(trace: readonly CarState[], upTo: number): readonly MonitorTally[] {
  return MONITORS.map(({ id }) => {
    let checked = 0;
    let failed = 0;
    for (let i = 1; i <= Math.min(upTo, trace.length - 1); i++) {
      const before = trace[i - 1];
      const after = trace[i];
      if (!before || !after) continue;
      checked++;
      if (!holds(id, before, after)) failed++;
    }
    return { id, checked, failed };
  });
}

export type StepEvent = "start" | "close" | "up" | "down" | "serve" | "idle";

export function describe(before: CarState | undefined, after: CarState): StepEvent {
  if (!before) return "start";
  if (after.floor > before.floor) return "up";
  if (after.floor < before.floor) return "down";
  if (after.queue.length < before.queue.length) return "serve";
  if (before.doorsOpen && !after.doorsOpen) return "close";
  return "idle";
}

export function eventText(e: StepEvent, s: CarState): string {
  switch (e) {
    case "start":
      return `starts at floor ${s.floor}, doors ${s.doorsOpen ? "open" : "closed"}`;
    case "close":
      return "closes the doors";
    case "up":
      return `moves up to floor ${s.floor}`;
    case "down":
      return `moves down to floor ${s.floor}`;
    case "serve":
      return `opens at floor ${s.floor} and serves the call`;
    case "idle":
      return "waits, no calls left";
    default: {
      const unreachable: never = e;
      return unreachable;
    }
  }
}
