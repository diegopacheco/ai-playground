import { http } from "../../shared/http";
import { arr, bool, num, obj } from "../../shared/parse";
import type { CarState, SimInput, Simulation } from "./types";

function nat(v: unknown): number {
  if (typeof v !== "number") throw new Error("floor must be a number");
  return v;
}

function parseCar(raw: unknown): CarState {
  const o = obj(raw, "car state");
  return { floor: num(o, "floor"), doorsOpen: bool(o, "doorsOpen"), queue: arr(o, "queue", nat) };
}

function parseInput(raw: unknown): SimInput {
  const o = obj(raw, "input");
  return { floor: num(o, "floor"), doorsOpen: bool(o, "doorsOpen"), calls: arr(o, "calls", nat) };
}

export function parseSimulation(raw: unknown): Simulation {
  const o = obj(raw, "simulation");
  return { input: parseInput(o.input), steps: num(o, "steps"), ms: num(o, "ms"), trace: arr(o, "trace", parseCar) };
}

export const simulationApi = {
  run: (input: SimInput) => http.post("/simulate", input, parseSimulation),
};
