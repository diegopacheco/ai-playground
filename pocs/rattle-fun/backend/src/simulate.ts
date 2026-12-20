import { join } from "node:path";
import { config } from "./config";
import { run } from "./run";
import { withWorkspace } from "./workspace";

export const TOP = 4;
export const MAX_CALLS = 8;

export type SimInput = { readonly floor: number; readonly doorsOpen: boolean; readonly calls: readonly number[] };
export type CarState = { readonly floor: number; readonly doorsOpen: boolean; readonly queue: readonly number[] };
export type Simulation = { readonly input: SimInput; readonly steps: number; readonly ms: number; readonly trace: readonly CarState[] };

export class InputError extends Error {}

function isFloor(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= 0 && v <= TOP;
}

export function parseSimInput(raw: unknown): SimInput {
  if (typeof raw !== "object" || raw === null) throw new InputError("body must be an object");
  const o: Record<string, unknown> = { ...raw };
  if (!isFloor(o.floor)) throw new InputError(`floor must be an integer from 0 to ${TOP}`);
  if (typeof o.doorsOpen !== "boolean") throw new InputError("doorsOpen must be a boolean");
  if (!Array.isArray(o.calls) || o.calls.length > MAX_CALLS || !o.calls.every(isFloor)) throw new InputError(`calls must be up to ${MAX_CALLS} floors from 0 to ${TOP}`);
  return { floor: o.floor, doorsOpen: o.doorsOpen, calls: o.calls.filter(isFloor) };
}

export function stepsNeeded(input: SimInput): number {
  let at = input.floor;
  let total = input.doorsOpen ? 1 : 0;
  for (const call of input.calls) {
    total += Math.abs(at - call) + 2;
    at = call;
  }
  return total + 1;
}

const nat = (n: number): string => String(n);
const bool = (b: boolean): string => (b ? "true" : "false");
const list = (xs: readonly number[]): string => (xs.length === 0 ? "[]" : `(${xs.map(nat).join(" ∷ ")} ∷ [])`);

export function scenarioSource(input: SimInput, steps: number): string {
  return [
    "from Prim.Native.Nat use suc, zero, ℕ",
    "from std.Bool use Bool, false, true",
    "from std.List use List, [], ◌∷◌",
    "from elevator.Elevator use State, st, trace",
    "abbrev pub scenario : List State",
    `scenario = trace ${steps} (st ${nat(input.floor)} ${bool(input.doorsOpen)} ${list(input.calls)})`,
    "",
  ].join("\n");
}

export function parseTrace(output: string): readonly CarState[] {
  const line = output.split("\n").find((l) => l.startsWith("st "));
  if (!line) throw new Error("antt nf printed no trace");
  const states = [...line.matchAll(/st (\d+) (true|false) (\[\]|\(([\d ∷]+)∷ \[\]\))/g)];
  return states.map((m) => ({
    floor: Number(m[1]),
    doorsOpen: m[2] === "true",
    queue: m[4] ? m[4].split("∷").map((s) => s.trim()).filter((s) => s.length > 0).map(Number) : [],
  }));
}

export async function simulate(input: SimInput): Promise<Simulation> {
  const steps = stepsNeeded(input);
  const result = await withWorkspace("simulate", async (dir) => {
    await Bun.write(join(dir, "src/Scenario.antt"), scenarioSource(input, steps));
    const lib = join(dir, "src/Lib.antt");
    await Bun.write(lib, (await Bun.file(lib).text()) + "pub mod Scenario\n");
    return run([config.anttBin, "nf", "src/Scenario.antt", "scenario"], dir);
  });
  if (result.exitCode !== 0) throw new Error(`antt nf failed: ${result.stdout.slice(0, 500)}`);
  return { input, steps, ms: result.ms, trace: parseTrace(result.stdout) };
}
