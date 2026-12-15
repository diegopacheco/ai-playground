import type { FoodKind, Species } from "./species";

export type Task = "forage" | "return" | "dig" | "haul" | "nurse";

export type Carry =
  | { readonly kind: "none" }
  | { readonly kind: "soil"; readonly cell: number }
  | { readonly kind: "food"; readonly food: FoodKind; readonly amount: number };

export type Ant = {
  readonly id: number;
  readonly colony: number;
  readonly queen: boolean;
  task: Task;
  cell: number;
  next: number;
  prev: number;
  x: number;
  y: number;
  z: number;
  hx: number;
  hy: number;
  hz: number;
  hp: number;
  age: number;
  readonly lifespan: number;
  carry: Carry;
  timer: number;
  steps: number;
  haulGoal: number;
  fight: number;
  alive: boolean;
  readonly thrDig: number;
  readonly thrForage: number;
};

export type FoodSource = "drop" | "plant" | "corpse";

export type FoodItem = {
  readonly id: number;
  readonly kind: FoodKind;
  readonly cell: number;
  amount: number;
  readonly max: number;
  readonly source: FoodSource;
  readonly regen: number;
};

export type ColonyStats = {
  born: number;
  gathered: number;
  starved: number;
  eaten: number;
  drowned: number;
  killed: number;
  aged: number;
};

export type Colony = {
  readonly id: number;
  readonly species: Species;
  readonly queen: Ant;
  readonly chamber: readonly number[];
  readonly entranceX: number;
  food: number;
  brood: number[];
  excavated: number;
  layTimer: number;
  starveTimer: number;
  population: number;
  readonly home: Uint16Array;
  readonly pher: Float32Array;
  readonly history: number[];
  readonly stats: ColonyStats;
};

export const WEATHERS = ["clear", "rain", "snow"] as const;
export type Weather = (typeof WEATHERS)[number];

export type DeathCause = "eaten" | "drowned" | "killed" | "aged" | "starved";
