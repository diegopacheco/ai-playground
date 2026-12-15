import { CELLS, Cell, NX, idx, xOf, yOf, zOf } from "./grid";
import { FAR } from "./nav";
import type { Rng } from "./rng";
import type { Soil } from "./soil";
import type { Species } from "./species";
import type { Ant, Colony } from "./types";

export const START_WORKERS = 18;
export const START_FOOD = 25;
export const EGG_COST = 1.4;
export const WORKER_UPKEEP = 0.004;
export const BROOD_UPKEEP = 0.003;

export function nestTarget(colony: Colony): number {
  return 30 + colony.population * colony.species.nestPerAnt;
}

export function newAnt(id: number, colony: number, cell: number, sp: Species, rng: Rng, queen: boolean): Ant {
  return {
    id, colony, queen, task: "nurse", cell, next: cell, prev: cell,
    x: xOf(cell) + 0.5, y: yOf(cell), z: zOf(cell) + 0.5,
    hx: rng() - 0.5, hy: 0, hz: rng() - 0.5,
    hp: queen ? sp.hp * 6 : sp.hp, age: queen ? 0 : rng() * sp.lifespan * 0.3,
    lifespan: queen ? Number.POSITIVE_INFINITY : sp.lifespan * (0.75 + rng() * 0.5),
    carry: { kind: "none" }, timer: 0, steps: 0, haulGoal: 4, fight: 0, alive: true,
    thrDig: 0.15 + rng() * 0.6, thrForage: 0.1 + rng() * 0.6,
  };
}

function carve(soil: Soil, x: number, y: number, z: number, out: number[]): void {
  const i = idx(x, y, z);
  if (soil.isSolid(i) && soil.cells[i] !== Cell.Bedrock) {
    soil.set(i, Cell.Air);
    out.push(i);
  }
}

export function digNest(soil: Soil, entranceX: number): { readonly chamber: number[]; readonly dug: number } {
  const z = 0;
  const ground = soil.ground(entranceX, z);
  const chamberY = Math.max(4, ground - 14);
  const dug: number[] = [];
  const sway = (y: number) => entranceX + Math.round(2 * Math.sin(y * 0.45));
  for (let y = chamberY + 2; y < ground; y++) {
    carve(soil, sway(y), y, z, dug);
    carve(soil, sway(y + 1), y, z, dug);
  }
  const chamber: number[] = [];
  for (let x = entranceX - 3; x <= entranceX + 3; x++) {
    for (let cz = 0; cz <= 2; cz++) {
      for (let y = chamberY; y <= chamberY + 1; y++) {
        if (x < 0 || x >= NX) continue;
        carve(soil, x, y, cz, dug);
        if (y === chamberY) chamber.push(idx(x, y, cz));
      }
    }
  }
  for (let y = chamberY; y <= chamberY + 2; y++) carve(soil, sway(chamberY + 2), y, z, dug);
  return { chamber, dug: dug.length };
}

export function createColony(id: number, sp: Species, soil: Soil, entranceX: number, rng: Rng, nextId: () => number): { readonly colony: Colony; readonly workers: Ant[] } {
  const { chamber, dug } = digNest(soil, entranceX);
  const queenCell = chamber[Math.floor(chamber.length / 2)] ?? 0;
  const queen = newAnt(nextId(), id, queenCell, sp, rng, true);
  const colony: Colony = {
    id, species: sp, queen, chamber, entranceX, food: START_FOOD, brood: [], excavated: dug,
    layTimer: sp.layInterval, starveTimer: 0, population: START_WORKERS,
    home: new Uint16Array(CELLS).fill(FAR), pher: new Float32Array(CELLS), history: [],
    stats: { born: 0, gathered: 0, starved: 0, eaten: 0, drowned: 0, killed: 0, aged: 0 },
  };
  const workers: Ant[] = [];
  for (let k = 0; k < START_WORKERS; k++) {
    workers.push(newAnt(nextId(), id, chamber[Math.floor(rng() * chamber.length)] ?? queenCell, sp, rng, false));
  }
  return { colony, workers };
}

export function hunger(colony: Colony): number {
  return Math.min(1, Math.max(0.12, 1 - colony.food / (colony.population * 1.5 + 12)));
}

export type LifeResult = { readonly hatched: number; readonly starve: number };

export function lifecycle(colony: Colony, dt: number, cap: number): LifeResult {
  const sp = colony.species;
  colony.food -= (colony.population * WORKER_UPKEEP + colony.brood.length * BROOD_UPKEEP) * dt;
  let starve = 0;
  if (colony.food < 0) {
    colony.food = 0;
    colony.starveTimer += dt;
    if (colony.starveTimer >= 1) {
      colony.starveTimer = 0;
      starve = Math.max(1, Math.floor(colony.population * 0.03));
    }
  } else {
    colony.starveTimer = 0;
  }
  let hatched = 0;
  colony.brood = colony.brood.map((t) => t - dt).filter((t) => {
    if (t > 0) return true;
    hatched++;
    return false;
  });
  if (colony.queen.alive) {
    colony.layTimer -= dt;
    if (colony.layTimer <= 0) {
      colony.layTimer = sp.layInterval;
      if (colony.food >= EGG_COST && colony.population + colony.brood.length < cap) {
        colony.food -= EGG_COST;
        colony.brood.push(sp.devTime);
      }
    }
  }
  return { hatched, starve };
}
