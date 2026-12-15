import { Cell, NX, NY, NZ, idx, xOf, yOf, zOf } from "./grid";
import type { Rng } from "./rng";
import type { Soil } from "./soil";
import type { FoodKind, Species } from "./species";
import type { FoodItem } from "./types";

export const FOOD_AMOUNT: Readonly<Record<FoodKind, number>> = { sugar: 60, apple: 80, seeds: 50, cricket: 40, leaf: 30, berries: 55 };
export const MAX_DROPS = 30;
const MIN_PREF = 0.15;

export function surfaceCell(soil: Soil, x: number, z: number): number {
  const y = soil.ground(x, z);
  if (y <= 0 || y >= NY - 1) return -1;
  const i = idx(x, y, z);
  return soil.cells[i] === Cell.Air && soil.isSolid(i - NX * NZ) ? i : -1;
}

export function nearEntrance(x: number, z: number, entrances: readonly number[], radius: number): boolean {
  return z < radius && entrances.some((e) => Math.abs(e - x) < radius + 1);
}

export function randomSurfaceCell(soil: Soil, rng: Rng, entrances: readonly number[], margin: number, zMin = 0): number {
  for (let tries = 0; tries < 60; tries++) {
    const x = 2 + Math.floor(rng() * (NX - 4));
    const z = zMin + Math.floor(rng() * (NZ - zMin));
    if (nearEntrance(x, z, entrances, margin)) continue;
    const c = surfaceCell(soil, x, z);
    if (c >= 0) return c;
  }
  return -1;
}

export function makeFood(id: number, kind: FoodKind, cell: number, source: FoodItem["source"], amount = FOOD_AMOUNT[kind]): FoodItem {
  return { id, kind, cell, amount, max: amount, source, regen: source === "plant" ? 0.12 : 0 };
}

function close(a: number, b: number): boolean {
  return Math.abs(xOf(a) - xOf(b)) <= 1 && Math.abs(zOf(a) - zOf(b)) <= 1 && Math.abs(yOf(a) - yOf(b)) <= 1;
}

export function reachFood(foods: readonly FoodItem[], cell: number, sp: Species): FoodItem | undefined {
  let best: FoodItem | undefined;
  let score = 0;
  for (const f of foods) {
    const pref = sp.prefs[f.kind];
    if (pref < MIN_PREF || f.amount < 0.5 || !close(f.cell, cell)) continue;
    if (pref > score) {
      score = pref;
      best = f;
    }
  }
  return best;
}

export function smellFood(foods: readonly FoodItem[], cell: number, sp: Species, radius: number): FoodItem | undefined {
  let best: FoodItem | undefined;
  let score = 0;
  const x = xOf(cell);
  const z = zOf(cell);
  const y = yOf(cell);
  for (const f of foods) {
    const pref = sp.prefs[f.kind];
    if (pref < MIN_PREF || f.amount < 0.5) continue;
    const dx = xOf(f.cell) - x;
    const dz = zOf(f.cell) - z;
    const d = Math.sqrt(dx * dx + dz * dz);
    if (d > radius || Math.abs(yOf(f.cell) - y) > 6) continue;
    const s = pref / (1 + d);
    if (s > score) {
      score = s;
      best = f;
    }
  }
  return best;
}

export function dist2(a: number, b: number): number {
  const dx = xOf(a) - xOf(b);
  const dz = zOf(a) - zOf(b);
  const dy = yOf(a) - yOf(b);
  return dx * dx + dz * dz + dy * dy;
}
