import { AXES, Cell, LAYER, MOVES, NX, NY, NZ, offset, xOf, yOf, zOf } from "./grid";
import { hunger, nestTarget } from "./colony";
import { dist2, reachFood, smellFood } from "./foods";
import { FAR } from "./nav";
import { HARDNESS } from "./soil";
import type { Ant, Colony } from "./types";
import type { World } from "./world";

const PATIENCE = 70;
const NONE = { kind: "none" } as const;

function candidates(w: World, i: number): number[] {
  const out: number[] = [];
  for (const o of MOVES) {
    const n = offset(i, o);
    if (n >= 0 && w.soil.walkable(n)) out.push(n);
  }
  return out;
}

function moveTo(a: Ant, n: number): void {
  if (n < 0) return;
  a.prev = a.cell;
  a.next = n;
  a.hx = xOf(n) - xOf(a.cell);
  a.hy = yOf(n) - yOf(a.cell);
  a.hz = zOf(n) - zOf(a.cell);
}

function weighted(w: World, list: readonly number[], weight: (n: number) => number): number {
  let total = 0;
  const ws = list.map((n) => {
    const v = Math.max(0, weight(n));
    total += v;
    return v;
  });
  if (total <= 0) return list[Math.floor(w.rng() * list.length)] ?? -1;
  let r = w.rng() * total;
  for (let k = 0; k < list.length; k++) {
    r -= ws[k] ?? 0;
    if (r <= 0) return list[k] ?? -1;
  }
  return list[list.length - 1] ?? -1;
}

function downhill(w: World, list: readonly number[], field: Uint16Array, current: number, noise: number): number {
  if (w.rng() < noise) {
    const ok = list.filter((n) => (field[n] ?? FAR) <= current);
    if (ok.length > 0) return ok[Math.floor(w.rng() * ok.length)] ?? -1;
  }
  let best = FAR;
  let picks: number[] = [];
  for (const n of list) {
    const d = field[n] ?? FAR;
    if (d < best) {
      best = d;
      picks = [n];
    } else if (d === best) {
      picks.push(n);
    }
  }
  if (best === FAR) return list[Math.floor(w.rng() * list.length)] ?? -1;
  return picks[Math.floor(w.rng() * picks.length)] ?? -1;
}

function wander(w: World, a: Ant, list: readonly number[], extra: (n: number) => number): number {
  const here = a.cell;
  return weighted(w, list, (n) => {
    const dot = (xOf(n) - xOf(here)) * a.hx + (zOf(n) - zOf(here)) * a.hz;
    let v = dot > 0 ? 3 : dot < 0 ? 0.35 : 1;
    if (n === a.prev) v *= 0.15;
    return v * extra(n);
  });
}

export function assignTask(a: Ant, col: Colony, w: World): void {
  const sp = col.species;
  const weatherFactor = w.weather === "rain" ? 0.35 : w.weather === "snow" ? 0.15 : 1;
  const h = hunger(col) * weatherFactor;
  const target = nestTarget(col);
  const need = Math.max(0, Math.min(1, (target - col.excavated) / (target * 0.25)));
  const pf = (h * h) / (h * h + a.thrForage * a.thrForage);
  const pd = need === 0 ? 0 : (sp.dig * need * need) / (need * need + a.thrDig * a.thrDig);
  a.timer = 0;
  a.steps = 0;
  a.haulGoal = 3 + Math.floor(w.rng() * 6);
  if (w.rng() < pf) a.task = "forage";
  else if (w.rng() < pd) a.task = "dig";
  else a.task = "nurse";
}

function arrive(a: Ant, col: Colony, w: World): void {
  if (a.carry.kind === "food") {
    col.food += a.carry.amount;
    col.stats.gathered += a.carry.amount;
  }
  a.carry = NONE;
  assignTask(a, col, w);
}

function enterNest(a: Ant, col: Colony, w: World, list: readonly number[]): void {
  const d = col.home[a.cell] ?? FAR;
  moveTo(a, d === FAR ? (list[Math.floor(w.rng() * list.length)] ?? -1) : downhill(w, list, col.home, d, 0.1));
}

function goHome(a: Ant, col: Colony, w: World): void {
  const here = a.cell;
  const d = col.home[here] ?? FAR;
  if (d <= 1) {
    arrive(a, col, w);
    return;
  }
  const list = candidates(w, here);
  if (list.length === 0) return;
  if (a.carry.kind === "food" && !w.soil.covered(here)) col.pher[here] = Math.min(10, (col.pher[here] ?? 0) + 1);
  if (d === FAR) {
    moveTo(a, wander(w, a, list, () => 1));
    return;
  }
  moveTo(a, downhill(w, list, col.home, d, 0.08));
}

function forage(a: Ant, col: Colony, w: World): void {
  const sp = col.species;
  const soil = w.soil;
  const here = a.cell;
  if (a.timer > PATIENCE) {
    a.task = "return";
    goHome(a, col, w);
    return;
  }
  const list = candidates(w, here);
  if (list.length === 0) return;
  if (soil.covered(here)) {
    moveTo(a, downhill(w, list, w.exit, w.exit[here] ?? FAR, 0.15));
    return;
  }
  const food = reachFood(w.foods, here, sp);
  if (food) {
    const take = Math.min(sp.load, food.amount);
    food.amount -= take;
    a.carry = { kind: "food", food: food.kind, amount: take };
    a.task = "return";
    a.timer = 0;
    goHome(a, col, w);
    return;
  }
  if (w.weather !== "clear" && w.rng() < (w.weather === "rain" ? 0.04 : 0.08)) {
    a.task = "return";
    goHome(a, col, w);
    return;
  }
  const target = smellFood(w.foods, here, sp, 12);
  moveTo(a, wander(w, a, list, (n) => {
    let v = soil.covered(n) ? 0.03 : 1;
    v *= 1 + Math.min(col.pher[n] ?? 0, 8) * 1.2;
    if (target && dist2(n, target.cell) < dist2(here, target.cell)) v *= 6;
    return v;
  }));
}

function tryDig(a: Ant, col: Colony, w: World): boolean {
  const soil = w.soil;
  const sp = col.species;
  const opts: [number, number][] = [];
  let total = 0;
  for (const o of AXES) {
    const n = offset(a.cell, o);
    if (n < 0 || !soil.isSolid(n)) continue;
    const cell = soil.cells[n] ?? Cell.Bedrock;
    const hard = HARDNESS[cell] ?? 1;
    const ny = yOf(n);
    if (hard >= 1 || ny < 1 || ny >= soil.ground(xOf(n), zOf(n)) - 2) continue;
    let weight = sp.dig * (1 - hard);
    if (o[1] < 0) weight *= 1.3;
    if (o[1] > 0) weight *= 0.25;
    if (o[2] < 0) weight *= 1.6;
    if (o[2] > 0) weight *= 0.45;
    const nx = xOf(n);
    const nz = zOf(n);
    if (nx === 0 || nx === NX - 1 || nz === 0 || nz === NZ - 1) weight *= 2;
    if (w.weather === "rain") weight *= 1.2;
    opts.push([n, weight]);
    total += weight;
  }
  if (opts.length === 0 || w.rng() > Math.min(0.9, total * 0.25)) return false;
  let r = w.rng() * total;
  let chosen = opts[0]?.[0] ?? -1;
  for (const [n, weight] of opts) {
    r -= weight;
    if (r <= 0) {
      chosen = n;
      break;
    }
  }
  const cell = soil.cells[chosen] ?? Cell.Loam;
  soil.set(chosen, Cell.Air);
  col.excavated++;
  a.carry = { kind: "soil", cell };
  a.task = "haul";
  a.timer = 0;
  a.steps = 0;
  return true;
}

function dig(a: Ant, col: Colony, w: World): void {
  const soil = w.soil;
  const here = a.cell;
  const list = candidates(w, here);
  if (!soil.covered(here) || (col.home[here] ?? FAR) === FAR) {
    if (list.length > 0) enterNest(a, col, w, list);
    return;
  }
  if (a.timer > 45 || col.excavated >= nestTarget(col)) {
    assignTask(a, col, w);
    return;
  }
  if (tryDig(a, col, w)) return;
  if (list.length === 0) return;
  const d = col.home[here] ?? 0;
  moveTo(a, weighted(w, list, (n) => {
    if (!soil.covered(n)) return 0.01;
    const deeper = (col.home[n] ?? 0) > d ? 3.5 : 1;
    return deeper * (n === a.prev ? 0.3 : 1);
  }));
}

function canDrop(a: Ant, w: World): boolean {
  const soil = w.soil;
  const here = a.cell;
  const y = yOf(here);
  if (y < 1 || y + 1 >= NY - 3) return false;
  if (!soil.isSolid(here - LAYER) || !soil.isAir(here + LAYER)) return false;
  for (const o of MOVES) {
    if (o[1] !== 0) continue;
    const n = offset(here, o);
    if (n >= 0 && soil.isAir(n) && soil.isAir(n - LAYER)) return false;
  }
  return !w.foods.some((f) => dist2(f.cell, here) <= 2);
}

function haul(a: Ant, col: Colony, w: World): void {
  const soil = w.soil;
  const here = a.cell;
  if (a.timer > 40) {
    a.carry = NONE;
    assignTask(a, col, w);
    return;
  }
  const list = candidates(w, here);
  if (list.length === 0) return;
  if (soil.covered(here)) {
    moveTo(a, downhill(w, list, w.exit, w.exit[here] ?? FAR, 0.1));
    return;
  }
  a.steps++;
  if (a.steps >= a.haulGoal && canDrop(a, w)) {
    soil.set(here, Cell.Mound);
    const up = here + LAYER;
    a.cell = up;
    a.next = up;
    a.prev = up;
    a.y = yOf(up);
    a.carry = NONE;
    assignTask(a, col, w);
    return;
  }
  moveTo(a, wander(w, a, list, (n) => (soil.covered(n) ? 0.02 : 1)));
}

function nurse(a: Ant, col: Colony, w: World): void {
  const soil = w.soil;
  const here = a.cell;
  const list = candidates(w, here);
  if (list.length === 0) return;
  if (!soil.covered(here) || (col.home[here] ?? FAR) === FAR) {
    enterNest(a, col, w, list);
    return;
  }
  if (a.timer > 12) {
    assignTask(a, col, w);
    return;
  }
  moveTo(a, weighted(w, list, (n) => {
    if (!soil.covered(n)) return 0.01;
    return ((col.home[n] ?? FAR) <= 6 ? 3 : 0.5) * (n === a.prev ? 0.3 : 1);
  }));
}

function swim(a: Ant, w: World): void {
  const soil = w.soil;
  const up = offset(a.cell, [0, 1, 0]);
  if (up >= 0 && !soil.isSolid(up)) {
    moveTo(a, up);
    return;
  }
  const open: number[] = [];
  for (const o of MOVES) {
    const n = offset(a.cell, o);
    if (n >= 0 && !soil.isSolid(n)) open.push(n);
  }
  const dry = open.filter((n) => !soil.isWater(n));
  const pool = dry.length > 0 ? dry : open;
  moveTo(a, pool[Math.floor(w.rng() * pool.length)] ?? -1);
}

export function decide(a: Ant, col: Colony, w: World): void {
  if (w.soil.isWater(a.cell)) {
    swim(a, w);
    return;
  }
  switch (a.task) {
    case "forage":
      return forage(a, col, w);
    case "return":
      return goHome(a, col, w);
    case "dig":
      return dig(a, col, w);
    case "haul":
      return haul(a, col, w);
    case "nurse":
      return nurse(a, col, w);
    default: {
      const unreachable: never = a.task;
      return unreachable;
    }
  }
}
