import { Cell, NX, NZ, idx } from "./grid";
import type { Ant } from "./types";
import type { World } from "./world";

export const PREDATOR_KINDS = ["spider", "beetle", "lizard", "antlion"] as const;
export type PredatorKind = (typeof PREDATOR_KINDS)[number];

export type PredatorSpec = {
  readonly name: string;
  readonly hp: number;
  readonly speed: number;
  readonly range: number;
  readonly reach: number;
  readonly cooldown: number;
  readonly lifetime: number;
  readonly size: number;
};

export const PREDATORS: Readonly<Record<PredatorKind, PredatorSpec>> = {
  spider: { name: "Wolf Spider", hp: 30, speed: 3.2, range: 14, reach: 0.9, cooldown: 2.2, lifetime: 240, size: 1.1 },
  beetle: { name: "Ground Beetle", hp: 45, speed: 1.6, range: 6, reach: 0.8, cooldown: 4, lifetime: 300, size: 0.9 },
  lizard: { name: "Lizard", hp: 90, speed: 5, range: 22, reach: 1.6, cooldown: 1.1, lifetime: 120, size: 2.6 },
  antlion: { name: "Antlion Pit", hp: 25, speed: 0, range: 2.2, reach: 2.2, cooldown: 1.5, lifetime: Number.POSITIVE_INFINITY, size: 1.3 },
};

export type Predator = {
  readonly id: number;
  readonly kind: PredatorKind;
  x: number;
  z: number;
  hx: number;
  hz: number;
  hp: number;
  cooldown: number;
  age: number;
  tx: number;
  tz: number;
  alive: boolean;
  moving: boolean;
};

export function createPredator(id: number, kind: PredatorKind, x: number, z: number): Predator {
  return { id, kind, x, z, hx: 1, hz: 0, hp: PREDATORS[kind].hp, cooldown: 0, age: 0, tx: x, tz: z, alive: true, moving: false };
}

export function onSurface(w: World, a: Ant): boolean {
  return a.alive && !a.queen && !w.soil.covered(a.cell);
}

function nearestPrey(w: World, p: Predator, ants: readonly Ant[], range: number): Ant | undefined {
  let best: Ant | undefined;
  let bd = range * range;
  for (const a of ants) {
    if (!onSurface(w, a)) continue;
    const dx = a.x - p.x;
    const dz = a.z - p.z;
    const d = dx * dx + dz * dz;
    if (d < bd) {
      bd = d;
      best = a;
    }
  }
  return best;
}

function wet(w: World, x: number, z: number): boolean {
  const cx = Math.floor(x);
  const cz = Math.floor(z);
  if (cx < 0 || cx >= NX || cz < 0 || cz >= NZ) return true;
  const y = w.soil.ground(cx, cz);
  return w.soil.cells[idx(cx, y, cz)] === Cell.Water;
}

export function stepPredator(p: Predator, w: World, ants: readonly Ant[], dt: number, kill: (a: Ant) => void): void {
  const spec = PREDATORS[p.kind];
  p.age += dt;
  p.cooldown -= dt;
  p.moving = false;
  if (p.age > spec.lifetime) {
    p.alive = false;
    return;
  }
  if (p.kind === "antlion") {
    const prey = nearestPrey(w, p, ants, spec.range);
    if (prey && p.cooldown <= 0 && w.rng() < 2 * dt) {
      kill(prey);
      p.cooldown = spec.cooldown;
    }
    return;
  }
  if (p.cooldown > 0) return;
  if (p.kind === "beetle") {
    const meal = w.foods.find((f) => f.amount > 0 && Math.hypot((f.cell % NX) + 0.5 - p.x, (Math.floor(f.cell / NX) % NZ) + 0.5 - p.z) < 1.4);
    if (meal) {
      meal.amount = Math.max(0, meal.amount - 2 * dt);
      return;
    }
  }
  const prey = nearestPrey(w, p, ants, spec.range);
  if (prey) {
    p.tx = prey.x;
    p.tz = prey.z;
    if (Math.hypot(prey.x - p.x, prey.z - p.z) < spec.reach) {
      kill(prey);
      p.cooldown = spec.cooldown;
      return;
    }
  } else if (Math.hypot(p.tx - p.x, p.tz - p.z) < 1) {
    p.tx = 3 + w.rng() * (NX - 6);
    p.tz = 2 + w.rng() * (NZ - 4);
  }
  const dx = p.tx - p.x;
  const dz = p.tz - p.z;
  const d = Math.hypot(dx, dz);
  if (d < 0.01) return;
  const step = Math.min(d, spec.speed * dt * (prey ? 1 : 0.5));
  const nx = p.x + (dx / d) * step;
  const nz = p.z + (dz / d) * step;
  if (wet(w, nx, nz)) {
    p.tx = 3 + w.rng() * (NX - 6);
    p.tz = 2 + w.rng() * (NZ - 4);
    return;
  }
  p.x = nx;
  p.z = nz;
  p.hx = dx / d;
  p.hz = dz / d;
  p.moving = true;
}
