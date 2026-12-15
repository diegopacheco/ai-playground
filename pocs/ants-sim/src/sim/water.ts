import { Cell, LAYER, NX, NY, NZ, idx } from "./grid";
import type { Rng } from "./rng";
import { SOAK, type Soil } from "./soil";

const SIDES: readonly (readonly [number, number])[] = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];

export const MAX_WATER = 9000;

export function flowWater(soil: Soil, rng: Rng, stamp: Uint32Array, tick: number): void {
  const cells = soil.cells;
  for (let y = 1; y < NY; y++) {
    for (let z = 0; z < NZ; z++) {
      for (let x = 0; x < NX; x++) {
        const i = idx(x, y, z);
        if (cells[i] !== Cell.Water || stamp[i] === tick) continue;
        const below = i - LAYER;
        const under = cells[below] ?? 0;
        if (under === Cell.Air) {
          soil.set(i, Cell.Air);
          soil.set(below, Cell.Water);
          stamp[below] = tick;
          continue;
        }
        if (under >= Cell.Topsoil && rng() < (SOAK[under] ?? 0)) {
          soil.set(i, Cell.Air);
          continue;
        }
        if (rng() > 0.6) continue;
        const side = SIDES[Math.floor(rng() * 4)] ?? [1, 0];
        const nx = x + side[0];
        const nz = z + side[1];
        if (nx < 0 || nx >= NX || nz < 0 || nz >= NZ) continue;
        const n = idx(nx, y, nz);
        if (cells[n] !== Cell.Air) continue;
        soil.set(i, Cell.Air);
        soil.set(n, Cell.Water);
        stamp[n] = tick;
      }
    }
  }
}

export function addRain(soil: Soil, rng: Rng, drops: number): void {
  for (let k = 0; k < drops && soil.waterCount < MAX_WATER; k++) {
    const x = Math.floor(rng() * NX);
    const z = Math.floor(rng() * NZ);
    let y = soil.ground(x, z);
    while (y < NY && soil.cells[idx(x, y, z)] === Cell.Water) y++;
    if (y < NY) soil.set(idx(x, y, z), Cell.Water);
  }
}

export function evaporate(soil: Soil, rng: Rng, baseline: number, tries: number): void {
  if (soil.waterCount <= baseline) return;
  for (let k = 0; k < tries; k++) {
    const x = Math.floor(rng() * NX);
    const z = Math.floor(rng() * NZ);
    for (let y = NY - 1; y > 0; y--) {
      const i = idx(x, y, z);
      const c = soil.cells[i];
      if (c === Cell.Water) {
        soil.set(i, Cell.Air);
        break;
      }
      if (c !== Cell.Air) break;
    }
  }
}
