import { CELLS, Cell, MOVES, NX, NY, NZ, idx, inBounds, xOf, yOf, zOf } from "./grid";
import type { Soil } from "./soil";

export const FAR = 65535;

export function computeWalk(soil: Soil, walk: Uint8Array): void {
  for (let i = 0; i < CELLS; i++) walk[i] = soil.cells[i] === Cell.Air && soil.hasSolidNeighbor(i) ? 1 : 0;
}

export function surfaceSources(soil: Soil, walk: Uint8Array): number[] {
  const out: number[] = [];
  for (let x = 0; x < NX; x++) {
    for (let z = 0; z < NZ; z++) {
      const y = soil.ground(x, z);
      if (y >= NY) continue;
      const i = idx(x, y, z);
      if (walk[i] === 1) out.push(i);
    }
  }
  return out;
}

export function bfs(walk: Uint8Array, sources: readonly number[], dist: Uint16Array, queue: Int32Array): void {
  dist.fill(FAR);
  let head = 0;
  let tail = 0;
  for (const s of sources) {
    if (walk[s] === 1 && dist[s] === FAR) {
      dist[s] = 0;
      queue[tail++] = s;
    }
  }
  while (head < tail) {
    const i = queue[head++] ?? 0;
    const x = xOf(i);
    const y = yOf(i);
    const z = zOf(i);
    const d = (dist[i] ?? 0) + 1;
    for (const o of MOVES) {
      const nx = x + o[0];
      const ny = y + o[1];
      const nz = z + o[2];
      if (!inBounds(nx, ny, nz)) continue;
      const n = idx(nx, ny, nz);
      if (walk[n] === 1 && dist[n] === FAR) {
        dist[n] = d;
        queue[tail++] = n;
      }
    }
  }
}
