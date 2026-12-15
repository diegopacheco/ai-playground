import { Cell, NX, NY, NZ, idx } from "./grid";
import { hash, type Rng } from "./rng";
import type { Soil } from "./soil";

export const TERRAINS = ["flat", "hills", "valley"] as const;
export type Terrain = (typeof TERRAINS)[number];

export const WATER_MODES = ["none", "pond", "stream"] as const;
export type WaterMode = (typeof WATER_MODES)[number];

export const BASE_GROUND = 40;

export function groundHeight(x: number, z: number, terrain: Terrain): number {
  switch (terrain) {
    case "flat":
      return BASE_GROUND;
    case "hills":
      return BASE_GROUND + Math.round(3 * Math.sin(x * 0.09) + 1.5 * Math.sin(z * 0.35 + x * 0.05));
    case "valley":
      return BASE_GROUND + 2 - Math.round(6 * Math.exp(-(((x - NX * 0.62) / 12) ** 2)));
    default: {
      const unreachable: never = terrain;
      return unreachable;
    }
  }
}

type Lens = { readonly x: number; readonly y: number; readonly z: number; readonly r: number; readonly cell: number };

function layerAt(x: number, y: number, z: number, h: number, seed: number, lenses: readonly Lens[]): number {
  if (y < 2 + Math.round(hash(x, 0, z, seed) * 1.5)) return Cell.Bedrock;
  if (y >= h - 3) return Cell.Topsoil;
  for (const l of lenses) {
    const dx = (x - l.x) / l.r;
    const dy = (y - l.y) / (l.r * 0.45);
    const dz = (z - l.z) / l.r;
    if (dx * dx + dy * dy + dz * dz < 1) return l.cell;
  }
  if (y < 7 + 1.5 * Math.sin(x * 0.13 + seed) + Math.sin(z * 0.4)) return Cell.Gravel;
  if (y < 15 + 2 * Math.sin(x * 0.07 + 1 + seed) + Math.cos(z * 0.3)) {
    return hash(x, y, z, seed + 1) > 0.97 ? Cell.Gravel : Cell.Clay;
  }
  if (y < 22 + 2 * Math.sin(x * 0.11 + 2 + seed)) return Cell.Sand;
  return hash(x, y, z, seed + 2) > 0.985 ? Cell.Gravel : Cell.Loam;
}

function carveBasin(soil: Soil, inBasin: (x: number, z: number) => number, terrain: Terrain): void {
  for (let x = 0; x < NX; x++) {
    for (let z = 0; z < NZ; z++) {
      const depth = inBasin(x, z);
      if (depth <= 0) continue;
      const h = groundHeight(x, z, terrain);
      const floor = h - depth;
      for (let y = floor; y < h; y++) soil.cells[idx(x, y, z)] = y < h - 1 ? Cell.Water : Cell.Air;
      soil.cells[idx(x, floor - 1, z)] = Cell.Clay;
    }
  }
}

function pondDepth(x: number, z: number): number {
  const dx = (x - NX * 0.74) / 13;
  const dz = (z - 14.5) / 5.5;
  const r = dx * dx + dz * dz;
  return r < 1 ? 2 + Math.round(4 * (1 - r)) : 0;
}

function streamDepth(_x: number, z: number): number {
  return z >= 14 && z <= 18 ? (z === 14 || z === 18 ? 2 : 4) : 0;
}

export function generate(soil: Soil, terrain: Terrain, water: WaterMode, rng: Rng): void {
  const seed = Math.floor(rng() * 100000);
  const lenses: Lens[] = [];
  for (let i = 0; i < 5; i++) {
    lenses.push({ x: rng() * NX, y: 16 + rng() * 14, z: rng() * NZ, r: 4 + rng() * 6, cell: i % 2 === 0 ? Cell.Sand : Cell.Clay });
  }
  soil.cells.fill(Cell.Air);
  for (let x = 0; x < NX; x++) {
    for (let z = 0; z < NZ; z++) {
      const h = Math.min(NY - 6, groundHeight(x, z, terrain));
      for (let y = 0; y < h; y++) soil.cells[idx(x, y, z)] = layerAt(x, y, z, h, seed, lenses);
    }
  }
  if (water === "pond") carveBasin(soil, pondDepth, terrain);
  if (water === "stream") carveBasin(soil, streamDepth, terrain);
  soil.refreshAll();
}
