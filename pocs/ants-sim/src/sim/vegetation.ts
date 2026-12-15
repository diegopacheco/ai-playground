import { NX, NZ, idx } from "./grid";
import { makeFood, nearEntrance, surfaceCell } from "./foods";
import type { Rng } from "./rng";
import type { Soil } from "./soil";
import type { FoodItem } from "./types";

export const BIOMES = ["meadow", "forest", "desert", "jungle"] as const;
export type Biome = (typeof BIOMES)[number];

export const PLANT_KINDS = ["grass", "flower", "tree", "pine", "bush", "cactus", "mushroom", "fern", "shrub", "rock"] as const;
export type PlantKind = (typeof PLANT_KINDS)[number];

export type Plant = {
  readonly id: number;
  readonly kind: PlantKind;
  readonly x: number;
  readonly z: number;
  readonly scale: number;
  readonly rot: number;
};

const FLORA: Readonly<Record<Biome, readonly (readonly [PlantKind, number])[]>> = {
  meadow: [["grass", 6], ["flower", 3], ["bush", 1], ["tree", 0.6], ["rock", 0.8]],
  forest: [["pine", 2], ["tree", 1.5], ["fern", 3], ["mushroom", 2], ["bush", 1], ["rock", 0.6]],
  desert: [["cactus", 2], ["shrub", 3], ["rock", 2], ["grass", 0.6]],
  jungle: [["fern", 4], ["tree", 2], ["bush", 3], ["flower", 2], ["grass", 2], ["mushroom", 0.6]],
};

const COUNT: Readonly<Record<Biome, number>> = { meadow: 70, forest: 55, desert: 32, jungle: 85 };
const TALL: ReadonlySet<PlantKind> = new Set(["tree", "pine", "cactus"]);
const LEAFY: ReadonlySet<PlantKind> = new Set(["grass", "flower", "tree", "bush", "fern"]);
const LEAF_AMOUNT = 20;

function pickKind(biome: Biome, rng: Rng): PlantKind {
  const table = FLORA[biome];
  const total = table.reduce((s, [, w]) => s + w, 0);
  let r = rng() * total;
  for (const [kind, w] of table) {
    r -= w;
    if (r <= 0) return kind;
  }
  return table[0]?.[0] ?? "grass";
}

export function growPlants(soil: Soil, biome: Biome, rng: Rng, entrances: readonly number[], nextId: () => number): { readonly plants: Plant[]; readonly foods: FoodItem[] } {
  const plants: Plant[] = [];
  const foods: FoodItem[] = [];
  for (let k = 0; k < COUNT[biome] * 3 && plants.length < COUNT[biome]; k++) {
    const kind = pickKind(biome, rng);
    const tall = TALL.has(kind);
    const x = 1 + Math.floor(rng() * (NX - 2));
    const z = tall ? 9 + Math.floor(rng() * (NZ - 10)) : 1 + Math.floor(rng() * (NZ - 2));
    if (nearEntrance(x, z, entrances, 5)) continue;
    if (plants.some((p) => Math.abs(p.x - x) < (tall ? 6 : 2) && Math.abs(p.z - z) < (tall ? 6 : 2) && (tall || TALL.has(p.kind) ? true : rng() < 0.6))) continue;
    const cell = surfaceCell(soil, x, z);
    if (cell < 0) continue;
    plants.push({ id: nextId(), kind, x, z, scale: 0.75 + rng() * 0.5, rot: rng() * Math.PI * 2 });
    if (LEAFY.has(kind)) foods.push(makeFood(nextId(), "leaf", idx(x, soil.ground(x, z), z), "plant", LEAF_AMOUNT));
  }
  return { plants, foods };
}
