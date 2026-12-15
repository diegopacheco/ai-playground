import { describe, expect, test } from "bun:test";
import { Cell, idx, yOf } from "../src/sim/grid";
import { FAR, bfs, computeWalk } from "../src/sim/nav";
import { createRng } from "../src/sim/rng";
import { Soil } from "../src/sim/soil";
import { MAX_COLONIES, SPECIES_IDS, pickSpecies } from "../src/sim/species";
import { flowWater } from "../src/sim/water";
import { CELLS } from "../src/sim/grid";
import { makeSim, run } from "./helpers";

function box(fill: number): Soil {
  const soil = new Soil();
  for (let x = 0; x < 96; x++) for (let z = 0; z < 20; z++) for (let y = 0; y < 10; y++) soil.cells[idx(x, y, z)] = y === 0 ? Cell.Bedrock : fill;
  soil.refreshAll();
  return soil;
}

describe("species picker", () => {
  test("allows up to six colonies so the tank stays readable", () => {
    expect(pickSpecies(SPECIES_IDS.slice(0, MAX_COLONIES)).length).toBe(6);
    expect(() => pickSpecies(SPECIES_IDS.slice(0, 7))).toThrow();
  });

  test("rejects duplicates and an empty tank", () => {
    expect(() => pickSpecies(["fire", "fire"])).toThrow();
    expect(() => pickSpecies([])).toThrow();
  });
});

describe("soil and water", () => {
  test("bedrock is never dug, so the colony stops at the bottom layer", () => {
    const sim = makeSim({ species: ["leafcutter", "harvester"] });
    const count = () => sim.soil.cells.filter((c) => c === Cell.Bedrock).length;
    const before = count();
    run(sim, 2000);
    expect(count()).toBe(before);
  });

  test("water soaks into sand but pools on clay", () => {
    const rng = createRng(3);
    const stamp = new Uint32Array(CELLS);
    for (const [fill, expectWater] of [[Cell.Sand, false], [Cell.Clay, true]] as const) {
      const soil = box(fill);
      soil.set(idx(10, 10, 5), Cell.Water);
      for (let t = 1; t < 400; t++) flowWater(soil, rng, stamp, t);
      expect(soil.waterCount > 0).toBe(expectWater);
    }
  });

  test("water falls down an open shaft and floods the tunnel below", () => {
    const soil = box(Cell.Clay);
    for (let y = 3; y < 10; y++) soil.set(idx(20, y, 5), Cell.Air);
    soil.set(idx(20, 10, 5), Cell.Water);
    const stamp = new Uint32Array(CELLS);
    const rng = createRng(1);
    for (let t = 1; t < 30; t++) flowWater(soil, rng, stamp, t);
    expect(soil.isWater(idx(20, 3, 5))).toBe(true);
  });

  test("the home field leads an ant from the surface down to the chamber", () => {
    const sim = makeSim();
    const col = sim.colonies[0]!;
    const walk = new Uint8Array(CELLS);
    computeWalk(sim.soil, walk);
    const dist = new Uint16Array(CELLS);
    bfs(walk, col.chamber, dist, new Int32Array(CELLS));
    const x = col.entranceX;
    let start = -1;
    for (let dx = -3; dx <= 3 && start < 0; dx++) {
      const g = sim.soil.ground(x + dx, 1);
      const c = idx(x + dx, g, 1);
      if (dist[c] !== FAR && g >= 30) start = c;
    }
    expect(start).toBeGreaterThan(-1);
    expect(dist[start]).toBeGreaterThan(5);
    expect(yOf(start)).toBeGreaterThan(yOf(col.chamber[0]!));
  });
});

describe("predators", () => {
  test("aggressive fire ants wear a spider down, timid garden ants do not", () => {
    const hpAfter = (species: "fire" | "garden") => {
      const sim = makeSim({ species: [species], seed: 11 });
      sim.autoFood = false;
      for (let k = 0; k < 8; k++) sim.dropFood("cricket");
      sim.spawnPredator("spider");
      const spider = sim.predators[0]!;
      spider.hp = 1e6;
      run(sim, 1500);
      return spider.hp;
    };
    expect(hpAfter("fire")).toBeLessThan(1e6);
    expect(hpAfter("garden")).toBe(1e6);
  });

  test("a spider eats ants on the surface", () => {
    const sim = makeSim({ species: ["garden"], seed: 5 });
    for (let k = 0; k < 6; k++) sim.dropFood("sugar");
    sim.spawnPredator("spider");
    sim.predators[0]!.hp = 1e6;
    run(sim, 2400);
    expect(sim.colonies[0]!.stats.eaten).toBeGreaterThan(0);
  });
});
