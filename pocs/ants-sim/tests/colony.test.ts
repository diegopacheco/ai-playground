import { describe, expect, test } from "bun:test";
import { assignTask } from "../src/sim/behavior";
import { EGG_COST, lifecycle, nestTarget } from "../src/sim/colony";
import { makeSim, run } from "./helpers";

describe("colony life", () => {
  test("a starving colony loses workers because upkeep is paid in food", () => {
    const sim = makeSim();
    const col = sim.colonies[0]!;
    col.food = 0;
    col.population = 40;
    const result = lifecycle(col, 1.1, 400);
    expect(result.starve).toBeGreaterThan(0);
  });

  test("the queen turns stored food into brood that hatches into workers", () => {
    const sim = makeSim();
    const col = sim.colonies[0]!;
    col.food = 100;
    col.layTimer = 0;
    lifecycle(col, 0.01, 400);
    expect(col.brood.length).toBe(1);
    expect(col.food).toBeLessThan(100 - EGG_COST + 0.01);
    const hatch = lifecycle(col, col.species.devTime + 1, 400);
    expect(hatch.hatched).toBe(1);
  });

  test("the queen stops laying at the population cap so the tank never overflows", () => {
    const sim = makeSim();
    const col = sim.colonies[0]!;
    col.food = 100;
    col.population = 50;
    col.layTimer = 0;
    lifecycle(col, 0.01, 50);
    expect(col.brood.length).toBe(0);
  });
});

describe("task allocation by response thresholds", () => {
  test("no ant chooses to dig once the nest reaches the size the population needs", () => {
    const sim = makeSim();
    const col = sim.colonies[0]!;
    col.excavated = nestTarget(col) + 10;
    for (const a of sim.ants) {
      assignTask(a, col, sim.world);
      expect(a.task).not.toBe("dig");
    }
  });

  test("a hungry colony sends more foragers than a well fed one", () => {
    const sim = makeSim();
    const col = sim.colonies[0]!;
    const count = (food: number) => {
      col.food = food;
      let n = 0;
      for (let k = 0; k < 20; k++) for (const a of sim.ants) {
        assignTask(a, col, sim.world);
        if (a.task === "forage") n++;
      }
      return n;
    };
    expect(count(0)).toBeGreaterThan(count(500) * 1.5);
  });
});

describe("whole colony", () => {
  test("foragers find dropped food and carry it home", () => {
    const sim = makeSim();
    for (let k = 0; k < 6; k++) sim.dropFood("sugar");
    run(sim, 2400);
    expect(sim.colonies[0]!.stats.gathered).toBeGreaterThan(5);
  });

  test("diggers enlarge the nest and pile the soil on the surface as a mound", () => {
    const sim = makeSim();
    const col = sim.colonies[0]!;
    const before = col.excavated;
    let mounds = 0;
    run(sim, 2400);
    for (const c of sim.soil.cells) if (c === 8) mounds++;
    expect(col.excavated).toBeGreaterThan(before);
    expect(mounds).toBeGreaterThan(0);
  });
});
