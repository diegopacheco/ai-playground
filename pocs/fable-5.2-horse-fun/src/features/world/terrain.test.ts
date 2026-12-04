import { expect, test } from "bun:test";
import { LANDSCAPES, terrainColor, terrainHeight } from "./terrain";

const xs = Array.from({ length: 300 }, (_, i) => i * 7.3);

test("the trail the horse runs on stays gentle in every landscape", () => {
  for (const landscape of LANDSCAPES) {
    for (const x of xs) {
      expect(Math.abs(terrainHeight(landscape, x, 0))).toBeLessThan(1);
      expect(Math.abs(terrainHeight(landscape, x + 1, 0) - terrainHeight(landscape, x, 0))).toBeLessThan(0.12);
    }
  }
});

test("colorado has mountains, arizona has mesas and texas stays a low prairie", () => {
  const peak = (landscape: (typeof LANDSCAPES)[number]) =>
    Math.max(...xs.flatMap((x) => [-110, -80, 80, 110].map((z) => terrainHeight(landscape, x, z))));
  expect(peak("colorado")).toBeGreaterThan(25);
  expect(peak("arizona")).toBeGreaterThan(18);
  expect(peak("arizona")).toBeLessThan(peak("colorado"));
  expect(peak("texas")).toBeLessThan(5);
});

test("the three landscapes paint the trail in different colours", () => {
  const colors = LANDSCAPES.map((landscape) => terrainColor(landscape, 10, 0, 0, 0).map((c) => c.toFixed(2)).join());
  expect(new Set(colors).size).toBe(3);
});

test("snow cover whitens the ground", () => {
  for (const landscape of LANDSCAPES) {
    const bare = terrainColor(landscape, 10, 0, 0, 0);
    const covered = terrainColor(landscape, 10, 0, 0, 1);
    expect(Math.min(...covered)).toBeGreaterThan(0.8);
    expect(Math.min(...covered)).toBeGreaterThan(Math.min(...bare));
  }
});
