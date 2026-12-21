import { describe, expect, test } from "bun:test";
import { generateEdges, horizontalEdge, verticalEdge } from "../../src/puzzle/edges";
import { edgeProfile, pieceOutline } from "../../src/puzzle/outline";
import { seeded } from "../../src/puzzle/rng";

const set = generateEdges(5, 4, seeded(11));

describe("edges", () => {
  test("the border is flat and the inside has tabs", () => {
    expect(horizontalEdge(set, 2, 0).kind).toBe("flat");
    expect(horizontalEdge(set, 2, 4).kind).toBe("flat");
    expect(verticalEdge(set, 0, 1).kind).toBe("flat");
    expect(verticalEdge(set, 5, 1).kind).toBe("flat");
    expect(horizontalEdge(set, 2, 2).kind).toBe("tab");
    expect(verticalEdge(set, 3, 2).kind).toBe("tab");
  });

  test("a tab profile starts and ends on the edge line and bulges about a quarter cell", () => {
    const edge = horizontalEdge(set, 1, 1);
    const profile = edgeProfile(edge, 6);
    expect(profile[0]).toEqual({ t: 0, n: 0 });
    expect(profile[profile.length - 1]?.t).toBeCloseTo(1, 9);
    expect(profile[profile.length - 1]?.n).toBeCloseTo(0, 9);
    const peak = Math.max(...profile.map((p) => Math.abs(p.n)));
    expect(peak).toBeGreaterThan(0.2);
    expect(peak).toBeLessThan(0.3);
  });
});

describe("pieceOutline", () => {
  const cell = 2;
  const samples = 5;

  function edgeRun(points: readonly { x: number; y: number }[], onLine: (p: { x: number; y: number }) => boolean): string[] {
    return points.filter(onLine).map((p) => `${p.x.toFixed(6)},${p.y.toFixed(6)}`);
  }

  test("neighbours share exactly the same cut, so they fit", () => {
    const a = pieceOutline(set, 1, 1, cell, samples);
    const b = pieceOutline(set, 2, 1, cell, samples);
    const nearCut = (p: { x: number; y: number }) => Math.abs(p.x - 4) < cell * 0.3 && p.y > 2.55 && p.y < 3.45;
    const fromA = edgeRun(a, nearCut).sort();
    const fromB = edgeRun(b, nearCut).sort();
    expect(fromA.length).toBeGreaterThan(10);
    expect(fromA).toEqual(fromB);
  });

  test("a corner piece has two straight sides on the frame", () => {
    const corner = pieceOutline(set, 0, 0, cell, samples);
    expect(corner.some((p) => p.y < -1e-6 && p.x < cell)).toBe(false);
    expect(corner.some((p) => p.x < -1e-6 && p.y < cell)).toBe(false);
  });

  test("every outline stays within the cell plus its tabs", () => {
    for (let r = 0; r < set.rows; r++) {
      for (let c = 0; c < set.cols; c++) {
        for (const p of pieceOutline(set, c, r, cell, samples)) {
          expect(p.x).toBeGreaterThanOrEqual(c * cell - cell * 0.3);
          expect(p.x).toBeLessThanOrEqual((c + 1) * cell + cell * 0.3);
          expect(p.y).toBeGreaterThanOrEqual(r * cell - cell * 0.3);
          expect(p.y).toBeLessThanOrEqual((r + 1) * cell + cell * 0.3);
        }
      }
    }
  });
});
