import { describe, expect, test } from "bun:test";
import { PIECE_COUNTS } from "../../src/puzzle/counts";
import { chooseGrid } from "../../src/puzzle/grid";

describe("chooseGrid", () => {
  test("hits the exact count when the picture shape allows it", () => {
    expect(chooseGrid(8, 2)).toEqual({ cols: 4, rows: 2, aspect: 2 });
    expect(chooseGrid(24, 1.5)).toEqual({ cols: 6, rows: 4, aspect: 1.5 });
    expect(chooseGrid(100, 1)).toEqual({ cols: 10, rows: 10, aspect: 1 });
    expect(chooseGrid(1000, 1.6)).toEqual({ cols: 40, rows: 25, aspect: 1.6 });
  });

  test("stays within 12.5 percent of every offered count on common photo shapes", () => {
    for (const aspect of [16 / 9, 3 / 2, 4 / 3, 1, 3 / 4, 9 / 16]) {
      for (const n of PIECE_COUNTS) {
        const g = chooseGrid(n, aspect);
        expect(Math.abs(g.cols * g.rows - n) / n).toBeLessThanOrEqual(0.125);
      }
    }
  });

  test("never crops away more than a third of the picture", () => {
    for (const aspect of [2.4, 16 / 9, 1, 9 / 16]) {
      for (const n of PIECE_COUNTS) {
        const g = chooseGrid(n, aspect);
        const loss = aspect > g.aspect ? 1 - g.aspect / aspect : 1 - aspect / g.aspect;
        expect(loss).toBeLessThanOrEqual(0.34);
      }
    }
  });

  test("rejects nonsense input", () => {
    expect(() => chooseGrid(1, 1)).toThrow();
    expect(() => chooseGrid(10, 0)).toThrow();
  });
});
