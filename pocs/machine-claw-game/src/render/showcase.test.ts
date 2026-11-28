import { describe, expect, test } from "bun:test";
import { gridColumns, gridHeight } from "./showcase";

describe("showcase grid keeps stuffies big enough to tap and read", () => {
  test("a phone-width shelf never squeezes more than two stuffies per row", () => {
    expect(gridColumns(14, 360)).toBe(2);
  });

  test("a wide shelf caps the row at five so each stuffy stays large", () => {
    expect(gridColumns(14, 1600)).toBe(5);
  });

  test("a big collection grows taller than a phone screen so the list scrolls instead of shrinking", () => {
    expect(gridHeight(14, 360)).toBeGreaterThan(844);
  });

  test("adding stuffies only ever makes the shelf taller, never shorter", () => {
    for (let count = 1; count < 30; count += 1) {
      expect(gridHeight(count + 1, 390)).toBeGreaterThanOrEqual(gridHeight(count, 390));
    }
  });
});
