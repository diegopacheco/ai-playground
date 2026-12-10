import { describe, expect, test } from "bun:test";
import { forAll } from "../../shared/testing/property";
import { BAD_ID, parseApplicationId } from "./ids";

describe("a review URL can never show Application #NaN", () => {
  test("any path text becomes a positive safe whole number that prints back the same, or the readable bad id error", () => {
    forAll(20_000, (r) => r.pick([
      r.text("0123456789", 20),
      r.text("0123456789-.e+ abcx%", 8),
      String(r.int(1, 2 ** 31)),
      "-" + r.int(1, 999),
      r.int(1, 99) + "." + r.int(0, 9),
      "",
      "abc",
      "NaN",
      "Infinity",
      "9".repeat(r.int(15, 25)),
    ]), (raw) => {
      let id: number;
      try {
        id = parseApplicationId(raw);
      } catch (e) {
        expect(e instanceof Error && e.message).toBe(BAD_ID);
        return;
      }
      expect(Number.isSafeInteger(id)).toBe(true);
      expect(id).toBeGreaterThan(0);
      expect(String(id)).toBe(raw);
    });
  });

  test("every real id round trips", () => {
    forAll(5_000, (r) => r.int(1, Number.MAX_SAFE_INTEGER > 2 ** 53 ? 2 ** 53 : 999_999_999_999_999), (id) => {
      expect(parseApplicationId(String(id))).toBe(id);
    });
  });
});
