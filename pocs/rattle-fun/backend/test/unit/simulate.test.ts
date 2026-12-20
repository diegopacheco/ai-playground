import { describe, expect, test } from "bun:test";
import { InputError, parseSimInput, parseTrace, scenarioSource, stepsNeeded } from "../../src/simulate";

describe("parseSimInput", () => {
  test("accepts a car on a real floor with calls on real floors", () => {
    expect(parseSimInput({ floor: 0, doorsOpen: false, calls: [3, 1] })).toEqual({ floor: 0, doorsOpen: false, calls: [3, 1] });
  });

  test.each([
    [{ floor: 5, doorsOpen: false, calls: [] }, "floor"],
    [{ floor: -1, doorsOpen: false, calls: [] }, "floor"],
    [{ floor: 1.5, doorsOpen: false, calls: [] }, "floor"],
    [{ floor: 0, doorsOpen: "no", calls: [] }, "doorsOpen"],
    [{ floor: 0, doorsOpen: false, calls: [9] }, "calls"],
    [{ floor: 0, doorsOpen: false, calls: [1, 2, 3, 4, 0, 1, 2, 3, 4] }, "calls"],
  ])("refuses %p because the proofs only cover floors 0 to 4 and the text goes into an AnTT file", (body, field) => {
    expect(() => parseSimInput(body)).toThrow(InputError);
    expect(() => parseSimInput(body)).toThrow(field);
  });
});

describe("stepsNeeded", () => {
  test("follows the proved bound: distance + 1 to serve, + 1 to close, per call", () => {
    expect(stepsNeeded({ floor: 0, doorsOpen: false, calls: [3] })).toBe(3 + 2 + 1);
    expect(stepsNeeded({ floor: 0, doorsOpen: true, calls: [3, 1] })).toBe(1 + 5 + 4 + 1);
    expect(stepsNeeded({ floor: 2, doorsOpen: false, calls: [] })).toBe(1);
  });
});

describe("scenarioSource", () => {
  test("writes the start state as AnTT terms", () => {
    expect(scenarioSource({ floor: 2, doorsOpen: true, calls: [4, 0] }, 9)).toContain("scenario = trace 9 (st 2 true (4 ∷ 0 ∷ []))");
    expect(scenarioSource({ floor: 0, doorsOpen: false, calls: [] }, 1)).toContain("scenario = trace 1 (st 0 false [])");
  });
});

describe("parseTrace", () => {
  test("reads every state that antt nf printed, in order", () => {
    const out = "src/Scenario.antt: note: native\nst 0 false (3 ∷ 1 ∷ []) ∷ st 1 false (3 ∷ 1 ∷ []) ∷ st 3 true (1 ∷ []) ∷ st 1 true [] ∷ []";
    expect(parseTrace(out)).toEqual([
      { floor: 0, doorsOpen: false, queue: [3, 1] },
      { floor: 1, doorsOpen: false, queue: [3, 1] },
      { floor: 3, doorsOpen: true, queue: [1] },
      { floor: 1, doorsOpen: true, queue: [] },
    ]);
  });

  test("fails loud when the checker printed no trace", () => {
    expect(() => parseTrace("error")).toThrow("no trace");
  });
});
