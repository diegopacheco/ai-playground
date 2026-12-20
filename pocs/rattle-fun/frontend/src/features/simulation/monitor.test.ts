import { describe as group, expect, test } from "bun:test";
import { describe, holds, tally } from "./monitor";
import type { CarState } from "./types";

const car = (floor: number, doorsOpen: boolean, queue: number[] = []): CarState => ({ floor, doorsOpen, queue });

group("holds", () => {
  test("flags a car that moves with its doors open, the main safety rule", () => {
    expect(holds("doors", car(1, true), car(2, false))).toBe(false);
    expect(holds("doors", car(1, true), car(1, false))).toBe(true);
  });

  test("flags doors that open on arrival in the same step as a move", () => {
    expect(holds("opens", car(1, false), car(2, true))).toBe(false);
  });

  test("flags a jump of two floors", () => {
    expect(holds("one-floor", car(0, false), car(2, false))).toBe(false);
    expect(holds("one-floor", car(0, false), car(1, false))).toBe(true);
  });

  test("flags a car outside floors 0 to 4", () => {
    expect(holds("shaft", car(4, false), car(5, false))).toBe(false);
  });

  test("a call may only leave the queue when it is the head, served at its floor with doors open", () => {
    expect(holds("calls", car(2, false, [3, 1]), car(2, false, [1]))).toBe(false);
    expect(holds("calls", car(3, false, [3, 1]), car(3, false, [1]))).toBe(false);
    expect(holds("calls", car(3, false, [3, 1]), car(3, true, [1]))).toBe(true);
    expect(holds("calls", car(3, false, [3, 1]), car(3, true, [3]))).toBe(false);
  });
});

group("tally", () => {
  test("counts only the steps played so far, so the UI never claims more checks than it ran", () => {
    const trace = [car(0, false, [1]), car(1, false, [1]), car(1, true, [])];
    expect(tally(trace, 0).every((t) => t.checked === 0)).toBe(true);
    expect(tally(trace, 1).every((t) => t.checked === 1 && t.failed === 0)).toBe(true);
    expect(tally(trace, 99).every((t) => t.checked === 2)).toBe(true);
  });

  test("a bad trace shows up as a failure", () => {
    const trace = [car(0, true, [2]), car(2, true, [2])];
    const byId = Object.fromEntries(tally(trace, 1).map((t) => [t.id, t.failed]));
    expect(byId).toMatchObject({ doors: 1, opens: 1, "one-floor": 1 });
  });
});

group("describe", () => {
  test("names each kind of step", () => {
    expect(describe(undefined, car(0, false))).toBe("start");
    expect(describe(car(0, false, [1]), car(1, false, [1]))).toBe("up");
    expect(describe(car(1, false, [0]), car(0, false, [0]))).toBe("down");
    expect(describe(car(1, false, [1]), car(1, true, []))).toBe("serve");
    expect(describe(car(1, true, [2]), car(1, false, [2]))).toBe("close");
  });
});
