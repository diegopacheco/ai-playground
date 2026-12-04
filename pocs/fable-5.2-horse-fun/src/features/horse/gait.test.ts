import { expect, test } from "bun:test";
import { LEGS } from "./bones";
import { GAIT_PARAMS, footStep, mixGait, speedOf } from "./gait";

test("idle stands still, walk is slow and run is several times faster", () => {
  expect(speedOf(GAIT_PARAMS.idle)).toBe(0);
  expect(speedOf(GAIT_PARAMS.walk)).toBeGreaterThan(1);
  expect(speedOf(GAIT_PARAMS.run)).toBeGreaterThan(speedOf(GAIT_PARAMS.walk) * 4);
});

test("a planted hoof travels backward exactly as fast as the body moves forward, so it never slides", () => {
  for (const name of ["walk", "run"] as const) {
    const gait = GAIT_PARAMS[name];
    const a = footStep(gait, "hindLeft", gait.duty * 0.2);
    const b = footStep(gait, "hindLeft", gait.duty * 0.8);
    const bodyTravel = gait.stride * gait.duty * 0.6;
    expect(a.lift).toBe(0);
    expect(b.lift).toBe(0);
    expect(a.forward - b.forward).toBeCloseTo(bodyTravel, 9);
  }
});

test("a hoof only leaves the ground during its swing", () => {
  const gait = GAIT_PARAMS.run;
  expect(footStep(gait, "hindLeft", gait.duty + (1 - gait.duty) / 2).lift).toBeCloseTo(gait.lift, 9);
  expect(footStep(gait, "hindLeft", gait.duty / 2).lift).toBe(0);
});

test("walk is a four beat gait and the gallop has a moment with every hoof in the air", () => {
  const planted = (name: "walk" | "run", phase: number) =>
    LEGS.filter((leg) => footStep(GAIT_PARAMS[name], leg, phase).lift === 0).length;
  const phases = Array.from({ length: 200 }, (_, i) => i / 200);
  expect(Math.min(...phases.map((p) => planted("walk", p)))).toBeGreaterThanOrEqual(2);
  expect(Math.min(...phases.map((p) => planted("run", p)))).toBe(0);
});

test("mixing gaits moves every parameter toward the target gait", () => {
  const half = mixGait(GAIT_PARAMS.walk, GAIT_PARAMS.run, 0.5);
  expect(half.stride).toBeCloseTo((GAIT_PARAMS.walk.stride + GAIT_PARAMS.run.stride) / 2, 9);
  const full = mixGait(GAIT_PARAMS.walk, GAIT_PARAMS.run, 1);
  expect(full.cadence).toBeCloseTo(GAIT_PARAMS.run.cadence, 9);
  expect(full.offsets.frontLeft).toBeCloseTo(GAIT_PARAMS.run.offsets.frontLeft, 9);
});
