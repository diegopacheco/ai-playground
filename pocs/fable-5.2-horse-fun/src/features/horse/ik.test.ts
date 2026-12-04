import { expect, test } from "bun:test";
import { direction, solveTwoBone } from "./ik";

function reach(upper: number, lower: number, upperLength: number, lowerLength: number) {
  const knee = direction(upper, upperLength);
  const foot = direction(lower, lowerLength);
  return { knee, end: { x: knee.x + foot.x, y: knee.y + foot.y } };
}

test("a reachable target is hit by the end of the two bone chain", () => {
  const targets = [
    { x: 0.2, y: -0.6 },
    { x: -0.3, y: -0.5 },
    { x: 0.05, y: -0.75 },
    { x: 0.5, y: 0.1 },
  ];
  for (const target of targets) {
    const solved = solveTwoBone({ x: 0, y: 0 }, target, 0.4, 0.46, 1);
    const { end } = reach(solved.upper, solved.lower, 0.4, 0.46);
    expect(solved.reached).toBe(true);
    expect(end.x).toBeCloseTo(target.x, 6);
    expect(end.y).toBeCloseTo(target.y, 6);
  }
});

test("the joint origin is honoured, not assumed to be zero", () => {
  const joint = { x: 2, y: 1.2 };
  const target = { x: 2.3, y: 0.6 };
  const solved = solveTwoBone(joint, target, 0.4, 0.46, -1);
  const { end } = reach(solved.upper, solved.lower, 0.4, 0.46);
  expect(joint.x + end.x).toBeCloseTo(target.x, 6);
  expect(joint.y + end.y).toBeCloseTo(target.y, 6);
});

test("bend picks the side of the knee: forward for a stifle, backward for an elbow", () => {
  const target = { x: 0, y: -0.7 };
  const stifle = solveTwoBone({ x: 0, y: 0 }, target, 0.4, 0.46, 1);
  const elbow = solveTwoBone({ x: 0, y: 0 }, target, 0.4, 0.46, -1);
  expect(reach(stifle.upper, stifle.lower, 0.4, 0.46).knee.x).toBeGreaterThan(0.05);
  expect(reach(elbow.upper, elbow.lower, 0.4, 0.46).knee.x).toBeLessThan(-0.05);
});

test("a target out of reach stretches the leg straight at it instead of producing NaN", () => {
  const solved = solveTwoBone({ x: 0, y: 0 }, { x: 3, y: -4 }, 0.4, 0.46, 1);
  const { end } = reach(solved.upper, solved.lower, 0.4, 0.46);
  expect(solved.reached).toBe(false);
  expect(Math.hypot(end.x, end.y)).toBeCloseTo(0.86, 3);
  expect(end.x / end.y).toBeCloseTo(3 / -4, 2);
});
