import { expect, test } from "bun:test";
import { BONES, LEGS } from "./bones";
import { GAIT_PARAMS, footStep, type GaitName } from "./gait";
import { JUMP_HEIGHT, STAND_HEIGHT, hoofGround, solvePose } from "./pose";

const flat = () => 0;
const hill = (x: number) => 0.12 * x + 0.05 * Math.sin(x);
const phases = Array.from({ length: 40 }, (_, i) => i / 40);

function plantedError(gaitName: GaitName, groundAt: (x: number) => number): number {
  const gait = GAIT_PARAMS[gaitName];
  let worst = 0;
  for (const phase of phases) {
    const pose = solvePose({ gait, phase, jump: 0, groundAt });
    for (const leg of LEGS) {
      if (footStep(gait, leg, phase).lift > 0) continue;
      const hoof = hoofGround(pose.rootY, pose.angles, leg);
      worst = Math.max(worst, Math.abs(hoof.y - groundAt(hoof.x)), Math.abs(hoof.x - pose.hooves[leg].x));
    }
  }
  return worst;
}

test("the pose gives an angle to every one of the 38 bones", () => {
  const pose = solvePose({ gait: GAIT_PARAMS.run, phase: 0.3, jump: 0, groundAt: flat });
  expect(Object.keys(pose.angles).length).toBe(38);
  expect(BONES.every((bone) => Number.isFinite(pose.angles[bone.name]))).toBe(true);
});

test("inverse kinematics keeps every planted hoof on flat ground in all gaits", () => {
  expect(plantedError("idle", flat)).toBeLessThan(0.002);
  expect(plantedError("walk", flat)).toBeLessThan(0.002);
  expect(plantedError("run", flat)).toBeLessThan(0.002);
});

test("inverse kinematics keeps planted hooves on sloped, uneven ground", () => {
  expect(plantedError("idle", hill)).toBeLessThan(0.002);
  expect(plantedError("walk", hill)).toBeLessThan(0.002);
  expect(plantedError("run", hill)).toBeLessThan(0.002);
});

test("the body follows the slope: nose up when the ground rises ahead", () => {
  const up = solvePose({ gait: GAIT_PARAMS.idle, phase: 0, jump: 0, groundAt: (x) => 0.2 * x });
  const down = solvePose({ gait: GAIT_PARAMS.idle, phase: 0, jump: 0, groundAt: (x) => -0.2 * x });
  expect(up.angles.root).toBeGreaterThan(0.1);
  expect(down.angles.root).toBeLessThan(-0.1);
});

test("at the top of a jump the body is lifted and all four hooves are off the ground", () => {
  const standing = solvePose({ gait: GAIT_PARAMS.idle, phase: 0, jump: 0, groundAt: flat });
  const apex = solvePose({ gait: GAIT_PARAMS.idle, phase: 0, jump: 0.5, groundAt: flat });
  expect(standing.rootY).toBeCloseTo(STAND_HEIGHT - GAIT_PARAMS.idle.crouch, 2);
  expect(apex.rootY - standing.rootY).toBeGreaterThan(JUMP_HEIGHT * 0.9);
  for (const leg of LEGS) {
    expect(hoofGround(apex.rootY, apex.angles, leg).y).toBeGreaterThan(0.4);
  }
});

test("a jump starts and ends with the hooves back on the ground", () => {
  for (const jump of [0.02, 0.98]) {
    const pose = solvePose({ gait: GAIT_PARAMS.idle, phase: 0, jump, groundAt: flat });
    for (const leg of LEGS) {
      expect(Math.abs(hoofGround(pose.rootY, pose.angles, leg).y)).toBeLessThan(0.01);
    }
  }
});
