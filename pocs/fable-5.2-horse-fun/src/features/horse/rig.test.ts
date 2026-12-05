import { expect, test } from "bun:test";
import { GAIT_PARAMS } from "./gait";
import { solvePose } from "./pose";
import { createHorse } from "./rig";

test("the rig builds one three.js bone per skeleton bone", () => {
  expect(createHorse().boneCount).toBe(38);
});

test("x-ray shows all 38 bones and hides them again when turned off", () => {
  const horse = createHorse();
  expect(horse.xrayBones()).toBe(0);
  horse.setXray(true);
  expect(horse.xrayBones()).toBe(38);
  horse.setXray(false);
  expect(horse.xrayBones()).toBe(0);
});

test("x-ray bones move with the pose because they hang on the animated bones", () => {
  const horse = createHorse();
  horse.setXray(true);
  const hoofHeight = (phase: number): number => {
    horse.apply(solvePose({ gait: GAIT_PARAMS.run, phase, jump: 0, groundAt: () => 0 }));
    horse.group.updateMatrixWorld(true);
    const hoof = horse.group.getObjectByName("frontLeftHoof");
    if (!hoof) throw new Error("frontLeftHoof bone is missing");
    return hoof.children[hoof.children.length - 1]?.getWorldPosition(hoof.position.clone()).y ?? Number.NaN;
  };
  expect(Math.abs(hoofHeight(0.1) - hoofHeight(0.8))).toBeGreaterThan(0.05);
});
