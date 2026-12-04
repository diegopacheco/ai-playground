import { expect, test } from "bun:test";
import { BONES, LEGS, LEG_SEGMENTS, legBone } from "./bones";

test("the horse skeleton has exactly 38 uniquely named bones", () => {
  expect(BONES.length).toBe(38);
  expect(new Set(BONES.map((b) => b.name)).size).toBe(38);
});

test("every bone is declared after its parent so one pass can pose the whole skeleton", () => {
  const seen = new Set<string>();
  for (const bone of BONES) {
    if (bone.parent) expect(seen.has(bone.parent)).toBe(true);
    seen.add(bone.name);
  }
  expect(BONES.filter((b) => b.parent === null).map((b) => b.name)).toEqual(["root"]);
});

test("each of the four legs is a full five bone chain ending in a hoof", () => {
  for (const leg of LEGS) {
    const chain = LEG_SEGMENTS.map((segment) => BONES.find((b) => b.name === legBone(leg, segment)));
    expect(chain.every((bone) => bone !== undefined)).toBe(true);
    expect(chain[4]?.parent).toBe(legBone(leg, "Pastern"));
  }
});
