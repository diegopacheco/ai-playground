import { describe, expect, test } from "bun:test";
import { Interp } from "../src/render/interp";

describe("Interp smooths sim ticks into frames", () => {
  test("halfway between two ticks an ant is drawn halfway along its step, so it glides instead of jumping", () => {
    const interp = new Interp();
    const ant = { x: 10, y: 5, z: 2 };
    interp.capture([ant]);
    ant.x = 11;
    interp.alpha = 0.5;
    const at = interp.at(ant);
    expect([at.x, at.y, at.z]).toEqual([10.5, 5, 2]);
  });

  test("a long jump such as a respawn snaps to the new spot, so the ant never streaks across the tank", () => {
    const interp = new Interp();
    const ant = { x: 10, y: 5, z: 2 };
    interp.capture([ant]);
    ant.x = 60;
    interp.alpha = 0.5;
    expect(interp.at(ant).x).toBe(60);
  });

  test("an ant born after the last capture is drawn at its real spot", () => {
    const interp = new Interp();
    interp.alpha = 0.1;
    expect(interp.at({ x: 3, z: 4 }).x).toBe(3);
  });
});
