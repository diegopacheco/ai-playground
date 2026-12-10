import { test } from 'node:test';
import assert from 'node:assert/strict';
import '../src/world.js';
const { scenes, terrain, random, clampZoom } = globalThis.BrasilWorld;

test('all three places have distinct, complete landmark stories', () => {
  assert.equal(Object.keys(scenes).length, 3);
  for (const [id, scene] of Object.entries(scenes)) {
    assert.equal(scene.id, id);
    assert.equal(scene.landmarks.length, 3);
    assert.equal(new Set(scene.landmarks.map(item => item.name)).size, 3);
    for (const landmark of scene.landmarks) {
      assert.ok(landmark.text.length > 60);
      assert.ok([landmark.x, landmark.y, landmark.z].every(Number.isFinite));
    }
  }
});
for (const id of Object.keys(scenes)) test(`${id} terrain remains finite and contains both land and water`, () => {
  const kinds = new Set();
  for (let x = 0; x < 28; x++) for (let y = 0; y < 28; y++) {
    const cell = terrain(id, x, y);
    kinds.add(cell.kind);
    assert.ok(Number.isFinite(cell.height));
    assert.ok(cell.height >= 0 && cell.height < 25);
  }
  assert.ok(kinds.has('water'));
  assert.ok(kinds.size >= 2);
});
test('Corcovado rises above the city and the ocean stays at sea level', () => {
  assert.ok(terrain('rio', 6, 10).height > terrain('rio', 13, 13).height);
  assert.equal(terrain('rio', 27, 27).height, 0);
  assert.equal(terrain('rio', 6, 10).kind, 'mountain');
});
test('seeded details stay identical across redraws and thumbnails', () => {
  const values = Array.from({ length: 100 }, (_, i) => random(i, i * 3, 2));
  assert.deepEqual(values, Array.from({ length: 100 }, (_, i) => random(i, i * 3, 2)));
  assert.ok(values.every(value => value >= 0 && value < 1));
  assert.ok(new Set(values).size > 90);
});
test('camera limits prevent losing the island and floating-point drift', () => {
  assert.equal(clampZoom(9), 1.6);
  assert.equal(clampZoom(-9), .7);
  assert.equal(clampZoom(1.2000000002), 1.2);
});
