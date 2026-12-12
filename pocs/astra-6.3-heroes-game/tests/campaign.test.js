import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fresh, places, route, arrive, recruit, endTurn, fight, cast } from '../src/campaign.js'

function move(g, id) {
  const path = route(g, id)
  assert.ok(path.length)
  arrive(g, path.at(-1))
}

test('every destination is reachable without crossing a live guard or spending tomorrow’s moves', () => {
  for (const id of Object.keys(places)) {
    const g = fresh()
    while (g.at !== id && g.day < 14) {
      const path = route(g, id)
      assert.ok(path.slice(0, -1).every((p) => !places[p.id][4] || g.claimed.includes(p.id)))
      if (path.length) move(g, id)
      assert.ok(g.move >= 0)
      while (g.battle && !g.result) fight(g, 'attack')
      if (g.result) break
      endTurn(g)
    }
    assert.equal(g.at, id)
  }
})
test('treasure pays once, secured sites pay every morning', () => {
  const g = fresh()
  move(g, 'gold')
  assert.equal(g.stock[0], 3300)
  move(g, 'mine')
  move(g, 'gold')
  assert.equal(g.stock[0], 3300)
  endTurn(g)
  assert.deepEqual(g.stock, [3850, 12, 10, 4])
  endTurn(g)
  assert.equal(g.stock[0], 4400)
})
test('troops require the castle and the full price', () => {
  const g = fresh()
  assert.equal(recruit(g, 2), false)
  move(g, 'home')
  assert.equal(recruit(g, 2), true)
  assert.deepEqual(g.stock, [2100, 12, 8, 2])
  assert.equal(recruit(g, 2), true)
  assert.equal(recruit(g, 2), false)
  assert.deepEqual(g.army, [12, 8, 5])
})
test('winning requires surviving the keep, even with other foes still alive', () => {
  const g = fresh()
  move(g, 'home')
  recruit(g, 0)
  recruit(g, 0)
  recruit(g, 1)
  endTurn(g)
  move(g, 'keep')
  assert.equal(g.at, 'dragon')
  fight(g, 'bolt')
  fight(g, 'guard')
  while (g.battle && !g.result) fight(g, 'attack')
  assert.ok(g.health > 0)
  endTurn(g)
  assert.ok(cast(g, 'ward'))
  assert.equal(cast(g, 'haste'), false)
  move(g, 'keep')
  while (g.battle && !g.result) fight(g, g.battle.round % 3 === 2 ? 'guard' : 'attack')
  assert.equal(g.result, 'Victory')
  assert.ok(g.health > 0)
})
test('losing health or ending day 14 ends a campaign', () => {
  const g = fresh()
  move(g, 'dragon')
  while (g.battle && !g.result) fight(g, 'attack')
  assert.ok(g.health > 0)
  endTurn(g)
  move(g, 'keep')
  while (!g.result && g.battle) fight(g, 'attack')
  assert.equal(g.result, 'Defeat')
  const timed = fresh()
  for (let i = 0; i < 13; i++) endTurn(timed)
  assert.equal(timed.result, null)
  endTurn(timed)
  assert.equal(timed.result, 'Time ran out')
})
