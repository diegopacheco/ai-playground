import test from 'node:test';
import assert from 'node:assert/strict';
import * as rules from '../js/rules.js';

test('a kill worth more than one level keeps the leftover xp so no progress is lost', () => {
  const player = rules.newPlayer();
  const needed = rules.xpToNext(1) + rules.xpToNext(2);
  const levels = rules.gainXp(player, needed + 5);
  assert.equal(levels, 2);
  assert.equal(player.level, 3);
  assert.equal(player.xp, 5);
});

test('xp below the threshold never levels the player', () => {
  const player = rules.newPlayer();
  assert.equal(rules.gainXp(player, rules.xpToNext(1) - 1), 0);
  assert.equal(player.level, 1);
});

test('each level costs more xp than the one before so late levels feel earned', () => {
  for (let level = 1; level < 20; level++) assert.ok(rules.xpToNext(level + 1) > rules.xpToNext(level));
});

test('leveling up makes the hero tougher, stronger and fully healed', () => {
  const player = rules.newPlayer();
  const before = { ...player };
  player.hp = 3;
  rules.gainXp(player, rules.xpToNext(1));
  assert.ok(player.maxHp > before.maxHp);
  assert.ok(player.power > before.power);
  assert.equal(player.hp, player.maxHp);
});

test('every sword and armor tier is strictly better than the previous one', () => {
  for (let i = 1; i < rules.SWORDS.length; i++) {
    assert.ok(rules.SWORDS[i].atk > rules.SWORDS[i - 1].atk);
    assert.ok(rules.SWORDS[i].reach >= rules.SWORDS[i - 1].reach);
  }
  for (let i = 1; i < rules.ARMORS.length; i++) assert.ok(rules.ARMORS[i].def > rules.ARMORS[i - 1].def);
});

test('a better sword and a later combo hit both raise damage', () => {
  const player = rules.newPlayer();
  const opener = rules.attackDamage(player, rules.COMBO[0]);
  const finisher = rules.attackDamage(player, rules.COMBO[2]);
  player.sword = 3;
  assert.ok(finisher > opener);
  assert.ok(rules.attackDamage(player, rules.COMBO[0]) > opener);
  assert.equal(opener, player.power + rules.SWORDS[0].atk);
});

test('armor soaks damage but a hit always costs at least one hp', () => {
  const player = rules.newPlayer();
  assert.equal(rules.damageTaken(player, 10), 10);
  player.armor = 4;
  assert.equal(rules.damageTaken(player, 12), 12 - rules.ARMORS[4].def);
  assert.equal(rules.damageTaken(player, 1), 1);
});

test('hp stops at zero and healing stops at max hp', () => {
  const player = rules.newPlayer();
  rules.hurt(player, 9999);
  assert.equal(player.hp, 0);
  assert.equal(rules.heal(player, 9999), player.maxHp);
  assert.equal(player.hp, player.maxHp);
});

test('chests upgrade the weakest slot and never hand out a downgrade', () => {
  const player = rules.newPlayer();
  player.sword = 2;
  assert.deepEqual(rules.rollLoot(player, 0.1), { kind: 'armor', tier: 1 });
  player.armor = 3;
  assert.deepEqual(rules.rollLoot(player, 0.9), { kind: 'sword', tier: 3 });
});

test('with equal gear the roll decides between sword and armor', () => {
  const player = rules.newPlayer();
  assert.equal(rules.rollLoot(player, 0.2).kind, 'sword');
  assert.equal(rules.rollLoot(player, 0.8).kind, 'armor');
});

test('opening chests walks through every tier and then gives onigiri', () => {
  const player = rules.newPlayer();
  const upgrades = rules.SWORDS.length - 1 + rules.ARMORS.length - 1;
  for (let i = 0; i < upgrades; i++) {
    const loot = rules.rollLoot(player, 0.5);
    assert.notEqual(loot.kind, 'onigiri');
    rules.applyLoot(player, loot);
  }
  assert.equal(player.sword, rules.SWORDS.length - 1);
  assert.equal(player.armor, rules.ARMORS.length - 1);
  const maxHp = player.maxHp;
  player.hp = 1;
  const loot = rules.rollLoot(player, 0.5);
  assert.equal(loot.kind, 'onigiri');
  rules.applyLoot(player, loot);
  assert.equal(player.maxHp, maxHp + 10);
  assert.equal(player.hp, player.maxHp);
});

test('waves grow, the boss wave brings the king, and no wave is ever empty or too big', () => {
  for (let wave = 1; wave <= 30; wave++) {
    const spec = rules.waveSpec(wave);
    assert.ok(spec.length > 0 && spec.length <= rules.MAX_WAVE_SIZE);
    assert.equal(spec.includes('king'), wave % rules.BOSS_WAVE === 0);
    for (const kind of spec) assert.ok(rules.ENEMIES[kind]);
  }
  assert.ok(rules.waveSpec(4).length > rules.waveSpec(1).length);
  assert.deepEqual([...new Set(rules.waveSpec(1))], ['slime']);
});

test('enemies get tougher and more rewarding on later waves', () => {
  const early = rules.enemyStats('oni', 1);
  const late = rules.enemyStats('oni', 5);
  assert.deepEqual(early, rules.ENEMIES.oni);
  assert.ok(late.hp > early.hp && late.dmg > early.dmg && late.xp > early.xp);
  assert.equal(late.speed, early.speed);
});

test('a starting hero survives several hits and needs more than one slash per first wave slime', () => {
  const player = rules.newPlayer();
  const slime = rules.enemyStats('slime', 1);
  assert.ok(Math.ceil(slime.hp / rules.attackDamage(player, rules.COMBO[0])) >= 2);
  assert.ok(Math.ceil(player.hp / rules.damageTaken(player, slime.dmg)) >= 5);
});
