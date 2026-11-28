export const SWORDS = [
  { name: 'Bamboo Stick', atk: 4, reach: 2.4, color: 0xc8f29b },
  { name: 'Iron Katana', atk: 9, reach: 2.6, color: 0xffffff },
  { name: 'Jade Katana', atk: 15, reach: 2.8, color: 0x8ff5d0 },
  { name: 'Flame Katana', atk: 23, reach: 3.0, color: 0xffa86b },
  { name: 'Star Katana', atk: 34, reach: 3.3, color: 0xfff07a },
];

export const ARMORS = [
  { name: 'Cloth Gi', def: 0, color: 0x4a8fe7 },
  { name: 'Leather Do', def: 2, color: 0xc9824a },
  { name: 'Iron Do', def: 4, color: 0x8d99b8 },
  { name: 'Dragon Do', def: 7, color: 0xd9483b },
  { name: 'Star Do', def: 10, color: 0x9b6bf2 },
];

export const ENEMIES = {
  slime: { hp: 18, dmg: 6, xp: 6, speed: 2.6, radius: 0.6 },
  oni: { hp: 42, dmg: 12, xp: 14, speed: 3.3, radius: 0.7 },
  crow: { hp: 26, dmg: 9, xp: 12, speed: 3.6, radius: 0.6 },
  king: { hp: 480, dmg: 20, xp: 150, speed: 2.8, radius: 1.7 },
};

export const COMBO = [1, 1.2, 1.8];
export const SPIN = 2.2;
export const CRIT = 2;
export const BOSS_WAVE = 6;
export const MAX_WAVE_SIZE = 24;

export function newPlayer() {
  return { level: 1, xp: 0, hp: 60, maxHp: 60, power: 6, sword: 0, armor: 0, kills: 0 };
}

export function xpToNext(level) {
  return Math.round(20 * Math.pow(1.35, level - 1));
}

export function gainXp(player, amount) {
  let levels = 0;
  player.xp += amount;
  while (player.xp >= xpToNext(player.level)) {
    player.xp -= xpToNext(player.level);
    player.level += 1;
    player.maxHp += 12;
    player.power += 2;
    player.hp = player.maxHp;
    levels += 1;
  }
  return levels;
}

export function attackDamage(player, multiplier) {
  return Math.round((player.power + SWORDS[player.sword].atk) * multiplier);
}

export function damageTaken(player, raw) {
  return Math.max(1, Math.round(raw) - ARMORS[player.armor].def);
}

export function hurt(player, raw) {
  const damage = damageTaken(player, raw);
  player.hp = Math.max(0, player.hp - damage);
  return damage;
}

export function heal(player, amount) {
  const before = player.hp;
  player.hp = Math.min(player.maxHp, player.hp + Math.round(amount));
  return player.hp - before;
}

export function rollLoot(player, roll) {
  const sword = player.sword < SWORDS.length - 1;
  const armor = player.armor < ARMORS.length - 1;
  if (!sword && !armor) return { kind: 'onigiri' };
  const pickSword = sword && (!armor || player.sword < player.armor || (player.sword === player.armor && roll < 0.5));
  return pickSword ? { kind: 'sword', tier: player.sword + 1 } : { kind: 'armor', tier: player.armor + 1 };
}

export function applyLoot(player, loot) {
  if (loot.kind === 'sword') {
    player.sword = loot.tier;
    return { title: SWORDS[loot.tier].name, detail: 'ATK +' + SWORDS[loot.tier].atk };
  }
  if (loot.kind === 'armor') {
    player.armor = loot.tier;
    return { title: ARMORS[loot.tier].name, detail: 'DEF +' + ARMORS[loot.tier].def };
  }
  player.maxHp += 10;
  player.hp = player.maxHp;
  return { title: 'Giant Onigiri', detail: 'Max HP +10' };
}

export function enemyStats(kind, wave) {
  const base = ENEMIES[kind];
  const steps = wave - 1;
  return {
    ...base,
    hp: Math.round(base.hp * (1 + 0.2 * steps)),
    dmg: Math.round(base.dmg * (1 + 0.1 * steps)),
    xp: Math.round(base.xp * (1 + 0.15 * steps)),
  };
}

export function waveSpec(wave) {
  const pack = (kind, count) => Array(Math.max(0, count)).fill(kind);
  if (wave % BOSS_WAVE === 0) return ['king', ...pack('slime', 4)];
  return [...pack('slime', 3 + wave), ...pack('oni', wave - 1), ...pack('crow', wave - 2)].slice(0, MAX_WAVE_SIZE);
}
