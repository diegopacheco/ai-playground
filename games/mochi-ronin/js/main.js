import * as THREE from 'three';
import { loadAssets, spawn } from './assets.js';
import { createWorld, ARENA, CHEST_SPOTS } from './world.js';
import { Hero } from './hero.js';
import { Enemy } from './enemies.js';
import { Fx } from './fx.js';
import { input, bindPointer } from './input.js';
import { sfx, startAudio, toggleMute } from './audio.js';
import * as hud from './hud.js';
import * as rules from './rules.js';

const el = id => document.getElementById(id);
hud.showScreen('title');
hud.loading(0);
await loadAssets(hud.loading);
const world = createWorld(el('stage'));
const fx = new Fx(world.scene, el('texts'));
const eye = new THREE.Vector3(0, 12, 10);
const focus = new THREE.Vector3();
const spot = new THREE.Vector3();
const VIEW = new THREE.Vector3(0, 12, 10);
const CRIT_CHANCE = 0.12;
const HEART_CHANCE = 0.18;
const WAVE_BREAK = 6;
const hero = new Hero(world.scene);
let last = performance.now();

const game = {
  fx, state: 'title', player: rules.newPlayer(), wave: 0, enemies: [], chests: [], hearts: [], shots: [],
  freeze: 0, countdown: 0, fighting: false, crowned: false, clock: 0,
};

game.nearest = (pos, range) => {
  let best = null;
  let reach = range;
  for (const e of game.enemies) {
    const dist = Math.hypot(e.pos.x - pos.x, e.pos.z - pos.z) - e.radius;
    if (e.alive && dist < reach) {
      best = e;
      reach = dist;
    }
  }
  return best;
};

game.spawnEnemy = (kind, x, z) => {
  const enemy = new Enemy(kind, rules.enemyStats(kind, game.wave), x, z, world.scene);
  world.confine(enemy.pos, enemy.radius);
  game.enemies.push(enemy);
  fx.burst(enemy.pos, 0xffffff, 6, 3, 0.3);
};

game.strike = (multiplier, reach, around) => {
  const aheadX = Math.sin(hero.facing);
  const aheadZ = Math.cos(hero.facing);
  let landed = false;
  fx.arc(hero.pos, hero.facing, reach, hero.trail, around);
  for (const e of game.enemies) {
    const dx = e.pos.x - hero.pos.x;
    const dz = e.pos.z - hero.pos.z;
    const dist = Math.hypot(dx, dz) || 0.001;
    if (!e.alive || dist - e.radius > reach) continue;
    if (!around && dist > 1.2 && (dx * aheadX + dz * aheadZ) / dist < 0.25) continue;
    landed = true;
    const crit = Math.random() < CRIT_CHANCE;
    const damage = rules.attackDamage(game.player, multiplier * (crit ? rules.CRIT : 1));
    e.hit(damage, dx / dist, dz / dist, 6 + multiplier * 4);
    fx.text(e.pos, crit ? damage + '!' : damage, crit ? 'crit' : 'dmg');
    fx.burst(e.pos, 0xffffff, 4, 4);
    if (!e.alive) reward(e);
  }
  for (const chest of game.chests) {
    if (!chest.open && chest.node.position.distanceTo(hero.pos) < reach + 0.6) openChest(chest);
  }
  if (landed) {
    game.freeze = 0.045;
    fx.kick(0.12 * multiplier);
    sfx.hit();
  }
};

game.hurtHero = (raw, from) => {
  if (game.state !== 'play' || hero.invuln > 0) return;
  const damage = rules.hurt(game.player, raw);
  const dx = hero.pos.x - from.x;
  const dz = hero.pos.z - from.z;
  const dist = Math.hypot(dx, dz) || 1;
  hero.invuln = 0.8;
  hero.knock(dx / dist, dz / dist, 9);
  fx.text(hero.pos, '-' + damage, 'ouch');
  fx.burst(hero.pos, 0xff5a7a, 6, 4);
  fx.kick(0.35);
  sfx.hurt();
  if (game.player.hp <= 0) finish('over');
};

game.shoot = (from, nx, nz, dmg) => {
  const node = spawn('feather', true);
  node.position.set(from.x, 1, from.z);
  node.rotation.y = Math.atan2(nx, nz);
  world.scene.add(node);
  game.shots.push({ node, vx: nx * 9, vz: nz * 9, dmg, life: 3 });
};

function reward(enemy) {
  const player = game.player;
  player.kills += 1;
  fx.burst(enemy.pos, enemy.color, enemy.kind === 'king' ? 40 : 12, 6);
  fx.text(enemy.pos, '+' + enemy.stats.xp + ' XP', 'xp');
  sfx.pop();
  if (rules.gainXp(player, enemy.stats.xp) > 0) {
    fx.disc(hero.pos, 4, 0xfff07a, 0.5);
    fx.burst(hero.pos, 0xfff07a, 24, 7);
    hud.banner('Level Up!', 'Level ' + player.level + '  ·  Max HP ' + player.maxHp + '  ·  Power ' + player.power, 'level');
    sfx.level();
  }
  if (Math.random() < HEART_CHANCE) {
    const node = spawn('heart', true);
    node.position.set(enemy.pos.x, 0.7, enemy.pos.z);
    node.scale.setScalar(1.3);
    world.scene.add(node);
    game.hearts.push({ node, life: 12 });
  }
}

function dropChest(x, z) {
  const node = spawn('chest');
  node.position.set(x, 8, z);
  node.rotation.y = Math.atan2(-x, -z);
  node.scale.setScalar(1.25);
  const beam = new THREE.Mesh(
    new THREE.CylinderGeometry(0.45, 0.45, 14, 16, 1, true),
    new THREE.MeshBasicMaterial({ color: 0xfff07a, transparent: true, opacity: 0.28, depthWrite: false, side: THREE.DoubleSide }),
  );
  beam.position.y = 7;
  node.add(beam);
  const treasure = node.getObjectByName('treasure');
  treasure.visible = false;
  world.scene.add(node);
  game.chests.push({ node, beam, treasure, lid: node.getObjectByName('lid'), open: false, timer: 0 });
}

function openChest(chest) {
  chest.open = true;
  chest.treasure.visible = true;
  chest.node.remove(chest.beam);
  const found = rules.applyLoot(game.player, rules.rollLoot(game.player, Math.random()));
  hero.wear(game.player);
  hud.banner(found.title, found.detail, 'loot');
  fx.burst(chest.node.position, 0xffe45c, 22, 6);
  sfx.chest();
}

function farSpot(gap) {
  let x = 0;
  let z = 0;
  for (let tries = 0; tries < 30; tries++) {
    const angle = Math.random() * Math.PI * 2;
    const dist = 6 + Math.random() * (ARENA - 9);
    x = Math.cos(angle) * dist;
    z = Math.sin(angle) * dist;
    if (Math.hypot(x - hero.pos.x, z - hero.pos.z) >= gap) break;
  }
  return [x, z];
}

function nextWave() {
  game.wave += 1;
  game.fighting = true;
  const boss = game.wave % rules.BOSS_WAVE === 0;
  hud.banner(boss ? 'The Oni King!' : 'Wave ' + game.wave, boss ? 'Dash out of the red circle' : 'Here they come', boss ? 'danger' : '');
  for (const kind of rules.waveSpec(game.wave)) game.spawnEnemy(kind, ...farSpot(kind === 'king' ? 14 : 10));
}

function clearField() {
  for (const list of [game.enemies, game.chests, game.hearts, game.shots]) {
    for (const item of list) world.scene.remove(item.node);
    list.length = 0;
  }
  fx.clear();
}

function start() {
  clearField();
  game.player = rules.newPlayer();
  game.wave = 0;
  game.crowned = false;
  game.freeze = 0;
  hero.reset();
  hero.wear(game.player);
  for (const [x, z] of CHEST_SPOTS) dropChest(x, z);
  resume();
  nextWave();
}

function resume() {
  game.state = 'play';
  hud.showScreen('');
  startAudio();
}

function finish(screen) {
  game.state = screen;
  hud.summary(screen + '-stats', game.player, game.wave);
  hud.showScreen(screen);
  if (screen === 'won') sfx.win();
  else sfx.over();
}

function updateWaves(dt) {
  game.enemies = game.enemies.filter(e => {
    e.update(dt, hero, game);
    if (e.alive) world.confine(e.pos, e.radius);
    if (e.gone) world.scene.remove(e.node);
    return !e.gone;
  });
  for (let i = 0; i < game.enemies.length; i++) {
    for (let j = i + 1; j < game.enemies.length; j++) {
      const a = game.enemies[i];
      const b = game.enemies[j];
      const dx = b.pos.x - a.pos.x;
      const dz = b.pos.z - a.pos.z;
      const dist = Math.hypot(dx, dz) || 0.001;
      const overlap = (a.radius + b.radius - dist) / 2;
      if (overlap <= 0) continue;
      a.pos.x -= (dx / dist) * overlap;
      a.pos.z -= (dz / dist) * overlap;
      b.pos.x += (dx / dist) * overlap;
      b.pos.z += (dz / dist) * overlap;
    }
  }
  if (game.fighting && game.enemies.length === 0) {
    game.fighting = false;
    game.countdown = WAVE_BREAK;
    spot.set(hero.pos.x + Math.sin(hero.facing) * 4, 0, hero.pos.z + Math.cos(hero.facing) * 4);
    world.confine(spot, 1.5);
    dropChest(spot.x, spot.z);
    hud.banner('Wave Clear!', 'A treasure chest dropped', 'loot');
  }
  if (game.fighting) return;
  game.countdown -= dt;
  if (game.countdown > 0) return;
  if (game.wave === rules.BOSS_WAVE && !game.crowned) {
    game.crowned = true;
    game.countdown = 3;
    finish('won');
  } else {
    nextWave();
  }
}

function updateItems(dt) {
  game.chests = game.chests.filter(chest => {
    const node = chest.node;
    node.position.y = Math.max(0, node.position.y - dt * 20);
    if (!chest.open) {
      if (Math.hypot(node.position.x - hero.pos.x, node.position.z - hero.pos.z) < 1.6 && node.position.y === 0) openChest(chest);
      return true;
    }
    chest.timer += dt;
    chest.lid.rotation.x = -Math.min(1.9, chest.timer * 9);
    if (chest.timer > 3) node.scale.setScalar(Math.max(0.01, 1.25 * (1 - (chest.timer - 3) * 3)));
    if (chest.timer < 3.33) return true;
    world.scene.remove(node);
    return false;
  });
  game.hearts = game.hearts.filter(heart => {
    heart.life -= dt;
    heart.node.rotation.y += dt * 3;
    heart.node.position.y = 0.7 + Math.sin(game.clock * 4) * 0.12;
    const near = Math.hypot(heart.node.position.x - hero.pos.x, heart.node.position.z - hero.pos.z) < 1.3;
    if (near) {
      const healed = rules.heal(game.player, game.player.maxHp * 0.2);
      if (healed > 0) fx.text(hero.pos, '+' + healed, 'heal');
      sfx.heart();
    }
    if (!near && heart.life > 0) return true;
    world.scene.remove(heart.node);
    return false;
  });
  game.shots = game.shots.filter(shot => {
    shot.life -= dt;
    shot.node.position.x += shot.vx * dt;
    shot.node.position.z += shot.vz * dt;
    const near = Math.hypot(shot.node.position.x - hero.pos.x, shot.node.position.z - hero.pos.z) < 0.8;
    if (near) game.hurtHero(shot.dmg, shot.node.position);
    if (!near && shot.life > 0) return true;
    world.scene.remove(shot.node);
    return false;
  });
}

function updateHud() {
  hud.refresh(game.player, game.wave, game.enemies.filter(e => e.alive).length, game.countdown);
  const king = game.enemies.find(e => e.kind === 'king' && e.alive);
  hud.bossBar(king ? king.hp / king.stats.hp : null);
  let angle = null;
  let best = Infinity;
  for (const chest of game.chests) {
    const dx = chest.node.position.x - hero.pos.x;
    const dz = chest.node.position.z - hero.pos.z;
    const dist = Math.hypot(dx, dz);
    if (!chest.open && dist < best) {
      best = dist;
      angle = dist > 9 ? Math.atan2(dx, -dz) : null;
    }
  }
  hud.pointer(angle);
}

function aim(dt) {
  const camera = world.camera;
  const ease = 1 - Math.exp(-dt * 6);
  if (game.state === 'title') {
    eye.set(Math.sin(game.clock * 0.3) * 7, 2.4, Math.cos(game.clock * 0.3) * 7);
    focus.set(0, 0.45, 0);
  } else {
    const zoom = camera.aspect < 1 ? 1.5 : 1;
    spot.set(hero.pos.x, 0, hero.pos.z).addScaledVector(VIEW, zoom);
    eye.lerp(spot, ease);
    focus.lerp(spot.set(hero.pos.x, 1, hero.pos.z), ease);
  }
  camera.position.copy(eye);
  camera.position.x += (Math.random() - 0.5) * fx.shake;
  camera.position.y += (Math.random() - 0.5) * fx.shake;
  camera.lookAt(focus);
}

function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  game.clock += dt;
  if (input.tap('mute')) el('mute').classList.toggle('off', toggleMute());
  if (input.tap('pause')) {
    if (game.state === 'play') {
      game.state = 'pause';
      hud.showScreen('pause');
    } else if (game.state === 'pause') {
      resume();
    }
  }
  if (game.state === 'play') {
    game.freeze -= dt;
    if (game.freeze <= 0) {
      hero.update(dt, input, game);
      world.confine(hero.pos, hero.radius);
      updateWaves(dt);
      updateItems(dt);
    }
    updateHud();
  } else {
    const begin = input.tap('attack');
    input.tap('dash');
    if (game.state === 'title') {
      hero.clock += dt;
      hero.pose(false);
      if (begin) start();
    }
  }
  fx.update(dt, world.camera);
  world.follow(hero.pos, game.clock, dt);
  aim(dt);
  world.renderer.render(world.scene, world.camera);
  requestAnimationFrame(frame);
}

function boot() {
  hero.wear(game.player);
  game.hero = hero;
  bindPointer({ canvas: el('stage'), pad: el('pad'), nub: el('nub'), attack: el('attack'), dash: el('dash'), pause: el('pause-button') });
  el('start').addEventListener('click', start);
  el('retry').addEventListener('click', start);
  el('again').addEventListener('click', start);
  el('onward').addEventListener('click', resume);
  el('resume').addEventListener('click', resume);
  el('mute').addEventListener('click', () => el('mute').classList.toggle('off', toggleMute()));
  window.game = game;
  requestAnimationFrame(frame);
}

boot();
