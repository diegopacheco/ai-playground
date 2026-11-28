import { spawn, tint, flash } from './assets.js';
import { sfx } from './audio.js';

const LOOKS = {
  slime: { model: 'slime', scale: 1, color: 0x7ed957 },
  oni: { model: 'oni', scale: 1.05, color: 0xe8544a },
  crow: { model: 'crow', scale: 1, color: 0x3d4a7a },
  king: { model: 'king', scale: 2.5, color: 0x8a5cd6 },
};
const SLIME_COLORS = [0x7ed957, 0x6cc7f5, 0xff9ad1, 0xffc857];
const SLIME_PAINT = 'm_7ed957';
const FADE = 0.25;
const OGRE = { range: 2.0, reach: 2.6, windup: 0.5, recover: 0.7, quake: false };
const KING = { range: 4.2, reach: 5.2, windup: 0.9, recover: 1.1, quake: true };

function turn(e, nx, nz, dt) {
  const gap = Math.atan2(nx, nz) - e.node.rotation.y;
  e.node.rotation.y += Math.atan2(Math.sin(gap), Math.cos(gap)) * Math.min(1, dt * 10);
}

function walk(e, x, z, dt) {
  e.pos.x += x * e.stats.speed * dt;
  e.pos.z += z * e.stats.speed * dt;
}

function slime(e, dt, game, nx, nz, dist) {
  const air = Math.max(0, Math.sin(e.clock * 5));
  if (air > 0 && dist > 0.9) walk(e, nx, nz, dt);
  turn(e, nx, nz, dt);
  e.pos.y = air * 0.7;
  e.parts.body.scale.set(1.15 - 0.3 * air, 0.85 + 0.4 * air, 1.15 - 0.3 * air);
  if (dist < e.radius + 0.75 && e.cooldown <= 0) {
    e.cooldown = 0.9;
    game.hurtHero(e.stats.dmg, e.pos);
  }
}

function brute(e, dt, game, nx, nz, dist, moves) {
  e.timer -= dt;
  const stride = Math.sin(e.clock * 10);
  if (e.state === 'chase') {
    turn(e, nx, nz, dt);
    walk(e, nx, nz, dt);
    e.parts.legL.rotation.x = stride * 0.6;
    e.parts.legR.rotation.x = -stride * 0.6;
    e.parts.armR.rotation.x = -0.4 + stride * 0.2;
    if (dist < moves.range) {
      e.state = 'windup';
      e.timer = moves.windup;
      game.fx.disc(e.pos, moves.reach, 0xff5a5a, moves.windup);
    }
  } else if (e.state === 'windup') {
    e.parts.armR.rotation.x = -2.9;
    e.pos.y = moves.quake ? Math.sin((1 - e.timer / moves.windup) * Math.PI) * 2.2 : 0;
    if (e.timer <= 0) {
      e.state = 'recover';
      e.timer = moves.recover;
      e.pos.y = 0;
      e.parts.armR.rotation.x = 0.2;
      game.fx.burst(e.pos, 0xffe08a, moves.quake ? 26 : 6, moves.quake ? 10 : 4, 0.2);
      if (moves.quake) {
        game.fx.kick(0.7);
        sfx.slam();
      }
      if (dist < moves.reach + 0.3) game.hurtHero(e.stats.dmg, e.pos);
    }
  } else if (e.timer <= 0) {
    e.state = 'chase';
  }
}

function crow(e, dt, game, nx, nz, dist) {
  e.pos.y = 1.1 + Math.sin(e.clock * 3) * 0.2;
  e.parts.wingL.rotation.z = Math.sin(e.clock * 18) * 0.7;
  e.parts.wingR.rotation.z = -Math.sin(e.clock * 18) * 0.7;
  turn(e, nx, nz, dt);
  const want = dist > 10 ? 1 : dist < 6 ? -1 : 0;
  walk(e, nx * want - nz * 0.5 * e.side, nz * want + nx * 0.5 * e.side, dt);
  if (e.cooldown <= 0 && dist < 15) {
    e.cooldown = 2.6;
    game.shoot(e.pos, nx, nz, e.stats.dmg);
  }
}

function king(e, dt, game, nx, nz, dist) {
  brute(e, dt, game, nx, nz, dist, KING);
  if (e.hp < e.stats.hp / 2 && e.cooldown <= 0) {
    e.cooldown = 7;
    for (const side of [-1, 1]) game.spawnEnemy('slime', e.pos.x + side * 3, e.pos.z);
  }
}

const BRAINS = { slime, crow, king, oni: (e, dt, game, nx, nz, dist) => brute(e, dt, game, nx, nz, dist, OGRE) };

export class Enemy {
  constructor(kind, stats, x, z, scene) {
    const look = LOOKS[kind];
    this.kind = kind;
    this.stats = stats;
    this.hp = stats.hp;
    this.radius = stats.radius;
    this.size = look.scale;
    this.color = look.color;
    this.node = spawn(look.model);
    if (kind === 'slime') {
      this.color = SLIME_COLORS[Math.floor(Math.random() * SLIME_COLORS.length)];
      tint(this.node, SLIME_PAINT, this.color);
    }
    this.pos = this.node.position;
    this.pos.set(x, 0, z);
    this.parts = {};
    for (const name of ['body', 'armR', 'legL', 'legR', 'wingL', 'wingR']) this.parts[name] = this.node.getObjectByName(name);
    this.pushX = 0;
    this.pushZ = 0;
    this.clock = Math.random() * 6;
    this.cooldown = 1 + Math.random();
    this.timer = 0;
    this.state = 'chase';
    this.side = Math.random() < 0.5 ? -1 : 1;
    this.grow = 0;
    this.fading = 0;
    this.gone = false;
    this.white = 0;
    this.node.scale.setScalar(0.01);
    scene.add(this.node);
  }

  get alive() {
    return this.hp > 0;
  }

  hit(damage, dx, dz, force) {
    this.hp -= damage;
    const weight = this.kind === 'king' ? 0.15 : 1;
    this.pushX = dx * force * weight;
    this.pushZ = dz * force * weight;
    this.white = 0.1;
    flash(this.node, true);
    if (this.hp <= 0) this.fading = FADE;
  }

  update(dt, hero, game) {
    this.clock += dt;
    if (this.white > 0) {
      this.white -= dt;
      if (this.white <= 0) flash(this.node, false);
    }
    this.pos.x += this.pushX * dt;
    this.pos.z += this.pushZ * dt;
    const drag = Math.max(0, 1 - dt * 8);
    this.pushX *= drag;
    this.pushZ *= drag;
    if (!this.alive) {
      this.fading -= dt;
      this.node.scale.setScalar(this.size * Math.max(0.01, this.fading / FADE));
      this.gone = this.fading <= 0;
      return;
    }
    this.grow = Math.min(1, this.grow + dt * 3);
    this.cooldown -= dt;
    const dx = hero.pos.x - this.pos.x;
    const dz = hero.pos.z - this.pos.z;
    const dist = Math.hypot(dx, dz) || 0.001;
    BRAINS[this.kind](this, dt, game, dx / dist, dz / dist, dist);
    this.node.scale.setScalar(this.size * this.grow);
  }
}
