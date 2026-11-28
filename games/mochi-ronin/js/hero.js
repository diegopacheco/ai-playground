import { spawn, tint } from './assets.js';
import { SWORDS, ARMORS, COMBO, SPIN } from './rules.js';
import { sfx } from './audio.js';

const SPEED = 7.5;
const DASH_SPEED = 24;
const DASH_TIME = 0.16;
const DASH_COOLDOWN = 0.55;
const SWING_TIME = 0.26;
const HIT_AT = 0.09;
const COMBO_WINDOW = 0.4;
const CHARGE_TIME = 0.55;
const SPIN_TIME = 0.45;
const KIMONO = 'm_4a8fe7';

export class Hero {
  constructor(scene) {
    this.node = spawn('hero');
    this.pos = this.node.position;
    this.radius = 0.5;
    this.parts = {};
    for (const name of ['body', 'armL', 'armR', 'legL', 'legR', 'grip', 'kabuto', 'pads']) this.parts[name] = this.node.getObjectByName(name);
    this.parts.grip.rotation.x = 0.6;
    this.bodyHeight = this.parts.body.position.y;
    this.clock = 0;
    scene.add(this.node);
    this.reset();
  }

  reset() {
    this.pos.set(0, 0, 0);
    this.facing = 0;
    this.swingT = -1;
    this.combo = 0;
    this.comboT = 0;
    this.struck = false;
    this.queued = false;
    this.dashT = 0;
    this.dashCd = 0;
    this.dashX = 0;
    this.dashZ = 1;
    this.spinT = 0;
    this.charge = 0;
    this.invuln = 0;
    this.knockX = 0;
    this.knockZ = 0;
    this.node.visible = true;
  }

  wear(player) {
    if (this.sword) this.parts.grip.remove(this.sword);
    this.sword = spawn('sword' + player.sword);
    this.parts.grip.add(this.sword);
    this.reach = SWORDS[player.sword].reach;
    this.trail = SWORDS[player.sword].color;
    tint(this.node, KIMONO, ARMORS[player.armor].color);
    this.parts.pads.visible = player.armor >= 2;
    this.parts.kabuto.visible = player.armor >= 3;
  }

  knock(x, z, force) {
    this.knockX = x * force;
    this.knockZ = z * force;
  }

  swing(game) {
    this.combo = this.comboT > 0 ? (this.combo + 1) % COMBO.length : 0;
    this.swingT = 0;
    this.struck = false;
    this.queued = false;
    const target = game.nearest(this.pos, this.reach + 2.5);
    if (target) this.facing = Math.atan2(target.pos.x - this.pos.x, target.pos.z - this.pos.z);
    sfx.slash();
  }

  update(dt, input, game) {
    this.clock += dt;
    this.invuln = Math.max(0, this.invuln - dt);
    this.dashCd -= dt;
    this.comboT -= dt;
    let mx = input.x;
    let mz = input.z;
    const push = Math.hypot(mx, mz);
    if (push > 1) {
      mx /= push;
      mz /= push;
    }
    const moving = push > 0.15;
    const aheadX = Math.sin(this.facing);
    const aheadZ = Math.cos(this.facing);

    if (input.tap('attack')) this.queued = true;
    if (input.tap('dash') && this.dashCd <= 0) {
      this.dashX = moving ? mx / Math.hypot(mx, mz) : aheadX;
      this.dashZ = moving ? mz / Math.hypot(mx, mz) : aheadZ;
      this.facing = Math.atan2(this.dashX, this.dashZ);
      this.dashT = DASH_TIME;
      this.dashCd = DASH_COOLDOWN;
      this.invuln = Math.max(this.invuln, DASH_TIME + 0.12);
      sfx.dash();
    }

    this.pos.x += this.knockX * dt;
    this.pos.z += this.knockZ * dt;
    const drag = Math.max(0, 1 - dt * 9);
    this.knockX *= drag;
    this.knockZ *= drag;

    if (this.dashT > 0) {
      this.dashT -= dt;
      this.pos.x += this.dashX * DASH_SPEED * dt;
      this.pos.z += this.dashZ * DASH_SPEED * dt;
      game.fx.burst(this.pos, 0xffffff, 1, 1.5, 0.2);
    } else if (moving) {
      const pace = SPEED * (this.swingT >= 0 ? 0.3 : this.spinT > 0 ? 0.6 : 1);
      this.pos.x += mx * pace * dt;
      this.pos.z += mz * pace * dt;
      if (this.swingT < 0) this.facing = Math.atan2(mx, mz);
    }

    if (this.queued && this.swingT < 0 && this.spinT <= 0) this.swing(game);
    if (this.swingT >= 0) {
      this.swingT += dt;
      if (this.swingT < 0.1) {
        this.pos.x += Math.sin(this.facing) * 5 * dt;
        this.pos.z += Math.cos(this.facing) * 5 * dt;
      }
      if (!this.struck && this.swingT >= HIT_AT) {
        this.struck = true;
        const finisher = this.combo === COMBO.length - 1;
        game.strike(COMBO[this.combo], this.reach + (finisher ? 0.5 : 0), false);
      }
      if (this.swingT >= SWING_TIME) {
        this.swingT = -1;
        this.comboT = COMBO_WINDOW;
      }
    }

    if (input.held('attack') && this.spinT <= 0) {
      const before = this.charge;
      this.charge += dt;
      if (this.charge >= CHARGE_TIME) {
        if (before < CHARGE_TIME) sfx.charge();
        if (Math.random() < 0.35) game.fx.burst(this.pos, this.trail, 1, 2.5, 1);
      }
    } else {
      if (this.charge >= CHARGE_TIME) {
        this.spinT = SPIN_TIME;
        sfx.spin();
        game.strike(SPIN, this.reach + 0.7, true);
      }
      this.charge = 0;
    }
    this.spinT = Math.max(0, this.spinT - dt);
    this.pose(moving);
  }

  pose(moving) {
    const p = this.parts;
    const stride = moving && this.dashT <= 0 ? Math.sin(this.clock * 14) : 0;
    let arm = -0.9 + stride * 0.2;
    let roll = 0;
    let twist = 0;
    let hop = 0;
    if (this.swingT >= 0) {
      const t = Math.min(1, this.swingT / SWING_TIME);
      const side = this.combo === 1 ? -1 : 1;
      arm = -2.9 + t * 2.5;
      roll = side * 0.6 * (1 - t);
      twist = side * (t - 0.5) * 1.3;
      if (this.combo === COMBO.length - 1) hop = Math.sin(t * Math.PI) * 0.7;
    }
    if (this.spinT > 0) {
      arm = -1.2;
      roll = -1.2;
      twist = (1 - this.spinT / SPIN_TIME) * Math.PI * 4;
      hop = Math.sin((1 - this.spinT / SPIN_TIME) * Math.PI) * 0.4;
    }
    p.legL.rotation.x = stride * 0.8;
    p.legR.rotation.x = -stride * 0.8;
    p.armL.rotation.x = -stride * 0.6;
    p.armR.rotation.set(arm, 0, roll);
    p.body.position.y = this.bodyHeight + Math.abs(stride) * 0.05 + Math.sin(this.clock * 3) * 0.015;
    p.body.rotation.x = this.dashT > 0 ? 0.5 : 0;
    this.node.rotation.y = this.facing + twist;
    this.pos.y = hop;
    this.node.visible = !(this.invuln > 0 && this.dashT <= 0 && Math.sin(this.clock * 45) > 0.2);
  }
}
