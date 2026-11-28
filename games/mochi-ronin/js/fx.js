import * as THREE from 'three';

const GRAVITY = 16;

export class Fx {
  constructor(scene, layer) {
    this.scene = scene;
    this.layer = layer;
    this.bits = [];
    this.fades = [];
    this.texts = [];
    this.shake = 0;
    this.bitGeometry = new THREE.OctahedronGeometry(0.14);
    this.discGeometry = new THREE.CircleGeometry(1, 40);
    this.paints = new Map();
    this.point = new THREE.Vector3();
  }

  paint(color) {
    if (!this.paints.has(color)) this.paints.set(color, new THREE.MeshBasicMaterial({ color }));
    return this.paints.get(color);
  }

  burst(pos, color, count = 8, speed = 5, height = 0.8) {
    for (let i = 0; i < count; i++) {
      const mesh = new THREE.Mesh(this.bitGeometry, this.paint(color));
      mesh.position.set(pos.x, pos.y + height, pos.z);
      const angle = Math.random() * Math.PI * 2;
      const push = speed * (0.4 + Math.random() * 0.6);
      const velocity = new THREE.Vector3(Math.cos(angle) * push, 2 + Math.random() * speed, Math.sin(angle) * push);
      this.scene.add(mesh);
      this.bits.push({ mesh, velocity, life: 0.35 + Math.random() * 0.35 });
    }
  }

  fade(mesh, life, from, to) {
    this.scene.add(mesh);
    this.fades.push({ mesh, life, total: life, from, to, opacity: mesh.material.opacity });
  }

  disc(pos, radius, color, life) {
    const mesh = new THREE.Mesh(this.discGeometry, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.4, depthWrite: false }));
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(pos.x, 0.05, pos.z);
    this.fade(mesh, life, radius * 0.15, radius);
  }

  arc(pos, facing, reach, color, around) {
    const span = around ? Math.PI * 2 : Math.PI * 0.85;
    const geometry = new THREE.RingGeometry(reach * 0.45, reach, 28, 1, -Math.PI / 2 - span / 2, span);
    geometry.rotateX(-Math.PI / 2);
    const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85, side: THREE.DoubleSide, depthWrite: false }));
    mesh.position.set(pos.x, 0.75, pos.z);
    mesh.rotation.y = facing;
    this.fade(mesh, 0.16, 0.75, 1.05);
  }

  text(pos, words, kind) {
    const el = document.createElement('div');
    el.className = 'float ' + kind;
    el.textContent = words;
    this.layer.append(el);
    this.texts.push({ el, pos: new THREE.Vector3(pos.x + (Math.random() - 0.5) * 0.6, pos.y + 1.7, pos.z), life: 0.9 });
  }

  kick(amount) {
    this.shake = Math.max(this.shake, amount);
  }

  clear() {
    for (const b of this.bits) this.scene.remove(b.mesh);
    for (const f of this.fades) this.scene.remove(f.mesh);
    for (const t of this.texts) t.el.remove();
    this.bits = [];
    this.fades = [];
    this.texts = [];
  }

  update(dt, camera) {
    this.shake = Math.max(0, this.shake - dt * 2.5);
    this.bits = this.bits.filter(b => {
      b.life -= dt;
      b.velocity.y -= GRAVITY * dt;
      b.mesh.position.addScaledVector(b.velocity, dt);
      b.mesh.rotation.x += dt * 9;
      b.mesh.scale.setScalar(Math.max(0.05, b.life * 2));
      if (b.life > 0 && b.mesh.position.y > 0) return true;
      this.scene.remove(b.mesh);
      return false;
    });
    this.fades = this.fades.filter(f => {
      f.life -= dt;
      const t = 1 - Math.max(0, f.life) / f.total;
      f.mesh.scale.setScalar(f.from + (f.to - f.from) * t);
      f.mesh.material.opacity = f.opacity * (1 - t * t);
      if (f.life > 0) return true;
      this.scene.remove(f.mesh);
      f.mesh.material.dispose();
      return false;
    });
    this.texts = this.texts.filter(t => {
      t.life -= dt;
      t.pos.y += dt * 1.4;
      this.point.copy(t.pos).project(camera);
      const x = (this.point.x * 0.5 + 0.5) * innerWidth;
      const y = (-this.point.y * 0.5 + 0.5) * innerHeight;
      t.el.style.transform = 'translate(' + x + 'px,' + y + 'px) translate(-50%,-50%)';
      t.el.style.opacity = Math.min(1, t.life * 3);
      if (t.life > 0) return true;
      t.el.remove();
      return false;
    });
  }
}
