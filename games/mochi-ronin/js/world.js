import * as THREE from 'three';
import { spawn, toonMaterial } from './assets.js';

export const ARENA = 34;
export const CHEST_SPOTS = [[-24, -14], [24, -16], [3, 27]];
const SKY = 0x9ad8ff;
const PETALS = 90;

function seeded(seed) {
  let s = seed;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function disc(radius, color, y) {
  const mesh = new THREE.Mesh(new THREE.CircleGeometry(radius, 64), toonMaterial(color));
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.y = y;
  mesh.receiveShadow = true;
  return mesh;
}

export function createWorld(canvas) {
  const touch = matchMedia('(pointer: coarse)').matches;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, touch ? 1.5 : 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(SKY);
  scene.fog = new THREE.Fog(SKY, 45, 110);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.5, 300);

  scene.add(new THREE.HemisphereLight(0xffffff, 0xbfe8a8, 1.7));
  const sun = new THREE.DirectionalLight(0xfff2d6, 2.3);
  sun.castShadow = true;
  sun.shadow.mapSize.setScalar(touch ? 1024 : 2048);
  sun.shadow.camera.left = sun.shadow.camera.bottom = -26;
  sun.shadow.camera.right = sun.shadow.camera.top = 26;
  sun.shadow.camera.far = 90;
  sun.shadow.bias = -0.0005;
  scene.add(sun, sun.target);

  scene.add(disc(400, 0x58c4f0, -0.5), disc(ARENA + 11, 0xf6e6b0, -0.06), disc(ARENA + 7.5, 0x8fd66b, 0));

  const rng = seeded(11);
  const colliders = [];
  const blocked = (x, z, pad) => Math.hypot(x, z) < 7
    || CHEST_SPOTS.some(([cx, cz]) => Math.hypot(x - cx, z - cz) < 4)
    || colliders.some(c => Math.hypot(x - c.x, z - c.z) < c.r + pad);
  const place = (name, x, z, scale, radius, turn = rng() * Math.PI * 2) => {
    const node = spawn(name, true);
    node.position.set(x, 0, z);
    node.scale.setScalar(scale);
    node.rotation.y = turn;
    scene.add(node);
    if (radius) colliders.push({ x, z, r: radius });
  };
  const scatter = (name, count, scale, radius, limit = ARENA - 2) => {
    for (let i = 0, tries = 0; i < count && tries < count * 30; tries++) {
      const angle = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng()) * limit;
      const x = Math.cos(angle) * dist;
      const z = Math.sin(angle) * dist;
      if (blocked(x, z, radius + 1.2)) continue;
      place(name, x, z, scale * (0.85 + rng() * 0.4), radius);
      i++;
    }
  };

  for (let i = 0; i < 20; i++) {
    const patch = disc(2 + rng() * 4, 0xa5e27f, 0.01 + i * 0.0005);
    const angle = rng() * Math.PI * 2;
    const dist = rng() * ARENA;
    patch.position.x = Math.cos(angle) * dist;
    patch.position.z = Math.sin(angle) * dist;
    scene.add(patch);
  }

  place('torii', 0, -ARENA + 3, 1.5, 0, 0);
  colliders.push({ x: -2.1, z: -ARENA + 3, r: 0.5 }, { x: 2.1, z: -ARENA + 3, r: 0.5 });
  for (const side of [-1, 1]) place('lantern', side * 4.5, -ARENA + 6, 1.2, 0.5, 0);
  for (let i = 0; i < 46; i++) {
    const angle = (i / 46) * Math.PI * 2;
    if (Math.abs(angle - Math.PI * 1.5) < 0.16) continue;
    const dist = ARENA + 2.2 + rng() * 3.6;
    place(i % 3 === 0 ? 'pine' : 'sakura', Math.cos(angle) * dist, Math.sin(angle) * dist, 1.2 + rng() * 0.7, 0);
  }
  scatter('sakura', 7, 1.15, 0.5);
  scatter('pine', 4, 1.1, 0.4);
  scatter('bamboo', 6, 1, 0.6);
  scatter('rock', 12, 1.1, 0.85);
  scatter('lantern', 5, 1.1, 0.45);
  for (const name of ['flower0', 'flower1', 'flower2']) scatter(name, 34, 1.3, 0, ARENA + 5);
  scatter('grass', 120, 1.2, 0, ARENA + 5);

  const petalSpots = new Float32Array(PETALS * 3);
  for (let i = 0; i < PETALS * 3; i++) petalSpots[i] = (Math.random() - 0.5) * (i % 3 === 1 ? 14 : 50) + (i % 3 === 1 ? 7 : 0);
  const petalGeometry = new THREE.BufferGeometry();
  petalGeometry.setAttribute('position', new THREE.BufferAttribute(petalSpots, 3));
  const petals = new THREE.Points(petalGeometry, new THREE.PointsMaterial({ color: 0xffc2dc, size: 0.16, transparent: true, opacity: 0.95 }));
  petals.frustumCulled = false;
  scene.add(petals);

  function resize() {
    renderer.setSize(innerWidth, innerHeight, false);
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
  }
  addEventListener('resize', resize);
  resize();

  return {
    renderer, scene, camera,
    confine(pos, radius) {
      for (const c of colliders) {
        const dx = pos.x - c.x;
        const dz = pos.z - c.z;
        const dist = Math.hypot(dx, dz) || 0.001;
        const gap = c.r + radius - dist;
        if (gap > 0) {
          pos.x += (dx / dist) * gap;
          pos.z += (dz / dist) * gap;
        }
      }
      const far = Math.hypot(pos.x, pos.z);
      if (far > ARENA) {
        pos.x *= ARENA / far;
        pos.z *= ARENA / far;
      }
    },
    follow(target, time, dt) {
      sun.position.set(target.x + 14, 26, target.z + 9);
      sun.target.position.copy(target);
      for (let i = 0; i < PETALS; i++) {
        const k = i * 3;
        petalSpots[k] += Math.sin(time + i) * dt * 0.8 + dt * 0.5;
        petalSpots[k + 1] -= dt * (0.7 + (i % 5) * 0.12);
        if (petalSpots[k + 1] < 0) {
          petalSpots[k] = target.x + (Math.random() - 0.5) * 50;
          petalSpots[k + 1] = 12 + Math.random() * 4;
          petalSpots[k + 2] = target.z + (Math.random() - 0.5) * 40;
        }
      }
      petalGeometry.attributes.position.needsUpdate = true;
    },
  };
}
