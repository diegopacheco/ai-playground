import { AdditiveBlending, BufferAttribute, BufferGeometry, Color, DynamicDrawUsage, InstancedMesh, Matrix4, MeshStandardMaterial, Object3D, PlaneGeometry, Points, PointsMaterial, type Scene, DoubleSide } from "three";

export type Effects = {
  readonly sparkle: (x: number, y: number, z: number, size: number) => void;
  readonly confetti: (halfWidth: number, halfDepth: number) => void;
  readonly tick: (now: number) => void;
  readonly clear: () => void;
};

type Burst = { readonly points: Points; readonly velocity: Float32Array; readonly born: number; readonly life: number };

const SPARKS = 26;
const CONFETTI = 420;
const PALETTE = [0xf2c46d, 0xe8563f, 0x4fb3a9, 0xf4ede2, 0x7d6bd1, 0xffa35c] as const;

export function createEffects(scene: Scene): Effects {
  const bursts: Burst[] = [];
  const sparkMat = new PointsMaterial({ color: 0xffe0a0, size: 0.14, transparent: true, blending: AdditiveBlending, depthWrite: false });

  const confettiMesh = new InstancedMesh(new PlaneGeometry(0.16, 0.08), new MeshStandardMaterial({ side: DoubleSide, roughness: 0.6 }), CONFETTI);
  confettiMesh.instanceMatrix.setUsage(DynamicDrawUsage);
  confettiMesh.visible = false;
  confettiMesh.frustumCulled = false;
  scene.add(confettiMesh);
  const flakes = Array.from({ length: CONFETTI }, () => ({ x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, rx: 0, ry: 0, spin: 0 }));
  let confettiStart = -1;
  let last = 0;
  const dummy = new Object3D();
  const color = new Color();

  return {
    sparkle: (x, y, z, size) => {
      const pos = new Float32Array(SPARKS * 3);
      const velocity = new Float32Array(SPARKS * 3);
      for (let i = 0; i < SPARKS; i++) {
        const a = Math.random() * Math.PI * 2;
        const s = (0.6 + Math.random()) * size * 2.2;
        pos.set([x, y, z], i * 3);
        velocity.set([Math.cos(a) * s, (0.8 + Math.random()) * size * 3, Math.sin(a) * s], i * 3);
      }
      const geometry = new BufferGeometry();
      geometry.setAttribute("position", new BufferAttribute(pos, 3));
      const material = sparkMat.clone();
      material.size = Math.max(0.05, size * 0.12);
      const points = new Points(geometry, material);
      scene.add(points);
      bursts.push({ points, velocity, born: performance.now(), life: 650 });
    },
    confetti: (halfWidth, halfDepth) => {
      confettiStart = performance.now();
      confettiMesh.visible = true;
      const scale = Math.max(halfWidth, halfDepth) / 6;
      confettiMesh.scale.setScalar(1);
      flakes.forEach((f, i) => {
        f.x = (Math.random() - 0.5) * halfWidth * 2;
        f.z = (Math.random() - 0.5) * halfDepth * 2;
        f.y = 6 * scale + Math.random() * 8 * scale;
        f.vx = (Math.random() - 0.5) * 1.5 * scale;
        f.vz = (Math.random() - 0.5) * 1.5 * scale;
        f.vy = -(1.2 + Math.random() * 1.6) * scale;
        f.rx = Math.random() * Math.PI;
        f.ry = Math.random() * Math.PI;
        f.spin = (Math.random() - 0.5) * 9;
        confettiMesh.setColorAt(i, color.set(PALETTE[i % PALETTE.length] ?? 0xffffff));
      });
      if (confettiMesh.instanceColor) confettiMesh.instanceColor.needsUpdate = true;
      confettiMesh.userData = { scale };
    },
    tick: (now) => {
      const dt = Math.min(0.05, (now - (last || now)) / 1000);
      last = now;
      for (let b = bursts.length - 1; b >= 0; b--) {
        const burst = bursts[b];
        if (!burst) continue;
        const age = now - burst.born;
        const attr = burst.points.geometry.getAttribute("position");
        for (let i = 0; i < SPARKS; i++) {
          burst.velocity[i * 3 + 1] = (burst.velocity[i * 3 + 1] ?? 0) - 9.8 * dt;
          attr.setXYZ(i, attr.getX(i) + (burst.velocity[i * 3] ?? 0) * dt, attr.getY(i) + (burst.velocity[i * 3 + 1] ?? 0) * dt, attr.getZ(i) + (burst.velocity[i * 3 + 2] ?? 0) * dt);
        }
        attr.needsUpdate = true;
        const material = burst.points.material;
        if (material instanceof PointsMaterial) material.opacity = Math.max(0, 1 - age / burst.life);
        if (age > burst.life) {
          scene.remove(burst.points);
          burst.points.geometry.dispose();
          if (material instanceof PointsMaterial) material.dispose();
          bursts.splice(b, 1);
        }
      }
      if (confettiStart < 0) return;
      const age = now - confettiStart;
      if (age > 9000) {
        confettiMesh.visible = false;
        confettiStart = -1;
        return;
      }
      const m = new Matrix4();
      flakes.forEach((f, i) => {
        if (f.y > 0.02) {
          f.x += f.vx * dt;
          f.y = Math.max(0.02, f.y + f.vy * dt);
          f.z += f.vz * dt;
          f.rx += f.spin * dt;
          f.ry += f.spin * 0.7 * dt;
        }
        dummy.position.set(f.x, f.y, f.z);
        dummy.rotation.set(f.rx, f.ry, 0);
        dummy.updateMatrix();
        m.copy(dummy.matrix);
        confettiMesh.setMatrixAt(i, m);
      });
      confettiMesh.instanceMatrix.needsUpdate = true;
    },
    clear: () => {
      confettiStart = -1;
      confettiMesh.visible = false;
      for (const b of bursts) scene.remove(b.points);
      bursts.length = 0;
    },
  };
}
