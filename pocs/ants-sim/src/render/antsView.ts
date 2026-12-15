import { Color, InstancedMesh, MeshStandardMaterial, Object3D, SphereGeometry, type Scene } from "three";
import { CELL, xOf, yOf, zOf } from "../sim/grid";
import type { Simulation } from "../sim/simulation";
import type { Ant } from "../sim/types";
import { wx, wy, wz } from "./coords";
import type { Interp } from "./interp";
import { wiggleMaterial, type Wiggle } from "./materials";
import type { Models } from "./models";
import { FOOD_COLORS, SOIL_COLORS } from "./palette";

const PER_COLONY = 420;
const CARRY_CAP = 2600;
const BROOD_PER_COLONY = 24;

export class AntsView {
  private readonly scene: Scene;
  private readonly models: Models;
  private readonly wiggle: Wiggle;
  private meshes: InstancedMesh[] = [];
  private readonly queens: InstancedMesh;
  private readonly carry: InstancedMesh;
  private readonly brood: InstancedMesh;
  private readonly dummy = new Object3D();
  private readonly tint = new Color();

  constructor(scene: Scene, models: Models) {
    this.scene = scene;
    this.models = models;
    this.wiggle = wiggleMaterial(0.15, 0.55, 0.32);
    this.queens = new InstancedMesh(models.get("queen"), wiggleMaterial(0.2, 0.3, 0.3).material, 6);
    this.queens.castShadow = true;
    this.queens.frustumCulled = false;
    this.carry = new InstancedMesh(new SphereGeometry(1, 8, 6), new MeshStandardMaterial({ roughness: 0.7 }), CARRY_CAP);
    this.carry.frustumCulled = false;
    this.brood = new InstancedMesh(new SphereGeometry(1, 10, 8), new MeshStandardMaterial({ color: 0xfff6e0, roughness: 0.4, emissive: 0x2a2010 }), BROOD_PER_COLONY * 6);
    this.brood.frustumCulled = false;
    scene.add(this.queens, this.carry, this.brood);
  }

  reset(sim: Simulation): void {
    for (const m of this.meshes) this.scene.remove(m);
    this.meshes = sim.colonies.map(() => {
      const mesh = new InstancedMesh(this.models.get("ant"), this.wiggle.material, PER_COLONY);
      mesh.castShadow = true;
      mesh.frustumCulled = false;
      this.scene.add(mesh);
      return mesh;
    });
  }

  private place(a: Ant, length: number, x: number, y: number, z: number): void {
    const d = this.dummy;
    d.position.set(wx(x), wy(y) + 0.005, wz(z));
    const flat = Math.hypot(a.hx, a.hz);
    const yaw = flat > 0 ? Math.atan2(a.hx, -a.hz) : d.rotation.y;
    const pitch = a.hy === 0 ? 0 : -Math.atan2(a.hy, Math.max(flat, 0.0001)) * 0.9;
    d.rotation.set(pitch, yaw, 0, "YXZ");
    d.scale.setScalar(length);
    d.updateMatrix();
  }

  update(sim: Simulation, cut: number, time: number, interp: Interp): void {
    this.wiggle.time.value = time;
    const counts = this.meshes.map(() => 0);
    let carried = 0;
    for (const a of sim.ants) {
      if (!a.alive || a.z < cut) continue;
      const mesh = this.meshes[a.colony];
      const col = sim.colonies[a.colony];
      if (!mesh || !col) continue;
      const n = counts[a.colony] ?? 0;
      if (n >= PER_COLONY) continue;
      const length = col.species.size * CELL;
      const at = interp.at(a);
      this.place(a, length, at.x, at.y, at.z);
      mesh.setMatrixAt(n, this.dummy.matrix);
      counts[a.colony] = n + 1;
      if (a.carry.kind !== "none" && carried < CARRY_CAP) {
        const d = this.dummy;
        const fwd = length * 0.55;
        d.position.set(wx(at.x) + Math.sin(d.rotation.y) * fwd, wy(at.y) + length * 0.32, wz(at.z) + Math.cos(d.rotation.y) * fwd);
        d.scale.setScalar(a.carry.kind === "soil" ? length * 0.22 : length * 0.26);
        d.updateMatrix();
        this.carry.setMatrixAt(carried, d.matrix);
        const color = a.carry.kind === "soil" ? SOIL_COLORS[a.carry.cell] : FOOD_COLORS[a.carry.food];
        if (color) this.carry.setColorAt(carried, color);
        carried++;
      }
    }
    this.meshes.forEach((mesh, k) => {
      const col = sim.colonies[k];
      if (!col) return;
      this.tint.set(col.species.color);
      const n = counts[k] ?? 0;
      for (let i = 0; i < n; i++) mesh.setColorAt(i, this.tint);
      mesh.count = n;
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    });
    this.carry.count = carried;
    this.carry.instanceMatrix.needsUpdate = true;
    if (this.carry.instanceColor) this.carry.instanceColor.needsUpdate = true;
    this.updateQueens(sim, cut);
  }

  private updateQueens(sim: Simulation, cut: number): void {
    let q = 0;
    let b = 0;
    for (const col of sim.colonies) {
      const queen = col.queen;
      if (queen.alive && queen.z >= cut) {
        queen.hx = 1;
        queen.hz = 0;
        this.place(queen, col.species.size * CELL * 1.7, queen.x, queen.y, queen.z);
        this.queens.setMatrixAt(q, this.dummy.matrix);
        this.tint.set(col.species.color);
        this.queens.setColorAt(q, this.tint);
        q++;
      }
      const shown = Math.min(col.brood.length, BROOD_PER_COLONY);
      for (let k = 0; k < shown; k++) {
        const cell = col.chamber[(k * 7) % col.chamber.length];
        if (cell === undefined || zOf(cell) < cut) continue;
        const grown = 1 - (col.brood[k] ?? 0) / col.species.devTime;
        const d = this.dummy;
        d.position.set(wx(xOf(cell) + 0.3 + (k % 3) * 0.2), wy(yOf(cell)) + 0.03, wz(zOf(cell) + 0.3 + ((k >> 2) % 2) * 0.35));
        d.rotation.set(0, k, Math.PI / 2);
        d.scale.set(0.028 + grown * 0.02, 0.05 + grown * 0.04, 0.028 + grown * 0.02);
        d.updateMatrix();
        this.brood.setMatrixAt(b, d.matrix);
        b++;
      }
    }
    this.queens.count = q;
    this.queens.instanceMatrix.needsUpdate = true;
    if (this.queens.instanceColor) this.queens.instanceColor.needsUpdate = true;
    this.brood.count = b;
    this.brood.instanceMatrix.needsUpdate = true;
  }
}
