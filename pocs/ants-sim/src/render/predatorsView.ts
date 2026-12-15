import { Mesh, type Scene } from "three";
import { CELL } from "../sim/grid";
import { PREDATORS, PREDATOR_KINDS, type Predator, type PredatorKind } from "../sim/predators";
import type { Simulation } from "../sim/simulation";
import { wx, wy, wz } from "./coords";
import type { Interp } from "./interp";
import { wiggleMaterial, type Wiggle } from "./materials";
import type { Models } from "./models";

const LEGS: Readonly<Record<PredatorKind, readonly [number, number]>> = {
  spider: [0.16, 0.6],
  beetle: [0.2, 0.5],
  lizard: [0.12, 0.35],
  antlion: [5, 0],
};

export class PredatorsView {
  private readonly meshes = new Map<number, Mesh>();
  private readonly mats: ReadonlyMap<PredatorKind, Wiggle>;

  constructor(private readonly scene: Scene, private readonly models: Models) {
    this.mats = new Map(PREDATOR_KINDS.map((k) => [k, wiggleMaterial(LEGS[k][0], LEGS[k][1], 0.35)] as const));
  }

  private meshFor(p: Predator): Mesh {
    const found = this.meshes.get(p.id);
    if (found) return found;
    const wiggle = this.mats.get(p.kind);
    if (!wiggle) throw new Error(`no material for ${p.kind}`);
    const mesh = new Mesh(this.models.get(p.kind), wiggle.material);
    mesh.castShadow = true;
    mesh.scale.setScalar(PREDATORS[p.kind].size);
    this.scene.add(mesh);
    this.meshes.set(p.id, mesh);
    return mesh;
  }

  update(sim: Simulation, time: number, interp: Interp): void {
    const alive = new Set<number>();
    for (const w of this.mats.values()) w.time.value = time;
    for (const p of sim.predators) {
      alive.add(p.id);
      const mesh = this.meshFor(p);
      const at = interp.at(p);
      const gx = Math.floor(at.x);
      const gz = Math.floor(at.z);
      const ground = wy(sim.soil.ground(gx, gz));
      const sink = p.kind === "antlion" ? PREDATORS.antlion.size * 0.2 : 0;
      const bob = p.moving ? Math.abs(Math.sin(time * 14)) * CELL * 0.15 : 0;
      mesh.position.set(wx(at.x), ground - sink + bob, wz(at.z));
      mesh.rotation.y = Math.atan2(p.hx, -p.hz) + (p.kind === "lizard" && p.moving ? Math.sin(time * 10) * 0.12 : 0);
    }
    for (const [id, mesh] of this.meshes) {
      if (alive.has(id)) continue;
      this.scene.remove(mesh);
      this.meshes.delete(id);
    }
  }

  clear(): void {
    for (const mesh of this.meshes.values()) this.scene.remove(mesh);
    this.meshes.clear();
  }
}
