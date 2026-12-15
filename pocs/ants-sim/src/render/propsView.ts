import { Color, InstancedMesh, MeshStandardMaterial, Object3D, type BufferGeometry, type Scene } from "three";
import { CELL, xOf, yOf, zOf } from "../sim/grid";
import type { Simulation } from "../sim/simulation";
import { FOOD_KINDS, type FoodKind } from "../sim/species";
import { PLANT_KINDS, type PlantKind } from "../sim/vegetation";
import { wx, wy, wz } from "./coords";
import type { Models } from "./models";

const FOOD_SIZE: Readonly<Record<FoodKind, number>> = { sugar: 0.36, apple: 0.55, seeds: 0.42, cricket: 0.5, leaf: 0.5, berries: 0.42 };
const PLANT_SIZE: Readonly<Record<PlantKind, number>> = {
  grass: 0.5, flower: 0.6, tree: 2.3, pine: 2.5, bush: 0.8, cactus: 1.5, mushroom: 0.5, fern: 0.8, shrub: 0.6, rock: 0.7,
};
const DESERT_GRASS = new Color(0xc9b26a);

function instanced(scene: Scene, geo: BufferGeometry, cap: number, shadow: boolean): InstancedMesh {
  const mesh = new InstancedMesh(geo, new MeshStandardMaterial({ vertexColors: true, roughness: 0.6 }), cap);
  mesh.castShadow = shadow;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  mesh.count = 0;
  scene.add(mesh);
  return mesh;
}

export class PropsView {
  private readonly foods: ReadonlyMap<FoodKind, InstancedMesh>;
  private readonly plants: ReadonlyMap<PlantKind, InstancedMesh>;
  private readonly corpses: InstancedMesh;
  private readonly dummy = new Object3D();
  private plantKey = "";

  constructor(scene: Scene, models: Models) {
    this.foods = new Map(FOOD_KINDS.map((k) => [k, instanced(scene, models.get(`food_${k}`), 40, true)] as const));
    this.plants = new Map(PLANT_KINDS.map((k) => [k, instanced(scene, models.get(`plant_${k}`), 120, true)] as const));
    const corpse = new InstancedMesh(models.get("ant"), new MeshStandardMaterial({ color: 0x3a3a3a, roughness: 0.8 }), 60);
    corpse.frustumCulled = false;
    corpse.count = 0;
    this.corpses = corpse;
    scene.add(corpse);
  }

  update(sim: Simulation, cut: number, biome: string): void {
    const counts = new Map<FoodKind, number>();
    let dead = 0;
    const d = this.dummy;
    for (const f of sim.world.foods) {
      if (f.source === "plant" || zOf(f.cell) < cut) continue;
      d.position.set(wx(xOf(f.cell) + 0.5), wy(yOf(f.cell)), wz(zOf(f.cell) + 0.5));
      d.rotation.set(0, f.id * 1.3, 0);
      if (f.source === "corpse") {
        if (dead >= 60) continue;
        d.rotation.set(0, f.id * 1.3, Math.PI);
        d.position.y += CELL * 0.25;
        d.scale.setScalar(CELL);
        d.updateMatrix();
        this.corpses.setMatrixAt(dead++, d.matrix);
        continue;
      }
      const mesh = this.foods.get(f.kind);
      const n = counts.get(f.kind) ?? 0;
      if (!mesh || n >= 40) continue;
      d.scale.setScalar(FOOD_SIZE[f.kind] * (0.35 + 0.65 * Math.sqrt(f.amount / f.max)));
      d.updateMatrix();
      mesh.setMatrixAt(n, d.matrix);
      counts.set(f.kind, n + 1);
    }
    for (const [kind, mesh] of this.foods) {
      mesh.count = counts.get(kind) ?? 0;
      mesh.instanceMatrix.needsUpdate = true;
    }
    this.corpses.count = dead;
    this.corpses.instanceMatrix.needsUpdate = true;
    this.updatePlants(sim, cut, biome);
  }

  private updatePlants(sim: Simulation, cut: number, biome: string): void {
    const key = `${sim.soil.solidVersion >> 4}|${cut}|${biome}|${sim.plants.length}|${sim.plants[0]?.id ?? 0}`;
    if (key === this.plantKey) return;
    this.plantKey = key;
    const counts = new Map<PlantKind, number>();
    const d = this.dummy;
    for (const p of sim.plants) {
      if (p.z < cut) continue;
      const mesh = this.plants.get(p.kind);
      const n = counts.get(p.kind) ?? 0;
      if (!mesh || n >= 120) continue;
      d.position.set(wx(p.x + 0.5), wy(sim.soil.ground(p.x, p.z)) - 0.02, wz(p.z + 0.5));
      d.rotation.set(0, p.rot, 0);
      d.scale.setScalar(PLANT_SIZE[p.kind] * p.scale);
      d.updateMatrix();
      mesh.setMatrixAt(n, d.matrix);
      if (p.kind === "grass" && biome === "desert") mesh.setColorAt(n, DESERT_GRASS);
      else mesh.setColorAt(n, new Color(1, 1, 1));
      counts.set(p.kind, n + 1);
    }
    for (const [kind, mesh] of this.plants) {
      mesh.count = counts.get(kind) ?? 0;
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  }
}
