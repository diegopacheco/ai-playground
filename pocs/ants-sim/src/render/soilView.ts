import { BoxGeometry, BufferAttribute, BufferGeometry, Color, DynamicDrawUsage, InstancedMesh, Mesh, MeshStandardMaterial, type Scene } from "three";
import { CELL, Cell, NX, NY, NZ, idx, type Offset } from "../sim/grid";
import { hash } from "../sim/rng";
import type { Soil } from "../sim/soil";
import type { Biome } from "../sim/vegetation";
import { wx, wy, wz } from "./coords";
import { GROUND_COLORS, SNOW, SOIL_COLORS } from "./palette";

export type SoilLook = { readonly cut: number; readonly biome: Biome; readonly snow: number };

const MAX_FACES = 160000;
const H = CELL / 2;

type Face = { readonly dir: Offset; readonly corners: readonly (readonly [number, number, number])[]; readonly normal: readonly [number, number, number] };

function face(n: readonly [number, number, number], u: readonly [number, number, number], v: readonly [number, number, number], dir: Offset): Face {
  const axis = (k: 0 | 1 | 2, su: number, sv: number) => (n[k] + su * u[k] + sv * v[k]) * H;
  const at = (su: number, sv: number): readonly [number, number, number] => [axis(0, su, sv), axis(1, su, sv), axis(2, su, sv)];
  return { dir, normal: n, corners: [at(-1, -1), at(1, -1), at(1, 1), at(-1, 1)] };
}

const X = [1, 0, 0] as const;
const Y = [0, 1, 0] as const;
const Z = [0, 0, 1] as const;
const FACES: readonly Face[] = [
  face(X, Y, Z, [1, 0, 0]),
  face([-1, 0, 0], Z, Y, [-1, 0, 0]),
  face(Y, Z, X, [0, 1, 0]),
  face([0, -1, 0], X, Z, [0, -1, 0]),
  face([0, 0, -1], Y, X, [0, 0, 1]),
  face(Z, X, Y, [0, 0, -1]),
];

function solidAt(cells: Uint8Array, x: number, y: number, z: number, cut: number): boolean {
  if (x < 0 || x >= NX || y < 0 || y >= NY || z < cut || z >= NZ) return false;
  return (cells[idx(x, y, z)] ?? 0) >= Cell.Topsoil;
}

export class SoilView {
  private readonly mesh: Mesh;
  private readonly pos = new Float32Array(MAX_FACES * 12);
  private readonly nrm = new Float32Array(MAX_FACES * 12);
  private readonly col = new Float32Array(MAX_FACES * 12);
  private readonly water: InstancedMesh;
  private readonly color = new Color();
  private solidKey = "";
  private waterKey = "";

  constructor(scene: Scene) {
    const geo = new BufferGeometry();
    geo.setAttribute("position", new BufferAttribute(this.pos, 3).setUsage(DynamicDrawUsage));
    geo.setAttribute("normal", new BufferAttribute(this.nrm, 3).setUsage(DynamicDrawUsage));
    geo.setAttribute("color", new BufferAttribute(this.col, 3).setUsage(DynamicDrawUsage));
    const index = new Uint32Array(MAX_FACES * 6);
    for (let f = 0; f < MAX_FACES; f++) index.set([f * 4, f * 4 + 1, f * 4 + 2, f * 4, f * 4 + 2, f * 4 + 3], f * 6);
    geo.setIndex(new BufferAttribute(index, 1));
    this.mesh = new Mesh(geo, new MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0 }));
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.mesh.frustumCulled = false;
    const waterMat = new MeshStandardMaterial({ color: 0x2f86d0, transparent: true, opacity: 0.62, roughness: 0.08, metalness: 0.1, emissive: 0x0b2a4a, emissiveIntensity: 0.6 });
    this.water = new InstancedMesh(new BoxGeometry(CELL, CELL, CELL), waterMat, 12000);
    this.water.frustumCulled = false;
    this.water.renderOrder = 5;
    scene.add(this.mesh, this.water);
  }

  update(soil: Soil, look: SoilLook): void {
    const solidKey = `${soil.solidVersion}|${look.cut}|${look.biome}|${look.snow.toFixed(2)}`;
    if (solidKey !== this.solidKey) {
      this.solidKey = solidKey;
      this.rebuildSolid(soil, look);
    }
    const waterKey = `${soil.waterVersion}|${look.cut}`;
    if (waterKey !== this.waterKey) {
      this.waterKey = waterKey;
      this.rebuildWater(soil, look.cut);
    }
  }

  private rebuildSolid(soil: Soil, look: SoilLook): void {
    const cells = soil.cells;
    const ground = GROUND_COLORS[look.biome];
    let n = 0;
    for (let y = 0; y < NY; y++) {
      for (let z = look.cut; z < NZ; z++) {
        for (let x = 0; x < NX; x++) {
          const t = cells[idx(x, y, z)] ?? 0;
          if (t < Cell.Topsoil) continue;
          const top = y === soil.ground(x, z) - 1;
          const base = SOIL_COLORS[t] ?? SOIL_COLORS[Cell.Loam];
          if (!base) continue;
          this.color.copy(top && t === Cell.Topsoil ? ground : base);
          if (top && look.snow > 0) this.color.lerp(SNOW, look.snow);
          this.color.multiplyScalar(0.84 + hash(x, y, z, 9) * 0.3);
          const cx = wx(x + 0.5);
          const cy = wy(y + 0.5);
          const cz = wz(z + 0.5);
          for (const f of FACES) {
            if (f.dir[1] < 0 && y === 0) continue;
            if (solidAt(cells, x + f.dir[0], y + f.dir[1], z + f.dir[2], look.cut)) continue;
            if (n >= MAX_FACES) break;
            for (let k = 0; k < 4; k++) {
              const c = f.corners[k];
              if (!c) continue;
              const o = (n * 4 + k) * 3;
              this.pos[o] = cx + c[0];
              this.pos[o + 1] = cy + c[1];
              this.pos[o + 2] = cz + c[2];
              this.nrm[o] = f.normal[0];
              this.nrm[o + 1] = f.normal[1];
              this.nrm[o + 2] = f.normal[2];
              this.col[o] = this.color.r;
              this.col[o + 1] = this.color.g;
              this.col[o + 2] = this.color.b;
            }
            n++;
          }
        }
      }
    }
    const g = this.mesh.geometry;
    g.setDrawRange(0, n * 6);
    for (const name of ["position", "normal", "color"]) {
      const attr = g.getAttribute(name);
      if (attr instanceof BufferAttribute) {
        attr.clearUpdateRanges();
        attr.addUpdateRange(0, n * 12);
        attr.needsUpdate = true;
      }
    }
  }

  private rebuildWater(soil: Soil, cut: number): void {
    const cells = soil.cells;
    const m = this.water.instanceMatrix.array;
    let n = 0;
    const cap = this.water.instanceMatrix.count;
    for (let y = 0; y < NY && n < cap; y++) {
      for (let z = cut; z < NZ && n < cap; z++) {
        for (let x = 0; x < NX && n < cap; x++) {
          if (cells[idx(x, y, z)] !== Cell.Water) continue;
          const o = n * 16;
          m[o] = 1; m[o + 5] = 1; m[o + 10] = 1; m[o + 15] = 1;
          m[o + 12] = wx(x + 0.5);
          m[o + 13] = wy(y + 0.5);
          m[o + 14] = wz(z + 0.5);
          n++;
        }
      }
    }
    this.water.count = n;
    this.water.instanceMatrix.needsUpdate = true;
  }
}
