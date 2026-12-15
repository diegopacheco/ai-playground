import { BoxGeometry, BufferAttribute, BufferGeometry, Color, DynamicDrawUsage, InstancedMesh, Mesh, MeshStandardMaterial, type Scene } from "three";
import { CELL, CELLS, Cell, NX, NY, NZ, idx, xOf, type Offset } from "../sim/grid";
import { hash } from "../sim/rng";
import type { Soil } from "../sim/soil";
import type { Biome } from "../sim/vegetation";
import { wx, wy, wz } from "./coords";
import { GROUND_COLORS, SNOW, SOIL_COLORS } from "./palette";

export type SoilLook = { readonly cut: number; readonly biome: Biome; readonly snow: number };

const CHUNK = 8;
const CHUNKS = Math.ceil(NX / CHUNK);
const CHUNK_FACES = 8000;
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

type Chunk = {
  readonly mesh: Mesh;
  readonly pos: Float32Array;
  readonly nrm: Float32Array;
  readonly col: Float32Array;
};

function solidType(t: number): number {
  return t >= Cell.Topsoil ? t : 0;
}

export class SoilView {
  private readonly chunks: Chunk[];
  private readonly dirty = new Set<number>();
  private readonly seen = new Uint8Array(CELLS);
  private readonly water: InstancedMesh;
  private readonly color = new Color();
  private lookKey = "";
  private solidVersion = -1;
  private soil: Soil | undefined;
  private waterKey = "";

  constructor(scene: Scene) {
    const index = new Uint32Array(CHUNK_FACES * 6);
    for (let f = 0; f < CHUNK_FACES; f++) index.set([f * 4, f * 4 + 1, f * 4 + 2, f * 4, f * 4 + 2, f * 4 + 3], f * 6);
    const sharedIndex = new BufferAttribute(index, 1);
    const material = new MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0 });
    this.chunks = Array.from({ length: CHUNKS }, () => {
      const pos = new Float32Array(CHUNK_FACES * 12);
      const nrm = new Float32Array(CHUNK_FACES * 12);
      const col = new Float32Array(CHUNK_FACES * 12);
      const geo = new BufferGeometry();
      geo.setAttribute("position", new BufferAttribute(pos, 3).setUsage(DynamicDrawUsage));
      geo.setAttribute("normal", new BufferAttribute(nrm, 3).setUsage(DynamicDrawUsage));
      geo.setAttribute("color", new BufferAttribute(col, 3).setUsage(DynamicDrawUsage));
      geo.setIndex(sharedIndex);
      geo.setDrawRange(0, 0);
      const mesh = new Mesh(geo, material);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      scene.add(mesh);
      return { mesh, pos, nrm, col };
    });
    const waterMat = new MeshStandardMaterial({ color: 0x2f86d0, transparent: true, opacity: 0.62, roughness: 0.08, metalness: 0.1, emissive: 0x0b2a4a, emissiveIntensity: 0.6 });
    this.water = new InstancedMesh(new BoxGeometry(CELL, CELL, CELL), waterMat, 12000);
    this.water.frustumCulled = false;
    this.water.renderOrder = 5;
    scene.add(this.water);
  }

  update(soil: Soil, look: SoilLook): void {
    const lookKey = `${look.cut}|${look.biome}|${look.snow.toFixed(2)}`;
    if (lookKey !== this.lookKey) {
      this.lookKey = lookKey;
      for (let c = 0; c < CHUNKS; c++) this.dirty.add(c);
    }
    if (soil !== this.soil || soil.solidVersion !== this.solidVersion) {
      this.soil = soil;
      this.solidVersion = soil.solidVersion;
      this.markChanged(soil.cells);
    }
    for (const c of this.dirty) this.rebuildChunk(c, soil, look);
    this.dirty.clear();
    const waterKey = `${soil.waterVersion}|${look.cut}`;
    if (waterKey !== this.waterKey) {
      this.waterKey = waterKey;
      this.rebuildWater(soil, look.cut);
    }
  }

  private markChanged(cells: Uint8Array): void {
    for (let i = 0; i < CELLS; i++) {
      const t = solidType(cells[i] ?? 0);
      if (t === this.seen[i]) continue;
      this.seen[i] = t;
      const x = xOf(i);
      const c = Math.floor(x / CHUNK);
      this.dirty.add(c);
      if (x % CHUNK === 0 && c > 0) this.dirty.add(c - 1);
      if (x % CHUNK === CHUNK - 1 && c < CHUNKS - 1) this.dirty.add(c + 1);
    }
  }

  private rebuildChunk(c: number, soil: Soil, look: SoilLook): void {
    const ch = this.chunks[c];
    if (!ch) return;
    const cells = soil.cells;
    const ground = GROUND_COLORS[look.biome];
    const x0 = c * CHUNK;
    const x1 = Math.min(NX, x0 + CHUNK);
    let n = 0;
    for (let y = 0; y < NY; y++) {
      for (let z = look.cut; z < NZ; z++) {
        for (let x = x0; x < x1; x++) {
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
            if (n >= CHUNK_FACES) break;
            for (let k = 0; k < 4; k++) {
              const c = f.corners[k];
              if (!c) continue;
              const o = (n * 4 + k) * 3;
              ch.pos[o] = cx + c[0];
              ch.pos[o + 1] = cy + c[1];
              ch.pos[o + 2] = cz + c[2];
              ch.nrm[o] = f.normal[0];
              ch.nrm[o + 1] = f.normal[1];
              ch.nrm[o + 2] = f.normal[2];
              ch.col[o] = this.color.r;
              ch.col[o + 1] = this.color.g;
              ch.col[o + 2] = this.color.b;
            }
            n++;
          }
        }
      }
    }
    const g = ch.mesh.geometry;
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
    this.water.instanceMatrix.clearUpdateRanges();
    this.water.instanceMatrix.addUpdateRange(0, n * 16);
    this.water.instanceMatrix.needsUpdate = true;
  }
}
