import { CELLS, Cell, NX, NY, NZ, idx, xOf, yOf, zOf } from "./grid";

export const HARDNESS: readonly number[] = [0, 0, 0.3, 0.45, 0.75, 0.15, 0.6, 1, 0.1];
export const SOAK: readonly number[] = [0, 0, 0.012, 0.006, 0, 0.03, 0.015, 0, 0.02];

export class Soil {
  readonly cells = new Uint8Array(CELLS);
  readonly top = new Uint8Array(NX * NZ);
  solidVersion = 0;
  waterVersion = 0;
  waterCount = 0;

  isSolid(i: number): boolean {
    return (this.cells[i] ?? 0) >= Cell.Topsoil;
  }

  isAir(i: number): boolean {
    return this.cells[i] === Cell.Air;
  }

  isWater(i: number): boolean {
    return this.cells[i] === Cell.Water;
  }

  set(i: number, t: number): void {
    const prev = this.cells[i] ?? 0;
    if (prev === t) return;
    this.cells[i] = t;
    if (prev === Cell.Water) this.waterCount--;
    if (t === Cell.Water) this.waterCount++;
    if (prev === Cell.Water || t === Cell.Water) this.waterVersion++;
    if (prev >= Cell.Topsoil || t >= Cell.Topsoil) {
      this.solidVersion++;
      this.updateTop(i, t >= Cell.Topsoil);
    }
  }

  private updateTop(i: number, solid: boolean): void {
    const col = xOf(i) + NX * zOf(i);
    const y = yOf(i);
    const current = this.top[col] ?? 0;
    if (solid && y + 1 > current) this.top[col] = y + 1;
    else if (!solid && y + 1 === current) this.refreshTop(xOf(i), zOf(i));
  }

  refreshTop(x: number, z: number): void {
    let y = NY - 1;
    while (y >= 0 && (this.cells[idx(x, y, z)] ?? 0) < Cell.Topsoil) y--;
    this.top[x + NX * z] = y + 1;
  }

  refreshAll(): void {
    for (let x = 0; x < NX; x++) for (let z = 0; z < NZ; z++) this.refreshTop(x, z);
    let water = 0;
    for (let i = 0; i < CELLS; i++) if (this.cells[i] === Cell.Water) water++;
    this.waterCount = water;
    this.solidVersion++;
    this.waterVersion++;
  }

  ground(x: number, z: number): number {
    return this.top[x + NX * z] ?? 0;
  }

  covered(i: number): boolean {
    return yOf(i) < this.ground(xOf(i), zOf(i));
  }

  hasSolidNeighbor(i: number): boolean {
    const x = xOf(i);
    const y = yOf(i);
    const z = zOf(i);
    for (let dy = -1; dy <= 1; dy++) {
      const ny = y + dy;
      if (ny < 0 || ny >= NY) continue;
      for (let dz = -1; dz <= 1; dz++) {
        const nz = z + dz;
        if (nz < 0 || nz >= NZ) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= NX) continue;
          if ((this.cells[idx(nx, ny, nz)] ?? 0) >= Cell.Topsoil) return true;
        }
      }
    }
    return false;
  }

  walkable(i: number): boolean {
    return this.isAir(i) && this.hasSolidNeighbor(i);
  }
}
