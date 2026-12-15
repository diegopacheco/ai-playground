export const NX = 96;
export const NY = 56;
export const NZ = 20;
export const CELL = 0.25;
export const LAYER = NX * NZ;
export const CELLS = NX * NY * NZ;

export const Cell = {
  Air: 0,
  Water: 1,
  Topsoil: 2,
  Loam: 3,
  Clay: 4,
  Sand: 5,
  Gravel: 6,
  Bedrock: 7,
  Mound: 8,
} as const;

export type Offset = readonly [number, number, number];

export const AXES: readonly Offset[] = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];

export const MOVES: readonly Offset[] = [...AXES, [1, 0, 1], [1, 0, -1], [-1, 0, 1], [-1, 0, -1]];

export function idx(x: number, y: number, z: number): number {
  return x + NX * z + LAYER * y;
}

export function xOf(i: number): number {
  return i % NX;
}

export function zOf(i: number): number {
  return Math.floor(i / NX) % NZ;
}

export function yOf(i: number): number {
  return Math.floor(i / LAYER);
}

export function inBounds(x: number, y: number, z: number): boolean {
  return x >= 0 && x < NX && y >= 0 && y < NY && z >= 0 && z < NZ;
}

export function offset(i: number, o: Offset): number {
  const x = xOf(i) + o[0];
  const y = yOf(i) + o[1];
  const z = zOf(i) + o[2];
  return inBounds(x, y, z) ? idx(x, y, z) : -1;
}
