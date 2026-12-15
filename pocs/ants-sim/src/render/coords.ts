import { CELL, NX, NY, NZ } from "../sim/grid";

export const WIDTH = NX * CELL;
export const HEIGHT = NY * CELL;
export const DEPTH = NZ * CELL;

export function wx(cx: number): number {
  return cx * CELL - WIDTH / 2;
}

export function wy(cy: number): number {
  return cy * CELL;
}

export function wz(cz: number): number {
  return DEPTH / 2 - cz * CELL;
}
