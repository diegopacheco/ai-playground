export const TOP = 4;
export const FLOORS: readonly number[] = [4, 3, 2, 1, 0];
export const MAX_CALLS = 8;

export type CarState = { readonly floor: number; readonly doorsOpen: boolean; readonly queue: readonly number[] };
export type SimInput = { readonly floor: number; readonly doorsOpen: boolean; readonly calls: readonly number[] };
export type Simulation = { readonly input: SimInput; readonly steps: number; readonly ms: number; readonly trace: readonly CarState[] };
