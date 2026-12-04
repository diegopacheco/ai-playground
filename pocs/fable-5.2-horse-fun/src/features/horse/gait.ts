import type { LegName } from "./bones";

export const GAITS = ["idle", "walk", "run"] as const;
export type GaitName = (typeof GAITS)[number];

export type GaitParams = {
  readonly cadence: number;
  readonly stride: number;
  readonly duty: number;
  readonly lift: number;
  readonly crouch: number;
  readonly bob: number;
  readonly pitch: number;
  readonly flex: number;
  readonly neck: number;
  readonly offsets: Readonly<Record<LegName, number>>;
};

export const GAIT_PARAMS: Readonly<Record<GaitName, GaitParams>> = {
  idle: {
    cadence: 0.25,
    stride: 0,
    duty: 0.6,
    lift: 0,
    crouch: -0.06,
    bob: 0.006,
    pitch: 0,
    flex: 0.01,
    neck: 0.03,
    offsets: { hindLeft: 0, frontLeft: 0.25, hindRight: 0.5, frontRight: 0.75 },
  },
  walk: {
    cadence: 1.1,
    stride: 1.2,
    duty: 0.62,
    lift: 0.12,
    crouch: 0.07,
    bob: 0.015,
    pitch: 0.012,
    flex: 0.025,
    neck: 0.07,
    offsets: { hindLeft: 0, frontLeft: 0.25, hindRight: 0.5, frontRight: 0.75 },
  },
  run: {
    cadence: 2.3,
    stride: 4.8,
    duty: 0.2,
    lift: 0.3,
    crouch: 0.16,
    bob: 0.05,
    pitch: 0.05,
    flex: 0.13,
    neck: 0.16,
    offsets: { hindLeft: 0, hindRight: 0.12, frontLeft: 0.45, frontRight: 0.57 },
  },
};

const FULL_SWING_LIFT = 0.12;

export type FootStep = {
  readonly forward: number;
  readonly lift: number;
  readonly swing: number;
};

function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function mixGait(a: GaitParams, b: GaitParams, t: number): GaitParams {
  return {
    cadence: mix(a.cadence, b.cadence, t),
    stride: mix(a.stride, b.stride, t),
    duty: mix(a.duty, b.duty, t),
    lift: mix(a.lift, b.lift, t),
    crouch: mix(a.crouch, b.crouch, t),
    bob: mix(a.bob, b.bob, t),
    pitch: mix(a.pitch, b.pitch, t),
    flex: mix(a.flex, b.flex, t),
    neck: mix(a.neck, b.neck, t),
    offsets: {
      frontLeft: mix(a.offsets.frontLeft, b.offsets.frontLeft, t),
      frontRight: mix(a.offsets.frontRight, b.offsets.frontRight, t),
      hindLeft: mix(a.offsets.hindLeft, b.offsets.hindLeft, t),
      hindRight: mix(a.offsets.hindRight, b.offsets.hindRight, t),
    },
  };
}

export function speedOf(gait: GaitParams): number {
  return gait.cadence * gait.stride;
}

export function footStep(gait: GaitParams, leg: LegName, phase: number): FootStep {
  const local = (((phase + gait.offsets[leg]) % 1) + 1) % 1;
  const reach = gait.duty * gait.stride;
  if (local < gait.duty) {
    return { forward: reach * (0.5 - local / gait.duty), lift: 0, swing: 0 };
  }
  const u = (local - gait.duty) / (1 - gait.duty);
  const eased = u * u * (3 - 2 * u);
  const arc = Math.sin(Math.PI * u);
  return { forward: reach * (eased - 0.5), lift: gait.lift * arc, swing: arc * Math.min(1, gait.lift / FULL_SWING_LIFT) };
}
