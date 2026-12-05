import { BONES, LEGS, boneLength, legBone, type BoneName, type LegName } from "./bones";
import { footStep, type GaitParams } from "./gait";
import { direction, solveTwoBone, type Point } from "./ik";

export const ROOT_X = -0.62;
export const STAND_HEIGHT = 1.3;
export const JUMP_HEIGHT = 1.15;

export type Angles = Readonly<Record<BoneName, number>>;

export type Pose = {
  readonly rootY: number;
  readonly angles: Angles;
  readonly hooves: Readonly<Record<LegName, Point>>;
};

export type PoseInput = {
  readonly gait: GaitParams;
  readonly phase: number;
  readonly jump: number;
  readonly groundAt: (x: number) => number;
};

export type Joint = { readonly x: number; readonly y: number; readonly angle: number };

const TAU = Math.PI * 2;

function isFront(leg: LegName): boolean {
  return leg === "frontLeft" || leg === "frontRight";
}

function rotate(x: number, y: number, angle: number): Point {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return { x: x * c - y * s, y: x * s + y * c };
}

function smooth(edge0: number, edge1: number, value: number): number {
  const t = Math.min(1, Math.max(0, (value - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function restAngles(): Record<BoneName, number> {
  const entries = BONES.map((bone) => [bone.name, 0] as const);
  return Object.fromEntries(entries) as Record<BoneName, number>;
}

export function forward(rootY: number, angles: Angles): Readonly<Record<BoneName, Joint>> {
  const joints = new Map<BoneName, Joint>();
  for (const bone of BONES) {
    const parent = bone.parent ? joints.get(bone.parent) : undefined;
    if (!parent) {
      joints.set(bone.name, { x: ROOT_X, y: rootY, angle: angles[bone.name] });
      continue;
    }
    const offset = rotate(bone.offset[0], bone.offset[1], parent.angle);
    joints.set(bone.name, {
      x: parent.x + offset.x,
      y: parent.y + offset.y,
      angle: parent.angle + angles[bone.name],
    });
  }
  return Object.fromEntries(joints) as Record<BoneName, Joint>;
}

const REST = forward(0, restAngles());
const SHOULDER_X = REST.frontLeftUpper.x;
const HIP_X = REST.hindLeftUpper.x;
const BODY_SPAN = SHOULDER_X - HIP_X;

export function hoofGround(rootY: number, angles: Angles, leg: LegName): Point {
  const hoof = forward(rootY, angles)[legBone(leg, "Hoof")];
  const tip = direction(hoof.angle, boneLength(legBone(leg, "Hoof")));
  return { x: hoof.x + tip.x, y: hoof.y + tip.y };
}

type JumpState = {
  readonly lift: number;
  readonly pitch: number;
  readonly front: number;
  readonly hind: number;
};

function jumpState(jump: number): JumpState {
  if (jump <= 0 || jump >= 1) return { lift: 0, pitch: 0, front: 0, hind: 0 };
  const crouch = -0.12 * Math.sin(Math.PI * smooth(0, 0.2, jump)) - 0.1 * Math.sin(Math.PI * smooth(0.82, 1, jump));
  const flight = Math.min(1, Math.max(0, (jump - 0.18) / 0.64));
  return {
    lift: crouch + JUMP_HEIGHT * Math.sin(Math.PI * flight),
    pitch: 0.38 * Math.sin(TAU * flight) * (1 - 0.3 * flight),
    front: smooth(0, 0.18, flight) * (1 - smooth(0.74, 0.92, flight)),
    hind: smooth(0.1, 0.3, flight) * (1 - smooth(0.84, 1, flight)),
  };
}

function spineAngles(input: PoseInput, pitch: number): Record<BoneName, number> {
  const { gait, phase } = input;
  const angles = restAngles();
  const wave = Math.sin(TAU * phase);
  const double = Math.sin(TAU * 2 * phase);
  const flex = gait.flex * wave;
  const nod = gait.neck * (gait.stride > 2.5 ? Math.sin(TAU * phase + 0.6) : double);
  angles.root = pitch;
  angles.pelvis = -flex * 1.2;
  angles.spine1 = flex * 0.4;
  angles.spine2 = flex * 0.4;
  angles.chest = flex * 0.4;
  angles.neck1 = -0.1 - nod - pitch * 0.4;
  angles.neck2 = -0.06 - nod * 0.5;
  angles.neck3 = 0.05 + nod * 0.3;
  angles.head = 0.12 + nod * 0.8 - flex;
  angles.jaw = 0.02 + Math.max(0, wave) * gait.neck * 0.3;
  angles.earLeft = 0.1 * double;
  angles.earRight = -0.1 * double;
  const stream = Math.min(1, (gait.cadence * gait.stride) / 11);
  angles.tail1 = -0.2 - stream * 0.9 + 0.1 * wave;
  angles.tail2 = -stream * 0.25 + 0.12 * Math.sin(TAU * phase - 0.8);
  angles.tail3 = 0.14 * Math.sin(TAU * phase - 1.6);
  angles.tail4 = 0.16 * Math.sin(TAU * phase - 2.4);
  angles.scapulaLeft = 0.25 * footStep(gait, "frontLeft", phase).forward;
  angles.scapulaRight = 0.25 * footStep(gait, "frontRight", phase).forward;
  return angles;
}

type LegShape = {
  readonly target: Point;
  readonly cannon: number;
  readonly pastern: number;
  readonly hoof: number;
};

function legShape(input: PoseInput, leg: LegName, joint: Point, air: number): LegShape {
  const step = footStep(input.gait, leg, input.phase);
  const front = isFront(leg);
  const neutral = front ? SHOULDER_X - 0.12 : HIP_X - 0.06;
  const x = neutral + step.forward;
  const ground: Point = { x, y: input.groundAt(x) + step.lift };
  const tuck: Point = front
    ? { x: joint.x + 0.3, y: joint.y - 0.5 }
    : { x: joint.x - 0.55, y: joint.y - 0.8 };
  const lean = 0.5 * step.forward * (1 - step.swing);
  const cannonSwing = front ? -1.1 * step.swing : 0.45 * step.swing;
  const cannonTuck = front ? -1.7 : 0.5;
  const pastern = 0.55 - 1.2 * step.swing;
  return {
    target: { x: mix(ground.x, tuck.x, air), y: mix(ground.y, tuck.y, air) },
    cannon: mix(lean + cannonSwing, cannonTuck, air),
    pastern: mix(pastern, front ? -1.2 : -0.6, air),
    hoof: mix(0.25 - 0.9 * step.swing, front ? -1.0 : -0.5, air),
  };
}

function solveLeg(input: PoseInput, leg: LegName, rootY: number, angles: Record<BoneName, number>, air: number): Point {
  const names = {
    upper: legBone(leg, "Upper"),
    lower: legBone(leg, "Lower"),
    cannon: legBone(leg, "Cannon"),
    pastern: legBone(leg, "Pastern"),
    hoof: legBone(leg, "Hoof"),
  };
  const joint = forward(rootY, angles)[names.upper];
  const parentAngle = joint.angle - angles[names.upper];
  const shape = legShape(input, leg, joint, air);
  const cannon = direction(shape.cannon, boneLength(names.cannon));
  const pastern = direction(shape.pastern, boneLength(names.pastern));
  const hoof = direction(shape.hoof, boneLength(names.hoof));
  const ankle: Point = {
    x: shape.target.x - cannon.x - pastern.x - hoof.x,
    y: shape.target.y - cannon.y - pastern.y - hoof.y,
  };
  const solved = solveTwoBone(joint, ankle, boneLength(names.upper), boneLength(names.lower), isFront(leg) ? -1 : 1);
  angles[names.upper] = solved.upper - parentAngle;
  angles[names.lower] = solved.lower - solved.upper;
  angles[names.cannon] = shape.cannon - solved.lower;
  angles[names.pastern] = shape.pastern - shape.cannon;
  angles[names.hoof] = shape.hoof - shape.pastern;
  return shape.target;
}

export function solvePose(input: PoseInput): Pose {
  const { gait, phase, groundAt } = input;
  const jump = jumpState(input.jump);
  const hindGround = groundAt(HIP_X);
  const frontGround = groundAt(SHOULDER_X);
  const slope = Math.atan2(frontGround - hindGround, BODY_SPAN);
  const beats = gait.stride > 2.5 ? 1 : 2;
  const bob = gait.bob * Math.sin(TAU * beats * phase);
  const pitch = slope + gait.pitch * Math.sin(TAU * phase + 1.2) + jump.pitch;
  const rootY = hindGround + STAND_HEIGHT - gait.crouch + bob + jump.lift;
  const angles = spineAngles(input, pitch);
  const hooves = Object.fromEntries(
    LEGS.map((leg) => [leg, solveLeg(input, leg, rootY, angles, isFront(leg) ? jump.front : jump.hind)] as const),
  ) as Record<LegName, Point>;
  return { rootY, angles, hooves };
}
