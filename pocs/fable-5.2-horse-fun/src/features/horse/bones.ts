export type Vec3 = readonly [number, number, number];

export const LEGS = ["frontLeft", "frontRight", "hindLeft", "hindRight"] as const;
export type LegName = (typeof LEGS)[number];

export const LEG_SEGMENTS = ["Upper", "Lower", "Cannon", "Pastern", "Hoof"] as const;
export type LegSegment = (typeof LEG_SEGMENTS)[number];

type CoreBone =
  | "root"
  | "pelvis"
  | "spine1"
  | "spine2"
  | "chest"
  | "neck1"
  | "neck2"
  | "neck3"
  | "head"
  | "jaw"
  | "earLeft"
  | "earRight"
  | "tail1"
  | "tail2"
  | "tail3"
  | "tail4"
  | "scapulaLeft"
  | "scapulaRight";

export type LegBone = `${LegName}${LegSegment}`;
export type BoneName = CoreBone | LegBone;

export type BoneDef = {
  readonly name: BoneName;
  readonly parent: BoneName | null;
  readonly offset: Vec3;
  readonly tip: Vec3;
};

type LegSpec = {
  readonly leg: LegName;
  readonly parent: BoneName;
  readonly offset: Vec3;
  readonly lengths: readonly [number, number, number, number, number];
};

const FRONT_LENGTHS = [0.32, 0.48, 0.26, 0.1, 0.07] as const;
const HIND_LENGTHS = [0.4, 0.52, 0.34, 0.1, 0.07] as const;
const SCAPULA_TIP: Vec3 = [0.08, -0.28, 0];

const LEG_SPECS: readonly LegSpec[] = [
  { leg: "frontLeft", parent: "scapulaLeft", offset: SCAPULA_TIP, lengths: FRONT_LENGTHS },
  { leg: "frontRight", parent: "scapulaRight", offset: SCAPULA_TIP, lengths: FRONT_LENGTHS },
  { leg: "hindLeft", parent: "pelvis", offset: [-0.05, -0.05, 0.17], lengths: HIND_LENGTHS },
  { leg: "hindRight", parent: "pelvis", offset: [-0.05, -0.05, -0.17], lengths: HIND_LENGTHS },
];

export function legBone(leg: LegName, segment: LegSegment): LegBone {
  return `${leg}${segment}`;
}

function legChain(spec: LegSpec): BoneDef[] {
  return LEG_SEGMENTS.map((segment, i) => ({
    name: legBone(spec.leg, segment),
    parent: i === 0 ? spec.parent : legBone(spec.leg, LEG_SEGMENTS[i - 1] ?? "Upper"),
    offset: i === 0 ? spec.offset : ([0, -(spec.lengths[i - 1] ?? 0), 0] as const),
    tip: [0, -(spec.lengths[i] ?? 0), 0] as const,
  }));
}

const CORE_BONES: readonly BoneDef[] = [
  { name: "root", parent: null, offset: [0, 0, 0], tip: [0, 0, 0] },
  { name: "pelvis", parent: "root", offset: [0, 0, 0], tip: [-0.16, -0.04, 0] },
  { name: "spine1", parent: "root", offset: [0, 0, 0], tip: [0.38, 0, 0] },
  { name: "spine2", parent: "spine1", offset: [0.38, 0, 0], tip: [0.38, 0, 0] },
  { name: "chest", parent: "spine2", offset: [0.38, 0, 0], tip: [0.38, 0, 0] },
  { name: "neck1", parent: "chest", offset: [0.38, 0.1, 0], tip: [0.2, 0.22, 0] },
  { name: "neck2", parent: "neck1", offset: [0.2, 0.22, 0], tip: [0.18, 0.22, 0] },
  { name: "neck3", parent: "neck2", offset: [0.18, 0.22, 0], tip: [0.14, 0.2, 0] },
  { name: "head", parent: "neck3", offset: [0.14, 0.2, 0], tip: [0.38, -0.3, 0] },
  { name: "jaw", parent: "head", offset: [0.06, -0.1, 0], tip: [0.2, -0.16, 0] },
  { name: "earLeft", parent: "head", offset: [0, 0.08, 0.07], tip: [-0.02, 0.14, 0.02] },
  { name: "earRight", parent: "head", offset: [0, 0.08, -0.07], tip: [-0.02, 0.14, -0.02] },
  { name: "tail1", parent: "pelvis", offset: [-0.2, 0.06, 0], tip: [-0.14, -0.12, 0] },
  { name: "tail2", parent: "tail1", offset: [-0.14, -0.12, 0], tip: [-0.1, -0.18, 0] },
  { name: "tail3", parent: "tail2", offset: [-0.1, -0.18, 0], tip: [-0.06, -0.22, 0] },
  { name: "tail4", parent: "tail3", offset: [-0.06, -0.22, 0], tip: [-0.03, -0.24, 0] },
  { name: "scapulaLeft", parent: "chest", offset: [0.38, 0.05, 0.19], tip: SCAPULA_TIP },
  { name: "scapulaRight", parent: "chest", offset: [0.38, 0.05, -0.19], tip: SCAPULA_TIP },
];

export const BONES: readonly BoneDef[] = [...CORE_BONES, ...LEG_SPECS.flatMap(legChain)];

export function boneLength(name: BoneName): number {
  const bone = BONES.find((b) => b.name === name);
  if (!bone) throw new Error(`unknown bone ${name}`);
  return Math.hypot(bone.tip[0], bone.tip[1], bone.tip[2]);
}
