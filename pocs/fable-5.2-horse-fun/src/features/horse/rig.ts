import * as THREE from "three";
import { BONES, LEGS, legBone, type BoneDef, type BoneName, type Vec3 } from "./bones";
import { ROOT_X, type Pose } from "./pose";

const COAT = 0x9a5a2c;
const DARK = 0x2a1a12;
const SOCK = 0xf2ead8;
const BONE_WHITE = 0xf4f7ff;
const JOINT_BLUE = 0x4fd8ff;
const GHOST_OPACITY = 0.16;
const UP = new THREE.Vector3(0, 1, 0);

type Shape = { readonly base: number; readonly tip: number; readonly color: number };

function legShapes(): Partial<Record<BoneName, Shape>> {
  const shapes: Partial<Record<BoneName, Shape>> = {};
  for (const leg of LEGS) {
    const hind = leg === "hindLeft" || leg === "hindRight";
    shapes[legBone(leg, "Upper")] = hind ? { base: 0.23, tip: 0.14, color: COAT } : { base: 0.16, tip: 0.105, color: COAT };
    shapes[legBone(leg, "Lower")] = hind ? { base: 0.13, tip: 0.058, color: COAT } : { base: 0.1, tip: 0.052, color: COAT };
    shapes[legBone(leg, "Cannon")] = { base: 0.056, tip: 0.04, color: COAT };
    shapes[legBone(leg, "Pastern")] = { base: 0.05, tip: 0.044, color: SOCK };
    shapes[legBone(leg, "Hoof")] = { base: 0.05, tip: 0.068, color: DARK };
  }
  return shapes;
}

const SHAPES: Partial<Record<BoneName, Shape>> = {
  pelvis: { base: 0.31, tip: 0.25, color: COAT },
  spine1: { base: 0.31, tip: 0.33, color: COAT },
  spine2: { base: 0.33, tip: 0.34, color: COAT },
  chest: { base: 0.34, tip: 0.29, color: COAT },
  neck1: { base: 0.25, tip: 0.19, color: COAT },
  neck2: { base: 0.19, tip: 0.15, color: COAT },
  neck3: { base: 0.15, tip: 0.125, color: COAT },
  head: { base: 0.135, tip: 0.075, color: COAT },
  jaw: { base: 0.075, tip: 0.05, color: COAT },
  earLeft: { base: 0.04, tip: 0.008, color: COAT },
  earRight: { base: 0.04, tip: 0.008, color: COAT },
  tail1: { base: 0.05, tip: 0.07, color: DARK },
  tail2: { base: 0.07, tip: 0.075, color: DARK },
  tail3: { base: 0.075, tip: 0.055, color: DARK },
  tail4: { base: 0.055, tip: 0.012, color: DARK },
  scapulaLeft: { base: 0.2, tip: 0.16, color: COAT },
  scapulaRight: { base: 0.2, tip: 0.16, color: COAT },
  ...legShapes(),
};

const MANE: readonly BoneName[] = ["neck1", "neck2", "neck3"];

export type Horse = {
  readonly group: THREE.Group;
  readonly boneCount: number;
  readonly apply: (pose: Pose) => void;
  readonly setXray: (on: boolean) => void;
  readonly xrayBones: () => number;
};

function ball(radius: number, at: THREE.Vector3, material: THREE.Material): THREE.Mesh {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 16, 12), material);
  mesh.position.copy(at);
  mesh.castShadow = true;
  return mesh;
}

function limb(tip: Vec3, base: number, end: number, material: THREE.Material): THREE.Group {
  const to = new THREE.Vector3(...tip);
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(end, base, to.length(), 16), material);
  shaft.position.copy(to).multiplyScalar(0.5);
  shaft.quaternion.setFromUnitVectors(UP, to.clone().normalize());
  shaft.castShadow = true;
  const group = new THREE.Group();
  group.add(shaft, ball(base, new THREE.Vector3(), material), ball(end, to, material));
  return group;
}

function mane(def: BoneDef, radius: number, material: THREE.Material): THREE.Group {
  const strip = limb(def.tip, 0.07, 0.06, material);
  const along = new THREE.Vector3(...def.tip).normalize();
  strip.position.add(new THREE.Vector3(-along.y, along.x, 0).multiplyScalar(radius * 0.9));
  strip.scale.set(1, 1, 0.45);
  return strip;
}

function xrayBone(tip: Vec3, bone: THREE.Material, joint: THREE.Material): THREE.Group {
  const to = new THREE.Vector3(...tip);
  const group = new THREE.Group();
  const knob = new THREE.Mesh(new THREE.SphereGeometry(0.042, 12, 10), joint);
  knob.renderOrder = 11;
  group.add(knob);
  if (to.length() > 0) {
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.03, to.length(), 8), bone);
    shaft.position.copy(to).multiplyScalar(0.5);
    shaft.quaternion.setFromUnitVectors(UP, to.clone().normalize());
    shaft.renderOrder = 10;
    group.add(shaft);
  }
  group.visible = false;
  return group;
}

function eyes(material: THREE.Material): THREE.Mesh[] {
  return [0.115, -0.115].map((z) => {
    const eye = new THREE.Mesh(new THREE.SphereGeometry(0.028, 10, 8), material);
    eye.position.set(0.09, -0.02, z);
    return eye;
  });
}

export function createHorse(): Horse {
  const materials = new Map<number, THREE.MeshStandardMaterial>();
  const materialFor = (color: number): THREE.MeshStandardMaterial => {
    const found = materials.get(color);
    if (found) return found;
    const created = new THREE.MeshStandardMaterial({ color, roughness: 0.75 });
    materials.set(color, created);
    return created;
  };

  const boneMaterial = new THREE.MeshBasicMaterial({ color: BONE_WHITE, depthTest: false, fog: false });
  const jointMaterial = new THREE.MeshBasicMaterial({ color: JOINT_BLUE, depthTest: false, fog: false });
  const overlays: THREE.Group[] = [];
  const bones = new Map<BoneName, THREE.Bone>();
  for (const def of BONES) {
    const bone = new THREE.Bone();
    bone.name = def.name;
    bone.position.set(...def.offset);
    const shape = SHAPES[def.name];
    if (shape) bone.add(limb(def.tip, shape.base, shape.tip, materialFor(shape.color)));
    if (shape && MANE.includes(def.name)) bone.add(mane(def, shape.base, materialFor(DARK)));
    if (def.name === "head") bone.add(...eyes(materialFor(DARK)));
    const overlay = xrayBone(def.tip, boneMaterial, jointMaterial);
    overlays.push(overlay);
    bone.add(overlay);
    const parent = def.parent ? bones.get(def.parent) : undefined;
    if (parent) parent.add(bone);
    bones.set(def.name, bone);
  }

  const root = bones.get("root");
  if (!root) throw new Error("horse skeleton has no root bone");
  const group = new THREE.Group();
  group.add(root);

  function apply(pose: Pose): void {
    root?.position.set(ROOT_X, pose.rootY, 0);
    for (const [name, bone] of bones) bone.rotation.z = pose.angles[name];
  }

  function setXray(on: boolean): void {
    for (const overlay of overlays) overlay.visible = on;
    for (const material of materials.values()) {
      material.transparent = on;
      material.opacity = on ? GHOST_OPACITY : 1;
      material.depthWrite = !on;
      material.needsUpdate = true;
    }
  }

  const xrayBones = (): number => overlays.filter((overlay) => overlay.visible).length;

  return { group, boneCount: bones.size, apply, setXray, xrayBones };
}
