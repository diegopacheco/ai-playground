import * as THREE from "three";
import { BONES, LEGS, legBone, type BoneDef, type BoneName, type Vec3 } from "./bones";
import { ROOT_X, type Pose } from "./pose";

const COAT = 0x9a5a2c;
const DARK = 0x2a1a12;
const SOCK = 0xf2ead8;
const UP = new THREE.Vector3(0, 1, 0);

type Shape = { readonly radius: number; readonly color: number };

function legShapes(): Partial<Record<BoneName, Shape>> {
  const shapes: Partial<Record<BoneName, Shape>> = {};
  for (const leg of LEGS) {
    const hind = leg === "hindLeft" || leg === "hindRight";
    shapes[legBone(leg, "Upper")] = { radius: hind ? 0.15 : 0.11, color: COAT };
    shapes[legBone(leg, "Lower")] = { radius: hind ? 0.085 : 0.07, color: COAT };
    shapes[legBone(leg, "Cannon")] = { radius: 0.05, color: COAT };
    shapes[legBone(leg, "Pastern")] = { radius: 0.05, color: SOCK };
    shapes[legBone(leg, "Hoof")] = { radius: 0.062, color: DARK };
  }
  return shapes;
}

const SHAPES: Partial<Record<BoneName, Shape>> = {
  pelvis: { radius: 0.3, color: COAT },
  spine1: { radius: 0.31, color: COAT },
  spine2: { radius: 0.32, color: COAT },
  chest: { radius: 0.31, color: COAT },
  neck1: { radius: 0.21, color: COAT },
  neck2: { radius: 0.17, color: COAT },
  neck3: { radius: 0.14, color: COAT },
  head: { radius: 0.115, color: COAT },
  jaw: { radius: 0.06, color: COAT },
  earLeft: { radius: 0.035, color: COAT },
  earRight: { radius: 0.035, color: COAT },
  tail1: { radius: 0.06, color: DARK },
  tail2: { radius: 0.075, color: DARK },
  tail3: { radius: 0.07, color: DARK },
  tail4: { radius: 0.05, color: DARK },
  scapulaLeft: { radius: 0.14, color: COAT },
  scapulaRight: { radius: 0.14, color: COAT },
  ...legShapes(),
};

const MANE: readonly BoneName[] = ["neck1", "neck2", "neck3"];

export type Horse = {
  readonly group: THREE.Group;
  readonly boneCount: number;
  readonly apply: (pose: Pose) => void;
};

function capsule(tip: Vec3, radius: number, material: THREE.Material): THREE.Mesh {
  const end = new THREE.Vector3(...tip);
  const mesh = new THREE.Mesh(new THREE.CapsuleGeometry(radius, end.length(), 6, 14), material);
  mesh.position.copy(end).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(UP, end.clone().normalize());
  mesh.castShadow = true;
  return mesh;
}

function mane(def: BoneDef, radius: number, material: THREE.Material): THREE.Mesh {
  const mesh = capsule(def.tip, 0.06, material);
  const along = new THREE.Vector3(...def.tip).normalize();
  mesh.position.add(new THREE.Vector3(-along.y, along.x, 0).multiplyScalar(radius + 0.02));
  mesh.scale.set(1, 1, 0.5);
  return mesh;
}

function eyes(material: THREE.Material): THREE.Mesh[] {
  return [0.095, -0.095].map((z) => {
    const eye = new THREE.Mesh(new THREE.SphereGeometry(0.028, 10, 8), material);
    eye.position.set(0.1, -0.03, z);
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

  const bones = new Map<BoneName, THREE.Bone>();
  for (const def of BONES) {
    const bone = new THREE.Bone();
    bone.name = def.name;
    bone.position.set(...def.offset);
    const shape = SHAPES[def.name];
    if (shape) bone.add(capsule(def.tip, shape.radius, materialFor(shape.color)));
    if (shape && MANE.includes(def.name)) bone.add(mane(def, shape.radius, materialFor(DARK)));
    if (def.name === "head") bone.add(...eyes(materialFor(DARK)));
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

  return { group, boneCount: bones.size, apply };
}
