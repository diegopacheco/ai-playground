import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { terrainHeight, type Landscape } from "./terrain";

const WRAP = 300;

type PropKind = {
  readonly geometry: THREE.BufferGeometry;
  readonly count: number;
  readonly near: number;
  readonly far: number;
  readonly minScale: number;
  readonly maxScale: number;
};

type Placement = { readonly x: number; readonly z: number; readonly scale: number; readonly turn: number };

export type Props = {
  readonly group: THREE.Group;
  readonly update: (landscape: Landscape, distance: number) => void;
};

function tinted(geometry: THREE.BufferGeometry, hex: number): THREE.BufferGeometry {
  const flat = geometry.index ? geometry.toNonIndexed() : geometry;
  const color = new THREE.Color(hex);
  const count = flat.getAttribute("position").count;
  const colors = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) color.toArray(colors, i * 3);
  flat.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  flat.deleteAttribute("uv");
  return flat;
}

function pine(): THREE.BufferGeometry {
  return mergeGeometries([
    tinted(new THREE.CylinderGeometry(0.16, 0.22, 1.4, 6).translate(0, 0.7, 0), 0x5a3b22),
    tinted(new THREE.ConeGeometry(1.5, 2.6, 7).translate(0, 2.4, 0), 0x1f5a34),
    tinted(new THREE.ConeGeometry(1.15, 2.2, 7).translate(0, 3.8, 0), 0x25693c),
    tinted(new THREE.ConeGeometry(0.75, 1.8, 7).translate(0, 5, 0), 0x2c7844),
  ]);
}

function boulder(hex: number): THREE.BufferGeometry {
  return tinted(new THREE.DodecahedronGeometry(0.8).scale(1.3, 0.75, 1).translate(0, 0.3, 0), hex);
}

function saguaro(): THREE.BufferGeometry {
  const green = 0x3f7d47;
  return mergeGeometries([
    tinted(new THREE.CapsuleGeometry(0.3, 3.2, 4, 8).translate(0, 1.9, 0), green),
    tinted(new THREE.CapsuleGeometry(0.19, 0.7, 4, 8).rotateZ(Math.PI / 2).translate(0.5, 1.7, 0), green),
    tinted(new THREE.CapsuleGeometry(0.19, 1.1, 4, 8).translate(0.9, 2.4, 0), green),
    tinted(new THREE.CapsuleGeometry(0.17, 0.6, 4, 8).rotateZ(Math.PI / 2).translate(-0.45, 2.3, 0), green),
    tinted(new THREE.CapsuleGeometry(0.17, 0.8, 4, 8).translate(-0.8, 2.85, 0), green),
  ]);
}

function oak(): THREE.BufferGeometry {
  return mergeGeometries([
    tinted(new THREE.CylinderGeometry(0.22, 0.32, 1.8, 6).translate(0, 0.9, 0), 0x4c3524),
    tinted(new THREE.IcosahedronGeometry(1.7, 1).scale(1.3, 0.75, 1.2).translate(0, 2.7, 0), 0x55702e),
    tinted(new THREE.IcosahedronGeometry(1.2, 1).scale(1.2, 0.8, 1.1).translate(0.9, 3.2, 0.4), 0x637f36),
  ]);
}

function bluebonnets(): THREE.BufferGeometry {
  const stems = [-0.3, 0, 0.3].map((x, i) =>
    tinted(new THREE.ConeGeometry(0.07, 0.34, 5).translate(x, 0.17, (i - 1) * 0.22), 0x3f55c8),
  );
  return mergeGeometries(stems);
}

function kinds(landscape: Landscape): readonly PropKind[] {
  switch (landscape) {
    case "colorado":
      return [
        { geometry: pine(), count: 170, near: 16, far: 95, minScale: 0.8, maxScale: 1.9 },
        { geometry: boulder(0x7d7b78), count: 50, near: 4, far: 60, minScale: 0.3, maxScale: 1 },
      ];
    case "arizona":
      return [
        { geometry: saguaro(), count: 70, near: 14, far: 80, minScale: 0.8, maxScale: 1.6 },
        { geometry: boulder(0xa5512e), count: 70, near: 4, far: 70, minScale: 0.3, maxScale: 1.1 },
      ];
    case "texas":
      return [
        { geometry: oak(), count: 45, near: 16, far: 95, minScale: 0.9, maxScale: 1.7 },
        { geometry: bluebonnets(), count: 260, near: 2.5, far: 30, minScale: 0.7, maxScale: 1.4 },
      ];
    default: {
      const unreachable: never = landscape;
      return unreachable;
    }
  }
}

function randomizer(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state * 1664525 + 1013904223) % 4294967296;
    return state / 4294967296;
  };
}

function place(kind: PropKind, seed: number): readonly Placement[] {
  const random = randomizer(seed);
  return Array.from({ length: kind.count }, () => ({
    x: random() * WRAP,
    z: (random() < 0.5 ? -1 : 1) * (kind.near + random() * random() * (kind.far - kind.near)),
    scale: kind.minScale + random() * (kind.maxScale - kind.minScale),
    turn: random() * Math.PI * 2,
  }));
}

type Planted = { readonly mesh: THREE.InstancedMesh; readonly placements: readonly Placement[] };

export function createProps(): Props {
  const group = new THREE.Group();
  const material = new THREE.MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: 0.95 });
  const dummy = new THREE.Object3D();
  let planted: readonly Planted[] = [];
  let current: Landscape | null = null;

  function plant(landscape: Landscape): void {
    for (const item of planted) {
      group.remove(item.mesh);
      item.mesh.geometry.dispose();
    }
    planted = kinds(landscape).map((kind, i) => {
      const mesh = new THREE.InstancedMesh(kind.geometry, material, kind.count);
      mesh.castShadow = true;
      mesh.frustumCulled = false;
      group.add(mesh);
      return { mesh, placements: place(kind, 1337 + i * 7919) };
    });
    current = landscape;
  }

  function update(landscape: Landscape, distance: number): void {
    if (landscape !== current) plant(landscape);
    for (const { mesh, placements } of planted) {
      placements.forEach((p, i) => {
        const x = ((((p.x - distance) % WRAP) + WRAP) % WRAP) - WRAP / 2;
        dummy.position.set(x, terrainHeight(landscape, x + distance, p.z) - 0.05, p.z);
        dummy.rotation.set(0, p.turn, 0);
        dummy.scale.setScalar(p.scale);
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
      });
      mesh.instanceMatrix.needsUpdate = true;
    }
  }

  return { group, update };
}
