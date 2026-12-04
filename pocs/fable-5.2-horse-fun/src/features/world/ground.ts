import * as THREE from "three";
import { terrainColor, terrainHeight, type Landscape } from "./terrain";

const CELL = 2;
const COLUMNS = 170;
const ROWS = 120;

export type Ground = {
  readonly mesh: THREE.Mesh;
  readonly update: (landscape: Landscape, distance: number, snow: number) => void;
};

export function createGround(): Ground {
  const geometry = new THREE.PlaneGeometry(COLUMNS * CELL, ROWS * CELL, COLUMNS, ROWS);
  geometry.rotateX(-Math.PI / 2);
  const position = geometry.getAttribute("position");
  const color = new THREE.BufferAttribute(new Float32Array(position.count * 3), 3);
  geometry.setAttribute("color", color);
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1 }));
  mesh.receiveShadow = true;
  let drawn = "";

  function update(landscape: Landscape, distance: number, snow: number): void {
    const index = Math.floor(distance / CELL);
    mesh.position.x = index * CELL - distance;
    const key = `${landscape}:${index}:${Math.round(snow * 40)}`;
    if (key === drawn) return;
    drawn = key;
    for (let i = 0; i < position.count; i++) {
      const x = position.getX(i) + index * CELL;
      const z = position.getZ(i);
      const height = terrainHeight(landscape, x, z);
      const [r, g, b] = terrainColor(landscape, x, z, height, snow);
      position.setY(i, height);
      color.setXYZ(i, r, g, b);
    }
    position.needsUpdate = true;
    color.needsUpdate = true;
    geometry.computeVertexNormals();
  }

  return { mesh, update };
}
