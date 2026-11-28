import * as THREE from 'three';
import { GLTFLoader } from '../vendor/loaders/GLTFLoader.js';

const NAMES = ['hero', 'sword0', 'sword1', 'sword2', 'sword3', 'sword4', 'slime', 'oni', 'king', 'crow', 'feather', 'chest',
  'sakura', 'pine', 'rock', 'lantern', 'torii', 'bamboo', 'flower0', 'flower1', 'flower2', 'grass', 'heart'];
const PLAIN = ['flower0', 'flower1', 'flower2', 'grass', 'feather', 'heart'];
const INK = 0x2b2233;
const models = {};

const ramp = new THREE.DataTexture(new Uint8Array([150, 150, 150, 255, 205, 205, 205, 255, 255, 255, 255, 255]), 3, 1);
ramp.minFilter = ramp.magFilter = THREE.NearestFilter;
ramp.needsUpdate = true;

const outline = new THREE.MeshBasicMaterial({ color: INK, side: THREE.BackSide });
outline.onBeforeCompile = shader => {
  shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', 'vec3 transformed = position + normal * 0.028;');
};

export function toonMaterial(color) {
  return new THREE.MeshToonMaterial({ color, gradientMap: ramp });
}

function cartoon(root, plain) {
  const toons = new Map();
  const meshes = [];
  root.traverse(o => { if (o.isMesh) meshes.push(o); });
  for (const mesh of meshes) {
    const source = mesh.material;
    if (!toons.has(source)) {
      const toon = toonMaterial(source.color);
      toon.name = source.name;
      toon.emissive.copy(source.emissive);
      toon.emissiveIntensity = source.emissiveIntensity;
      toons.set(source, toon);
    }
    mesh.material = toons.get(source);
    mesh.castShadow = !plain;
    if (plain) continue;
    const ink = new THREE.Mesh(mesh.geometry, outline);
    ink.userData.ink = true;
    mesh.add(ink);
  }
}

export async function loadAssets(onProgress) {
  const loader = new GLTFLoader();
  let loaded = 0;
  await Promise.all(NAMES.map(async name => {
    const gltf = await loader.loadAsync('assets/models/' + name + '.glb');
    cartoon(gltf.scene, PLAIN.includes(name));
    models[name] = gltf.scene;
    loaded += 1;
    onProgress(loaded / NAMES.length);
  }));
}

export function spawn(name, shared = false) {
  const node = models[name].clone(true);
  if (shared) return node;
  const copies = new Map();
  node.traverse(o => {
    if (!o.isMesh || o.userData.ink) return;
    if (!copies.has(o.material)) copies.set(o.material, o.material.clone());
    o.material = copies.get(o.material);
  });
  node.userData.materials = [...copies.values()];
  return node;
}

export function tint(node, materialName, color) {
  for (const m of node.userData.materials) if (m.name === materialName) m.color.setHex(color);
}

export function flash(node, on) {
  for (const m of node.userData.materials) {
    if (!m.userData.rest) m.userData.rest = { color: m.emissive.getHex(), power: m.emissiveIntensity };
    m.emissive.setHex(on ? 0xffffff : m.userData.rest.color);
    m.emissiveIntensity = on ? 0.9 : m.userData.rest.power;
  }
}
