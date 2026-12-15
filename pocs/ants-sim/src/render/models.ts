import { BufferAttribute, BufferGeometry, Color, Mesh, MeshStandardMaterial, type Object3D } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";

export const MODEL_NAMES = [
  "ant", "queen", "spider", "beetle", "lizard", "antlion",
  "food_sugar", "food_apple", "food_seeds", "food_cricket", "food_leaf", "food_berries",
  "plant_grass", "plant_flower", "plant_tree", "plant_pine", "plant_bush", "plant_cactus",
  "plant_mushroom", "plant_fern", "plant_shrub", "plant_rock",
] as const;

export type ModelName = (typeof MODEL_NAMES)[number];
export type Models = { readonly get: (name: ModelName) => BufferGeometry };

const KEEP = new Set(["position", "normal", "color"]);
const WHITE = new Color(1, 1, 1);

function bake(root: Object3D): BufferGeometry {
  root.updateMatrixWorld(true);
  const parts: BufferGeometry[] = [];
  root.traverse((o) => {
    if (!(o instanceof Mesh)) return;
    const source: BufferGeometry = o.geometry;
    let g = source.index ? source.toNonIndexed() : source.clone();
    g.applyMatrix4(o.matrixWorld);
    const color = o.material instanceof MeshStandardMaterial ? o.material.color : WHITE;
    const count = g.getAttribute("position").count;
    const colors = new Float32Array(count * 3);
    for (let k = 0; k < count; k++) colors.set([color.r, color.g, color.b], k * 3);
    g.setAttribute("color", new BufferAttribute(colors, 3));
    for (const name of Object.keys(g.attributes)) if (!KEEP.has(name)) g.deleteAttribute(name);
    g = g.index ? g.toNonIndexed() : g;
    parts.push(g);
  });
  const merged = mergeGeometries(parts);
  if (!merged) throw new Error("model has no meshes");
  merged.computeBoundingBox();
  const box = merged.boundingBox;
  if (!box) throw new Error("model has no bounds");
  const size = Math.max(box.max.x - box.min.x, box.max.y - box.min.y, box.max.z - box.min.z);
  merged.translate(-(box.min.x + box.max.x) / 2, -box.min.y, -(box.min.z + box.max.z) / 2);
  merged.scale(1 / size, 1 / size, 1 / size);
  merged.computeBoundingSphere();
  return merged;
}

export async function loadModels(onProgress: (done: number, total: number) => void): Promise<Models> {
  const loader = new GLTFLoader();
  let done = 0;
  const entries = await Promise.all(
    MODEL_NAMES.map(async (name) => {
      const gltf = await loader.loadAsync(`${import.meta.env.BASE_URL}models/${name}.glb`);
      done++;
      onProgress(done, MODEL_NAMES.length);
      return [name, bake(gltf.scene)] as const;
    }),
  );
  const out = new Map<ModelName, BufferGeometry>(entries);
  return {
    get: (n: ModelName): BufferGeometry => {
      const g = out.get(n);
      if (!g) throw new Error(`missing model ${n}`);
      return g;
    },
  };
}
