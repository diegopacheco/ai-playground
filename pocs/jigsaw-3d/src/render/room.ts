import { Box3, CanvasTexture, Group, Mesh, MeshStandardMaterial, type Object3D, PlaneGeometry, RepeatWrapping, Shape, ShapeGeometry, SRGBColorSpace, type Texture, TextureLoader, Vector3 } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { config } from "../config";
import type { Stage } from "./stage";

export type Room = {
  readonly wood: Texture;
  readonly fit: (halfWidth: number, halfDepth: number) => void;
  readonly showPicture: (picture: CanvasTexture) => void;
};

type Prop = { readonly object: Object3D; readonly height: number };

function roundedRect(w: number, d: number, r: number): Shape {
  const s = new Shape();
  const x = -w / 2;
  const y = -d / 2;
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + d - r);
  s.quadraticCurveTo(x + w, y + d, x + w - r, y + d);
  s.lineTo(x + r, y + d);
  s.quadraticCurveTo(x, y + d, x, y + d - r);
  s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

function loadProp(loader: GLTFLoader, url: string): Promise<Prop> {
  return loader.loadAsync(url).then((gltf) => {
    const object = gltf.scene;
    object.traverse((o) => {
      if (o instanceof Mesh) {
        o.castShadow = true;
        o.receiveShadow = true;
      }
    });
    const box = new Box3().setFromObject(object);
    const size = box.getSize(new Vector3());
    object.position.y -= box.min.y;
    const holder = new Group();
    holder.add(object);
    return { object: holder, height: size.y };
  });
}

export function createRoom(stage: Stage, onReady: () => void): Room {
  const textures = new TextureLoader();
  const wood = textures.load(config.textures.wood);
  wood.colorSpace = SRGBColorSpace;
  wood.wrapS = RepeatWrapping;
  wood.wrapT = RepeatWrapping;
  wood.anisotropy = stage.renderer.capabilities.getMaxAnisotropy();
  const felt = textures.load(config.textures.felt);
  felt.colorSpace = SRGBColorSpace;
  felt.wrapS = RepeatWrapping;
  felt.wrapT = RepeatWrapping;

  const tableMat = new MeshStandardMaterial({ map: wood, roughness: 0.42, metalness: 0 });
  const table = new Mesh(new PlaneGeometry(1, 1), tableMat);
  table.rotation.x = -Math.PI / 2;
  table.position.y = -0.06;
  table.receiveShadow = true;
  stage.scene.add(table);

  const feltMat = new MeshStandardMaterial({ map: felt, roughness: 0.95 });
  const mat = new Mesh(new ShapeGeometry(roundedRect(1, 1, 0.05)), feltMat);
  mat.rotation.x = -Math.PI / 2;
  mat.position.y = -0.02;
  mat.receiveShadow = true;
  stage.scene.add(mat);

  const props = new Group();
  stage.scene.add(props);
  const lidMaterials: MeshStandardMaterial[] = [];
  let lidPicture: CanvasTexture | undefined;
  const loader = new GLTFLoader();
  const loaded: Partial<Record<keyof typeof config.models, Prop>> = {};
  let span = { w: 12, d: 9 };

  const layout = (): void => {
    const unit = Math.max(span.w, span.d) / 14;
    const place = (prop: Prop | undefined, x: number, z: number, scale: number, yaw: number): void => {
      if (!prop) return;
      prop.object.scale.setScalar(scale * unit);
      prop.object.position.set(x, -0.06, z);
      prop.object.rotation.y = yaw;
      if (!props.children.includes(prop.object)) props.add(prop.object);
    };
    place(loaded.lamp, -span.w - unit * 1.6, -span.d - unit * 0.6, 1.25, 0.65);
    place(loaded.plant, span.w + unit * 1.9, -span.d - unit * 0.2, 1.15, 0.3);
    place(loaded.mug, span.w + unit * 1.5, span.d * 0.85, 0.8, -0.7);
    place(loaded.box, span.w + unit * 3.4, span.d * 0.05, 0.75, 1.5);
    stage.lamp.position.set(-span.w + unit * 1.6, unit * 4.6, -span.d + unit * 0.2);
    stage.lamp.distance = unit * 26;
    stage.lamp.intensity = unit * unit * 16;
  };

  const keys = ["lamp", "plant", "mug", "box"] as const;
  Promise.all(
    keys.map((k) =>
      loadProp(loader, config.models[k]).then((prop) => {
        loaded[k] = prop;
        if (k === "box") {
          prop.object.traverse((o) => {
            if (o instanceof Mesh && o.material instanceof MeshStandardMaterial && o.material.name === "lid_picture") {
              o.material = o.material.clone();
              lidMaterials.push(o.material);
            }
          });
          if (lidPicture) applyLid(lidPicture);
        }
      }),
    ),
  ).then(() => {
    layout();
    onReady();
  }, onReady);

  const applyLid = (picture: CanvasTexture): void => {
    for (const m of lidMaterials) {
      m.map = picture;
      m.color.set(0xffffff);
      m.needsUpdate = true;
    }
  };

  return {
    wood,
    fit: (halfWidth, halfDepth) => {
      span = { w: halfWidth, d: halfDepth };
      const feltW = halfWidth * 2 + 0.8;
      const feltD = halfDepth * 2 + 0.8;
      mat.scale.set(feltW, feltD, 1);
      felt.repeat.set(feltW / 9, feltD / 9);
      const tableW = feltW * 4.5;
      const tableD = feltD * 4.5;
      table.scale.set(tableW, tableD, 1);
      wood.repeat.set(tableW / 18, tableD / 18);
      layout();
    },
    showPicture: (picture) => {
      lidPicture = picture;
      applyLid(picture);
    },
  };
}
