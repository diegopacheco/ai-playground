import {
  ACESFilmicToneMapping, BoxGeometry, Color, DirectionalLight, Fog, HemisphereLight, Mesh, MeshStandardMaterial,
  PCFShadowMap, PerspectiveCamera, PlaneGeometry, PMREMGenerator, Scene, SRGBColorSpace, Vector3, WebGLRenderer,
} from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import type { Weather } from "../sim/types";
import { DEPTH, HEIGHT, WIDTH } from "./coords";

export type CameraPreset = "glass" | "surface" | "orbit";

const SKY: Readonly<Record<Weather, number>> = { clear: 0xbfd9ee, rain: 0x7d8a96, snow: 0xd7dee6 };
const SUN: Readonly<Record<Weather, number>> = { clear: 2.6, rain: 0.9, snow: 1.5 };

export class Stage {
  readonly renderer: WebGLRenderer;
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(38, 1, 0.1, 200);
  readonly controls: OrbitControls;
  private readonly sun = new DirectionalLight(0xfff1d6, SUN.clear);
  private readonly hemi = new HemisphereLight(0xe3f0ff, 0x5a3d26, 0.9);
  private readonly sky = new Color(SKY.clear);
  private targetSky = new Color(SKY.clear);
  private targetSun = SUN.clear;

  constructor(readonly host: HTMLElement) {
    this.renderer = new WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = SRGBColorSpace;
    this.renderer.toneMapping = ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = PCFShadowMap;
    host.appendChild(this.renderer.domElement);
    const pmrem = new PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.45;
    this.scene.background = this.sky;
    this.scene.fog = new Fog(this.sky, 45, 110);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 60;
    this.preset("glass");
    this.sun.position.set(14, 26, 18);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    const cam = this.sun.shadow.camera;
    cam.left = -17;
    cam.right = 17;
    cam.top = 17;
    cam.bottom = -17;
    cam.near = 1;
    cam.far = 70;
    this.sun.shadow.bias = -0.0012;
    this.sun.shadow.normalBias = 0.08;
    this.sun.target.position.set(0, HEIGHT / 2, 0);
    this.scene.add(this.sun, this.sun.target, this.hemi);
    this.addTable();
    this.resize();
  }

  private addTable(): void {
    const wood = new MeshStandardMaterial({ color: 0x4a3324, roughness: 0.7 });
    const table = new Mesh(new BoxGeometry(70, 1, 40), wood);
    table.position.set(0, -1.1, 0);
    table.receiveShadow = true;
    this.scene.add(table);
    const floor = new Mesh(new PlaneGeometry(400, 400), new MeshStandardMaterial({ color: 0x2b2420, roughness: 1 }));
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -14;
    this.scene.add(floor);
  }

  preset(p: CameraPreset, focus?: Vector3): void {
    const center = focus ?? new Vector3(0, HEIGHT * 0.45, 0);
    switch (p) {
      case "glass":
        this.camera.position.set(center.x, center.y + 1.5, DEPTH / 2 + (focus ? 6 : 33));
        break;
      case "surface":
        this.camera.position.set(center.x + 4, HEIGHT + 9, DEPTH / 2 + 12);
        center.y = Math.max(center.y, HEIGHT * 0.7);
        break;
      case "orbit":
        this.camera.position.set(center.x - WIDTH * 0.7, HEIGHT * 1.1, DEPTH / 2 + 18);
        break;
      default: {
        const unreachable: never = p;
        return unreachable;
      }
    }
    this.controls.target.copy(center);
    this.controls.update();
  }

  setWeather(w: Weather): void {
    this.targetSky = new Color(SKY[w]);
    this.targetSun = SUN[w];
  }

  resize(): void {
    const w = this.host.clientWidth || window.innerWidth;
    const h = this.host.clientHeight || window.innerHeight;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render(dt: number): void {
    const k = Math.min(1, dt * 1.5);
    this.sky.lerp(this.targetSky, k);
    this.sun.intensity += (this.targetSun - this.sun.intensity) * k;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
