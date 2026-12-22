import { ACESFilmicToneMapping, Color, DirectionalLight, Fog, HemisphereLight, MOUSE, PCFSoftShadowMap, PerspectiveCamera, PMREMGenerator, PointLight, Scene, SRGBColorSpace, TOUCH, Vector3, WebGLRenderer } from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

export type Stage = {
  readonly renderer: WebGLRenderer;
  readonly scene: Scene;
  readonly camera: PerspectiveCamera;
  readonly controls: OrbitControls;
  readonly key: DirectionalLight;
  readonly lamp: PointLight;
  readonly frameTo: (halfWidth: number, halfDepth: number, instant: boolean) => void;
  readonly topView: () => void;
  readonly onFrame: (fn: (now: number) => void) => void;
  readonly dispose: () => void;
};

const BACKDROP = 0x120d0a;

export function createStage(host: HTMLElement): Stage {
  const renderer = new WebGLRenderer({ antialias: true, powerPreference: "high-performance", preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFSoftShadowMap;
  host.appendChild(renderer.domElement);

  const scene = new Scene();
  scene.background = new Color(BACKDROP);
  scene.fog = new Fog(BACKDROP, 40, 95);
  const pmrem = new PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.35;

  const camera = new PerspectiveCamera(38, 1, 1, 400);
  camera.position.set(0, 18, 16);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.mouseButtons = { LEFT: MOUSE.PAN, MIDDLE: MOUSE.DOLLY, RIGHT: MOUSE.ROTATE };
  controls.touches = { ONE: TOUCH.PAN, TWO: TOUCH.DOLLY_ROTATE };
  controls.screenSpacePanning = false;
  controls.maxPolarAngle = Math.PI * 0.44;
  controls.minDistance = 3;
  controls.maxDistance = 90;

  scene.add(new HemisphereLight(0xfff1dc, 0x2a1d14, 0.9));
  const key = new DirectionalLight(0xffe2bd, 2.4);
  key.position.set(-14, 26, 10);
  key.castShadow = true;
  const shadowSize = window.matchMedia("(pointer: coarse)").matches ? 2048 : 4096;
  key.shadow.mapSize.set(shadowSize, shadowSize);
  key.shadow.bias = -0.0004;
  key.shadow.normalBias = 0.02;
  key.shadow.radius = 4;
  scene.add(key, key.target);
  const fill = new DirectionalLight(0x9fb8ff, 0.35);
  fill.position.set(16, 10, -14);
  scene.add(fill);
  const lamp = new PointLight(0xffc988, 60, 40, 1.6);
  scene.add(lamp);

  const goal = { pos: new Vector3(), target: new Vector3(), active: false };
  let framed: { readonly halfWidth: number; readonly halfDepth: number } | undefined;
  const frameTo = (halfWidth: number, halfDepth: number, instant: boolean): void => {
    framed = { halfWidth, halfDepth };
    const upright = camera.aspect < 1;
    const span = Math.max((halfWidth * 1.08) / Math.min(1, camera.aspect), halfDepth * (upright ? 1.2 : 1.55));
    const shift = halfDepth * (upright ? 0.16 : 0.06);
    const dist = span / Math.tan((camera.fov * Math.PI) / 360) * 1.02;
    goal.target.set(0, 0, shift);
    goal.pos.set(0, dist * 0.8, dist * 0.6 + shift);
    const shadowSpan = Math.max(halfWidth, halfDepth) * 1.3;
    key.shadow.camera.left = -shadowSpan;
    key.shadow.camera.right = shadowSpan;
    key.shadow.camera.top = shadowSpan;
    key.shadow.camera.bottom = -shadowSpan;
    key.shadow.camera.far = 120;
    key.shadow.camera.updateProjectionMatrix();
    controls.maxDistance = dist * 2;
    scene.fog = new Fog(BACKDROP, dist * 1.3, dist * 3.2);
    if (instant) {
      camera.position.copy(goal.pos);
      controls.target.copy(goal.target);
      goal.active = false;
    } else goal.active = true;
  };

  const topView = (): void => {
    const d = camera.position.distanceTo(controls.target);
    goal.target.copy(controls.target);
    goal.pos.set(controls.target.x, d * 0.97, controls.target.z + d * 0.25);
    goal.active = true;
  };

  const resize = (): void => {
    const w = host.clientWidth || 1;
    const h = host.clientHeight || 1;
    renderer.setSize(w, h, false);
    const turned = camera.aspect < 1 !== w / h < 1;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    if (framed && turned) frameTo(framed.halfWidth, framed.halfDepth, false);
  };
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  resize();

  const hooks: ((now: number) => void)[] = [];
  let raf = 0;
  const loop = (now: number): void => {
    raf = requestAnimationFrame(loop);
    if (goal.active) {
      camera.position.lerp(goal.pos, 0.06);
      controls.target.lerp(goal.target, 0.06);
      if (camera.position.distanceTo(goal.pos) < 0.02) goal.active = false;
    }
    for (const fn of hooks) fn(now);
    controls.update();
    renderer.render(scene, camera);
  };
  raf = requestAnimationFrame(loop);

  return {
    renderer,
    scene,
    camera,
    controls,
    key,
    lamp,
    frameTo,
    topView,
    onFrame: (fn) => hooks.push(fn),
    dispose: () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      controls.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
