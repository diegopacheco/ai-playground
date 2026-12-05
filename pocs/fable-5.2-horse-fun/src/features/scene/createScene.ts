import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GAIT_PARAMS, mixGait, speedOf, type GaitParams } from "../horse/gait";
import { solvePose } from "../horse/pose";
import { createHorse } from "../horse/rig";
import type { Settings } from "../settings/types";
import { createGround } from "../world/ground";
import { createProps } from "../world/props";
import { createSky } from "../world/sky";
import { terrainHeight } from "../world/terrain";
import { createWeather } from "../world/weather";

const JUMP_SECONDS = 1.15;
const JUMP_REST_SECONDS = 1.2;

export type SceneHandle = {
  readonly setSettings: (settings: Settings) => void;
  readonly dispose: () => void;
};

export function createScene(container: HTMLElement, initial: Settings): SceneHandle {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 400);
  camera.position.set(-3.6, 2.3, 7.2);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 1.4, 0);
  controls.enableDamping = true;
  controls.minDistance = 4;
  controls.maxDistance = 40;
  controls.maxPolarAngle = Math.PI * 0.49;

  const sky = createSky(scene);
  const ground = createGround();
  const props = createProps();
  const weather = createWeather();
  const horse = createHorse();
  scene.add(ground.mesh, props.group, weather.group, horse.group);

  let settings = initial;
  horse.setXray(initial.xray);
  let gait: GaitParams = GAIT_PARAMS[initial.gait];
  let phase = 0;
  let distance = 0;
  let snow = 0;
  let jump = 0;
  let rest = 0;
  let frame = 0;
  let last = performance.now();

  function resize(): void {
    const { clientWidth, clientHeight } = container;
    renderer.setSize(clientWidth, clientHeight);
    camera.aspect = clientWidth / Math.max(1, clientHeight);
    camera.updateProjectionMatrix();
  }

  function advanceJump(dt: number): void {
    if (jump > 0) {
      jump += dt / JUMP_SECONDS;
      if (jump >= 1) {
        jump = 0;
        rest = JUMP_REST_SECONDS;
      }
      return;
    }
    rest = Math.max(0, rest - dt);
    if (settings.jumping && rest === 0) jump = 0.0001;
  }

  function tick(now: number): void {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    const blend = 1 - Math.exp(-dt * 3);
    gait = mixGait(gait, GAIT_PARAMS[settings.gait], blend);
    const speed = speedOf(gait);
    phase = (phase + gait.cadence * dt) % 1;
    distance += speed * dt;
    snow += ((settings.weather === "snow" ? 1 : 0) - snow) * (1 - Math.exp(-dt * 0.5));
    advanceJump(dt);

    const landscape = settings.landscape;
    horse.apply(solvePose({ gait, phase, jump, groundAt: (x) => terrainHeight(landscape, x + distance, 0) }));
    ground.update(landscape, distance, snow);
    props.update(landscape, distance);
    weather.update(settings.weather, dt, speed);
    sky.update(settings.time, settings.weather, blend);
    controls.update();
    renderer.render(scene, camera);
    frame = requestAnimationFrame(tick);
  }

  const observer = new ResizeObserver(resize);
  observer.observe(container);
  resize();
  frame = requestAnimationFrame(tick);

  return {
    setSettings: (next) => {
      settings = next;
      horse.setXray(next.xray);
    },
    dispose: () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
