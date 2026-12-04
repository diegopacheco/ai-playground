import * as THREE from "three";
import type { TimeOfDay, Weather } from "../settings/types";

type Mood = {
  readonly sky: number;
  readonly light: number;
  readonly sun: number;
  readonly ambient: number;
  readonly stars: number;
  readonly fogNear: number;
  readonly fogFar: number;
};

const MOODS: Readonly<Record<TimeOfDay, Readonly<Record<Weather, Mood>>>> = {
  day: {
    sunny: { sky: 0x8ec5f2, light: 0xfff1d6, sun: 2.6, ambient: 1.0, stars: 0, fogNear: 70, fogFar: 190 },
    rain: { sky: 0x74808c, light: 0xcfd8e2, sun: 0.8, ambient: 0.8, stars: 0, fogNear: 25, fogFar: 130 },
    snow: { sky: 0xc3ccd6, light: 0xf0f4ff, sun: 1.1, ambient: 1.0, stars: 0, fogNear: 20, fogFar: 120 },
  },
  night: {
    sunny: { sky: 0x0a1030, light: 0x9fb4ff, sun: 0.7, ambient: 0.3, stars: 1, fogNear: 60, fogFar: 180 },
    rain: { sky: 0x070a14, light: 0x7f8fb8, sun: 0.3, ambient: 0.22, stars: 0, fogNear: 20, fogFar: 110 },
    snow: { sky: 0x1b2233, light: 0xaab8d8, sun: 0.45, ambient: 0.32, stars: 0.15, fogNear: 18, fogFar: 110 },
  },
};

const SUN_SPOT = new THREE.Vector3(35, 60, 28);
const MOON_SPOT = new THREE.Vector3(-40, 52, -30);

export type Sky = {
  readonly update: (time: TimeOfDay, weather: Weather, blend: number) => void;
};

function createStars(material: THREE.PointsMaterial): THREE.Points {
  const positions = new Float32Array(700 * 3);
  const spot = new THREE.Vector3();
  for (let i = 0; i < 700; i++) {
    spot.setFromSphericalCoords(185, Math.acos(Math.random() * 0.95), Math.random() * Math.PI * 2);
    spot.toArray(positions, i * 3);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  return new THREE.Points(geometry, material);
}

export function createSky(scene: THREE.Scene): Sky {
  const background = new THREE.Color(MOODS.day.sunny.sky);
  const fog = new THREE.Fog(background.getHex(), 70, 190);
  scene.background = background;
  scene.fog = fog;

  const ambient = new THREE.HemisphereLight(0xffffff, 0x6b5a48, 1);
  const sun = new THREE.DirectionalLight(0xffffff, 2.6);
  sun.position.copy(SUN_SPOT);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = -14;
  sun.shadow.camera.right = 14;
  sun.shadow.camera.top = 14;
  sun.shadow.camera.bottom = -14;
  sun.shadow.camera.far = 200;

  const orbMaterial = new THREE.MeshBasicMaterial({ color: 0xfff3b0, fog: false, transparent: true });
  const orb = new THREE.Mesh(new THREE.SphereGeometry(7, 24, 16), orbMaterial);
  const starMaterial = new THREE.PointsMaterial({ color: 0xffffff, size: 1.1, transparent: true, opacity: 0, fog: false });
  scene.add(ambient, sun, sun.target, orb, createStars(starMaterial));

  const target = new THREE.Color();

  function update(time: TimeOfDay, weather: Weather, blend: number): void {
    const mood = MOODS[time][weather];
    background.lerp(target.setHex(mood.sky), blend);
    fog.color.copy(background);
    fog.near += (mood.fogNear - fog.near) * blend;
    fog.far += (mood.fogFar - fog.far) * blend;
    sun.color.lerp(target.setHex(mood.light), blend);
    sun.intensity += (mood.sun - sun.intensity) * blend;
    ambient.intensity += (mood.ambient - ambient.intensity) * blend;
    sun.position.lerp(time === "day" ? SUN_SPOT : MOON_SPOT, blend);
    orb.position.copy(sun.position).normalize().multiplyScalar(170);
    orbMaterial.color.lerp(target.setHex(time === "day" ? 0xfff3b0 : 0xe8ecff), blend);
    orbMaterial.opacity += ((weather === "sunny" ? 1 : 0) - orbMaterial.opacity) * blend;
    starMaterial.opacity += (mood.stars - starMaterial.opacity) * blend;
  }

  return { update };
}
