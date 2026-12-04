import * as THREE from "three";
import type { Weather } from "../settings/types";

const COUNT = 3500;
const SPAN = 70;
const CEILING = 32;
const STREAK = 0.035;

type Fall = { readonly speed: number; readonly sway: number };

const FALLS: Readonly<Record<Weather, Fall>> = {
  sunny: { speed: 0, sway: 0 },
  rain: { speed: 34, sway: 0 },
  snow: { speed: 2.6, sway: 0.9 },
};

export type WeatherFx = {
  readonly group: THREE.Group;
  readonly update: (weather: Weather, dt: number, wind: number) => void;
};

export function createWeather(): WeatherFx {
  const drops = new Float32Array(COUNT * 3);
  for (let i = 0; i < COUNT; i++) {
    drops[i * 3] = (Math.random() - 0.5) * SPAN;
    drops[i * 3 + 1] = Math.random() * CEILING;
    drops[i * 3 + 2] = (Math.random() - 0.5) * SPAN;
  }

  const flakeGeometry = new THREE.BufferGeometry();
  flakeGeometry.setAttribute("position", new THREE.BufferAttribute(drops, 3));
  const flakes = new THREE.Points(
    flakeGeometry,
    new THREE.PointsMaterial({ color: 0xffffff, size: 0.11, transparent: true, opacity: 0.95 }),
  );

  const streaks = new Float32Array(COUNT * 6);
  const rainGeometry = new THREE.BufferGeometry();
  rainGeometry.setAttribute("position", new THREE.BufferAttribute(streaks, 3));
  const rain = new THREE.LineSegments(
    rainGeometry,
    new THREE.LineBasicMaterial({ color: 0xb9d4f0, transparent: true, opacity: 0.6 }),
  );

  flakes.frustumCulled = false;
  rain.frustumCulled = false;
  const group = new THREE.Group();
  group.add(flakes, rain);
  let clock = 0;

  function update(weather: Weather, dt: number, wind: number): void {
    flakes.visible = weather === "snow";
    rain.visible = weather === "rain";
    if (weather === "sunny") return;
    const fall = FALLS[weather];
    clock += dt;
    for (let i = 0; i < COUNT; i++) {
      const at = i * 3;
      const drift = fall.sway * Math.sin(clock * 1.3 + i) - wind;
      const x = (drops[at] ?? 0) + drift * dt;
      const y = (drops[at + 1] ?? 0) - fall.speed * dt;
      drops[at] = x < -SPAN / 2 ? x + SPAN : x > SPAN / 2 ? x - SPAN : x;
      drops[at + 1] = y < 0 ? y + CEILING : y;
      if (weather === "rain") {
        const z = drops[at + 2] ?? 0;
        streaks.set([x, y, z, x + wind * STREAK, y + fall.speed * STREAK, z], i * 6);
      }
    }
    flakeGeometry.getAttribute("position").needsUpdate = true;
    rainGeometry.getAttribute("position").needsUpdate = true;
  }

  return { group, update };
}
