import { BufferAttribute, BufferGeometry, LineBasicMaterial, LineSegments, Points, PointsMaterial, type Scene } from "three";
import type { Weather } from "../sim/types";
import { DEPTH, HEIGHT, WIDTH } from "./coords";

const DROPS = 1400;
const FLAKES = 1600;
const FLOOR = HEIGHT * 0.55;

export class WeatherView {
  private readonly rain: LineSegments;
  private readonly snow: Points;
  private readonly rainPos = new Float32Array(DROPS * 6);
  private readonly snowPos = new Float32Array(FLAKES * 3);

  constructor(scene: Scene) {
    for (let i = 0; i < DROPS; i++) this.resetDrop(i, Math.random());
    for (let i = 0; i < FLAKES; i++) this.resetFlake(i, Math.random());
    const rg = new BufferGeometry();
    rg.setAttribute("position", new BufferAttribute(this.rainPos, 3));
    this.rain = new LineSegments(rg, new LineBasicMaterial({ color: 0xb8d4ff, transparent: true, opacity: 0.55 }));
    const sg = new BufferGeometry();
    sg.setAttribute("position", new BufferAttribute(this.snowPos, 3));
    this.snow = new Points(sg, new PointsMaterial({ color: 0xffffff, size: 0.09, transparent: true, opacity: 0.9 }));
    this.rain.frustumCulled = false;
    this.snow.frustumCulled = false;
    scene.add(this.rain, this.snow);
  }

  private resetDrop(i: number, h: number): void {
    const x = (Math.random() - 0.5) * WIDTH;
    const z = (Math.random() - 0.5) * DEPTH;
    const y = FLOOR + h * (HEIGHT + 6 - FLOOR);
    this.rainPos.set([x, y, z, x - 0.04, y + 0.35, z], i * 6);
  }

  private resetFlake(i: number, h: number): void {
    this.snowPos.set([(Math.random() - 0.5) * WIDTH, FLOOR + h * (HEIGHT + 6 - FLOOR), (Math.random() - 0.5) * DEPTH], i * 3);
  }

  update(weather: Weather, dt: number, time: number): void {
    this.rain.visible = weather === "rain";
    this.snow.visible = weather === "snow";
    if (this.rain.visible) {
      for (let i = 0; i < DROPS; i++) {
        const o = i * 6;
        const y = (this.rainPos[o + 1] ?? 0) - 18 * dt;
        if (y < FLOOR) this.resetDrop(i, 1);
        else {
          this.rainPos[o + 1] = y;
          this.rainPos[o + 4] = y + 0.35;
        }
      }
      this.rain.geometry.attributes["position"]!.needsUpdate = true;
    }
    if (this.snow.visible) {
      for (let i = 0; i < FLAKES; i++) {
        const o = i * 3;
        const y = (this.snowPos[o + 1] ?? 0) - 1.2 * dt;
        if (y < FLOOR) this.resetFlake(i, 1);
        else {
          this.snowPos[o + 1] = y;
          this.snowPos[o] = (this.snowPos[o] ?? 0) + Math.sin(time * 1.5 + i) * 0.006;
        }
      }
      this.snow.geometry.attributes["position"]!.needsUpdate = true;
    }
  }
}
