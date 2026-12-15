import { BufferAttribute, BufferGeometry, Color, Points, PointsMaterial, type Scene } from "three";
import { CELLS, xOf, yOf, zOf } from "../sim/grid";
import type { Simulation } from "../sim/simulation";
import { wx, wy, wz } from "./coords";

const MAX_POINTS = 14000;
const MIN_LEVEL = 0.4;

export class TrailsView {
  private readonly points: Points;
  private readonly pos = new Float32Array(MAX_POINTS * 3);
  private readonly col = new Float32Array(MAX_POINTS * 3);
  private readonly tint = new Color();
  private timer = 0;

  constructor(scene: Scene) {
    const g = new BufferGeometry();
    g.setAttribute("position", new BufferAttribute(this.pos, 3));
    g.setAttribute("color", new BufferAttribute(this.col, 3));
    this.points = new Points(g, new PointsMaterial({ size: 0.11, vertexColors: true, transparent: true, opacity: 0.85, depthWrite: false }));
    this.points.frustumCulled = false;
    scene.add(this.points);
  }

  update(sim: Simulation, visible: boolean, cut: number, dt: number): void {
    this.points.visible = visible;
    if (!visible) return;
    this.timer -= dt;
    if (this.timer > 0) return;
    this.timer = 0.4;
    let n = 0;
    for (const c of sim.colonies) {
      this.tint.set(c.species.color).lerp(new Color(0xfff3a0), 0.45);
      for (let i = 0; i < CELLS && n < MAX_POINTS; i++) {
        if ((c.pher[i] ?? 0) < MIN_LEVEL || zOf(i) < cut) continue;
        this.pos.set([wx(xOf(i) + 0.5), wy(yOf(i)) + 0.04, wz(zOf(i) + 0.5)], n * 3);
        this.col.set([this.tint.r, this.tint.g, this.tint.b], n * 3);
        n++;
      }
    }
    const g = this.points.geometry;
    g.setDrawRange(0, n);
    g.attributes["position"]!.needsUpdate = true;
    g.attributes["color"]!.needsUpdate = true;
  }
}
