import { BoxGeometry, DoubleSide, EdgesGeometry, Group, LineBasicMaterial, LineSegments, Mesh, MeshPhysicalMaterial, MeshStandardMaterial } from "three";
import { DEPTH, HEIGHT, WIDTH } from "./coords";

const PANE = 0.06;
const GAP = 0.09;

export function buildTank(): Group {
  const tank = new Group();
  const glass = new MeshPhysicalMaterial({
    color: 0xdff2ff, transparent: true, opacity: 0.14, roughness: 0.03, metalness: 0,
    clearcoat: 1, clearcoatRoughness: 0.02, envMapIntensity: 2.2, side: DoubleSide, depthWrite: false,
  });
  const h = HEIGHT + 0.6;
  const panes: readonly (readonly [number, number, number, number, number, number])[] = [
    [WIDTH, h, PANE, 0, h / 2, DEPTH / 2 + GAP],
    [WIDTH, h, PANE, 0, h / 2, -DEPTH / 2 - GAP],
    [PANE, h, DEPTH, WIDTH / 2 + GAP, h / 2, 0],
    [PANE, h, DEPTH, -WIDTH / 2 - GAP, h / 2, 0],
  ];
  for (const [w, ph, d, x, y, z] of panes) {
    const pane = new Mesh(new BoxGeometry(w, ph, d), glass);
    pane.position.set(x, y, z);
    pane.renderOrder = 10;
    tank.add(pane);
  }
  const edges = new LineSegments(
    new EdgesGeometry(new BoxGeometry(WIDTH + GAP * 2, h, DEPTH + GAP * 2)),
    new LineBasicMaterial({ color: 0xf2fbff, transparent: true, opacity: 0.55 }),
  );
  edges.position.y = h / 2;
  tank.add(edges);
  const wood = new MeshStandardMaterial({ color: 0x6e4a2c, roughness: 0.55, metalness: 0.05 });
  const dark = new MeshStandardMaterial({ color: 0x3d2817, roughness: 0.6 });
  const base = new Mesh(new BoxGeometry(WIDTH + 1.2, 0.6, DEPTH + 1.2), wood);
  base.position.y = -0.3;
  base.castShadow = true;
  base.receiveShadow = true;
  tank.add(base);
  const trim = new Mesh(new BoxGeometry(WIDTH + 1.4, 0.12, DEPTH + 1.4), dark);
  trim.position.y = -0.56;
  tank.add(trim);
  const post = 0.22;
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const p = new Mesh(new BoxGeometry(post, h + 0.2, post), wood);
      p.position.set(sx * (WIDTH / 2 + post / 2), h / 2, sz * (DEPTH / 2 + post / 2));
      p.castShadow = true;
      tank.add(p);
    }
  }
  for (const sz of [-1, 1]) {
    const rail = new Mesh(new BoxGeometry(WIDTH + post * 2, post, post), wood);
    rail.position.set(0, h + 0.05, sz * (DEPTH / 2 + post / 2));
    rail.castShadow = true;
    tank.add(rail);
  }
  for (const sx of [-1, 1]) {
    const rail = new Mesh(new BoxGeometry(post, post, DEPTH + post * 2), wood);
    rail.position.set(sx * (WIDTH / 2 + post / 2), h + 0.05, 0);
    tank.add(rail);
  }
  return tank;
}
