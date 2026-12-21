import { horizontalEdge, verticalEdge, type Edge, type EdgeSet, type Tab } from "./edges";

export type Point = { readonly x: number; readonly y: number };

type Key = { readonly t: number; readonly n: number; readonly dt: number; readonly dn: number };

function keys(tab: Tab): readonly Key[] {
  const s = tab.size;
  const c = tab.center;
  const neck = 0.055 * tab.neck * s;
  const head = 0.115 * s;
  const lean = tab.lean;
  return [
    { t: 0, n: 0, dt: 1, dn: 0 },
    { t: c - 0.09 * s, n: 0.005, dt: 1, dn: 0.35 },
    { t: c - neck, n: 0.07 * s, dt: 0.15, dn: 1 },
    { t: c - head + lean, n: 0.175 * s, dt: 0, dn: 1 },
    { t: c + lean, n: 0.255 * s, dt: 1, dn: 0 },
    { t: c + head + lean, n: 0.175 * s, dt: 0, dn: -1 },
    { t: c + neck, n: 0.07 * s, dt: 0.15, dn: -1 },
    { t: c + 0.09 * s, n: 0.005, dt: 1, dn: -0.35 },
    { t: 1, n: 0, dt: 1, dn: 0 },
  ];
}

function cubic(a: number, b: number, c: number, d: number, u: number): number {
  const v = 1 - u;
  return v * v * v * a + 3 * v * v * u * b + 3 * v * u * u * c + u * u * u * d;
}

function unit(dt: number, dn: number): { readonly dt: number; readonly dn: number } {
  const len = Math.hypot(dt, dn) || 1;
  return { dt: dt / len, dn: dn / len };
}

export function edgeProfile(edge: Edge, samplesPerCurve: number): readonly { readonly t: number; readonly n: number }[] {
  if (edge.kind === "flat") return [{ t: 0, n: 0 }, { t: 1, n: 0 }];
  const ks = keys(edge.tab);
  const out: { t: number; n: number }[] = [{ t: 0, n: 0 }];
  for (let i = 0; i < ks.length - 1; i++) {
    const a = ks[i];
    const b = ks[i + 1];
    if (!a || !b) continue;
    const chord = Math.hypot(b.t - a.t, b.n - a.n) * 0.42;
    const ta = unit(a.dt, a.dn);
    const tb = unit(b.dt, b.dn);
    const c1t = a.t + ta.dt * chord;
    const c1n = a.n + ta.dn * chord;
    const c2t = b.t - tb.dt * chord;
    const c2n = b.n - tb.dn * chord;
    for (let k = 1; k <= samplesPerCurve; k++) {
      const u = k / samplesPerCurve;
      out.push({ t: cubic(a.t, c1t, c2t, b.t, u), n: edge.tab.sign * cubic(a.n, c1n, c2n, b.n, u) });
    }
  }
  return out;
}

function placeEdge(
  profile: readonly { readonly t: number; readonly n: number }[],
  start: Point,
  along: Point,
  normal: Point,
  cell: number,
): Point[] {
  return profile.map((p) => ({
    x: start.x + along.x * p.t * cell + normal.x * p.n * cell,
    y: start.y + along.y * p.t * cell + normal.y * p.n * cell,
  }));
}

function horizontalPoints(set: EdgeSet, col: number, row: number, cell: number, samples: number): Point[] {
  return placeEdge(edgeProfile(horizontalEdge(set, col, row), samples), { x: col * cell, y: row * cell }, { x: 1, y: 0 }, { x: 0, y: -1 }, cell);
}

function verticalPoints(set: EdgeSet, col: number, row: number, cell: number, samples: number): Point[] {
  return placeEdge(edgeProfile(verticalEdge(set, col, row), samples), { x: col * cell, y: row * cell }, { x: 0, y: 1 }, { x: -1, y: 0 }, cell);
}

export function pieceOutline(set: EdgeSet, col: number, row: number, cell: number, samples: number): readonly Point[] {
  const top = horizontalPoints(set, col, row, cell, samples);
  const right = verticalPoints(set, col + 1, row, cell, samples);
  const bottom = horizontalPoints(set, col, row + 1, cell, samples).reverse();
  const left = verticalPoints(set, col, row, cell, samples).reverse();
  return [...top.slice(0, -1), ...right.slice(0, -1), ...bottom.slice(0, -1), ...left.slice(0, -1)];
}

export function samplesFor(pieces: number): number {
  if (pieces <= 60) return 7;
  if (pieces <= 150) return 5;
  return 3;
}
