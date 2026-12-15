type Moving = { readonly x: number; readonly y?: number; readonly z: number };

const MAX_JUMP = 2;

export class Interp {
  alpha = 1;
  x = 0;
  y = 0;
  z = 0;
  private readonly prev = new WeakMap<Moving, [number, number, number]>();

  capture(items: Iterable<Moving>): void {
    for (const m of items) {
      const p = this.prev.get(m);
      if (p) {
        p[0] = m.x;
        p[1] = m.y ?? 0;
        p[2] = m.z;
      } else this.prev.set(m, [m.x, m.y ?? 0, m.z]);
    }
  }

  at(m: Moving): this {
    const p = this.prev.get(m);
    const y = m.y ?? 0;
    if (!p || Math.abs(m.x - p[0]) + Math.abs(y - p[1]) + Math.abs(m.z - p[2]) > MAX_JUMP) {
      this.x = m.x;
      this.y = y;
      this.z = m.z;
      return this;
    }
    const k = this.alpha;
    this.x = p[0] + (m.x - p[0]) * k;
    this.y = p[1] + (y - p[1]) * k;
    this.z = p[2] + (m.z - p[2]) * k;
    return this;
  }
}
