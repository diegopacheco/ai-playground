export const LANDSCAPES = ["colorado", "arizona", "texas"] as const;
export type Landscape = (typeof LANDSCAPES)[number];

export type Rgb = readonly [number, number, number];

const SNOW: Rgb = [0.95, 0.96, 1];

function hash(ix: number, iz: number): number {
  const n = Math.sin(ix * 127.1 + iz * 311.7) * 43758.5453;
  return n - Math.floor(n);
}

function noise(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const near = hash(ix, iz) + (hash(ix + 1, iz) - hash(ix, iz)) * ux;
  const far = hash(ix, iz + 1) + (hash(ix + 1, iz + 1) - hash(ix, iz + 1)) * ux;
  return near + (far - near) * uz;
}

function fbm(x: number, z: number): number {
  return noise(x, z) * 0.57 + noise(x * 2.1, z * 2.1) * 0.29 + noise(x * 4.3, z * 4.3) * 0.14;
}

function smooth(edge0: number, edge1: number, value: number): number {
  const t = Math.min(1, Math.max(0, (value - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function blend(a: Rgb, b: Rgb, t: number): Rgb {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

export function terrainHeight(landscape: Landscape, x: number, z: number): number {
  const away = smooth(8, 70, Math.abs(z));
  switch (landscape) {
    case "colorado": {
      const trail = 0.45 * Math.sin(x * 0.045) + 0.25 * Math.sin(x * 0.11 + 1);
      return trail + away * away * 46 * fbm(x * 0.012 + 7, z * 0.012) + away * 3 * fbm(x * 0.05, z * 0.05);
    }
    case "arizona": {
      const trail = 0.2 * Math.sin(x * 0.04);
      const mesa = fbm(x * 0.011 + 3, z * 0.011 + 9);
      return trail + away * (24 * smooth(0.5, 0.56, mesa) + 5 * mesa) + away * 0.8 * fbm(x * 0.08, z * 0.08);
    }
    case "texas": {
      const trail = 0.3 * Math.sin(x * 0.03) + 0.12 * Math.sin(x * 0.1);
      return trail + away * 3.5 * fbm(x * 0.02, z * 0.02);
    }
    default: {
      const unreachable: never = landscape;
      return unreachable;
    }
  }
}

function baseColor(landscape: Landscape, x: number, z: number, height: number): Rgb {
  const patch = fbm(x * 0.06 + 20, z * 0.06 + 5);
  switch (landscape) {
    case "colorado": {
      const grass = blend([0.27, 0.5, 0.22], [0.42, 0.6, 0.27], patch);
      const rock = blend(grass, [0.46, 0.44, 0.42], smooth(9, 16, height));
      return blend(rock, SNOW, smooth(21, 27, height));
    }
    case "arizona": {
      const sand = blend([0.86, 0.56, 0.33], [0.78, 0.45, 0.26], patch);
      const strata = 0.5 + 0.5 * Math.sin(height * 1.4);
      const cliff = blend([0.7, 0.3, 0.17], [0.82, 0.42, 0.24], strata);
      return blend(sand, cliff, smooth(5, 9, height));
    }
    case "texas":
      return blend([0.76, 0.68, 0.38], [0.43, 0.55, 0.24], patch);
    default: {
      const unreachable: never = landscape;
      return unreachable;
    }
  }
}

export function terrainColor(landscape: Landscape, x: number, z: number, height: number, snow: number): Rgb {
  return blend(baseColor(landscape, x, z, height), SNOW, snow * 0.85);
}
