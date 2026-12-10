export type Rng = {
  readonly next: () => number;
  readonly int: (low: number, high: number) => number;
  readonly pick: <T>(values: readonly T[]) => T;
  readonly text: (alphabet: string, maxLength: number) => string;
};

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function rng(seed: number): Rng {
  const next = mulberry32(seed);
  const int = (low: number, high: number) => low + Math.floor(next() * (high - low + 1));
  return {
    next,
    int,
    pick: (values) => {
      const value = values[int(0, values.length - 1)];
      if (value === undefined) throw new Error("pick from an empty list");
      return value;
    },
    text: (alphabet, maxLength) => Array.from({ length: int(0, maxLength) }, () => alphabet[int(0, alphabet.length - 1)]).join(""),
  };
}

export function forAll<T>(tries: number, generate: (r: Rng) => T, check: (value: T) => void): void {
  const seed = Number(process.env.PROPERTY_SEED ?? Math.floor(Math.random() * 2 ** 31));
  const r = rng(seed);
  for (let i = 0; i < tries; i++) {
    const value = generate(r);
    try {
      check(value);
    } catch (e) {
      const why = e instanceof Error ? e.message : String(e);
      throw new Error(`property failed on try ${i}, rerun with PROPERTY_SEED=${seed}, input: ${JSON.stringify(value)}\n${why}`);
    }
  }
}
