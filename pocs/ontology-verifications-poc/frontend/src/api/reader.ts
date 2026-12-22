export class Reader {
  readonly #fields: Record<string, unknown>;
  readonly #path: string;

  constructor(raw: unknown, path: string) {
    if (!isRecord(raw)) throw new TypeError(`${path} is not an object`);
    this.#fields = raw;
    this.#path = path;
  }

  string(key: string): string {
    const value = this.#fields[key];
    if (typeof value !== "string") throw this.#wrong(key, "a string");
    return value;
  }

  optionalString(key: string): string | null {
    return this.#fields[key] === null ? null : this.string(key);
  }

  number(key: string): number {
    const value = this.#fields[key];
    if (typeof value !== "number") throw this.#wrong(key, "a number");
    return value;
  }

  boolean(key: string): boolean {
    const value = this.#fields[key];
    if (typeof value !== "boolean") throw this.#wrong(key, "a boolean");
    return value;
  }

  child<T>(key: string, decode: (item: Reader) => T): T {
    return decode(new Reader(this.#fields[key], `${this.#path}.${key}`));
  }

  list<T>(key: string, decode: (item: Reader) => T): readonly T[] {
    return readList(this.#fields[key], `${this.#path}.${key}`, decode);
  }

  strings(key: string): readonly string[] {
    const value = this.#fields[key];
    if (!Array.isArray(value) || !value.every((item) => typeof item === "string")) {
      throw this.#wrong(key, "a list of strings");
    }
    return value;
  }

  #wrong(key: string, expected: string): TypeError {
    return new TypeError(`${this.#path}.${key} is not ${expected}`);
  }
}

export function readList<T>(raw: unknown, path: string, decode: (item: Reader) => T): readonly T[] {
  if (!Array.isArray(raw)) throw new TypeError(`${path} is not a list`);
  return raw.map((item, index) => decode(new Reader(item, `${path}[${index}]`)));
}

function isRecord(raw: unknown): raw is Record<string, unknown> {
  return typeof raw === "object" && raw !== null && !Array.isArray(raw);
}
