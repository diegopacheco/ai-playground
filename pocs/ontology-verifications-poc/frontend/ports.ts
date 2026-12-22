import { readFileSync } from "node:fs";

const lines = readFileSync(new URL("../scripts/ports.env", import.meta.url), "utf8").split("\n");

export function port(service: string): number {
  const line = lines.find((entry) => entry.startsWith(`${service}=`));
  if (!line) throw new Error(`${service} is not declared in scripts/ports.env`);
  return Number(line.slice(service.length + 1));
}
