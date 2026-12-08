import { type Doc, parseDoc } from "./markdown";

const featureFiles = import.meta.glob<string>("../../../../features/*/*.md", { query: "?raw", import: "default", eager: true });
const evidenceFiles = import.meta.glob<string>("../../../../artifacts/*/evidence.json", { query: "?raw", import: "default", eager: true });
const ruleFile = import.meta.glob<string>("../../../../CLAUDE.md", { query: "?raw", import: "default", eager: true });

export type FeatureDocs = {
  readonly id: string;
  readonly featureMap: Doc | undefined;
  readonly correct: Doc | undefined;
  readonly evidence: string | undefined;
};

const ORDER: readonly string[] = ["books", "members", "loans", "platform"];

function featureOf(path: string): string {
  return path.split("/").at(-2) ?? "";
}

function find(files: Record<string, string>, id: string, name: string): string | undefined {
  return Object.entries(files).find(([path]) => featureOf(path) === id && path.endsWith(name))?.[1];
}

const ids = [...new Set(Object.keys(featureFiles).map(featureOf))].filter((id) => id !== "").sort((a, b) => ORDER.indexOf(a) - ORDER.indexOf(b));

export const features: readonly FeatureDocs[] = ids.map((id) => {
  const map = find(featureFiles, id, "/feature-map.md");
  const correct = find(featureFiles, id, "/correct.md");
  return {
    id,
    featureMap: map ? parseDoc(map) : undefined,
    correct: correct ? parseDoc(correct) : undefined,
    evidence: find(evidenceFiles, id, "/evidence.json"),
  };
});

export const ruleTable: Doc | undefined = Object.values(ruleFile)[0] ? parseDoc(Object.values(ruleFile)[0] ?? "") : undefined;

export function featureById(id: string): FeatureDocs | undefined {
  return features.find((f) => f.id === id);
}
