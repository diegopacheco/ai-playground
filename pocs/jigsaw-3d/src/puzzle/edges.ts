import { between, type Rng } from "./rng";

export type Tab = {
  readonly sign: 1 | -1;
  readonly center: number;
  readonly size: number;
  readonly neck: number;
  readonly lean: number;
};

export type Edge = { readonly kind: "flat" } | { readonly kind: "tab"; readonly tab: Tab };

export type EdgeSet = {
  readonly cols: number;
  readonly rows: number;
  readonly horizontal: readonly Edge[];
  readonly vertical: readonly Edge[];
};

const FLAT: Edge = { kind: "flat" };

function randomTab(rng: Rng): Edge {
  return {
    kind: "tab",
    tab: {
      sign: rng() < 0.5 ? 1 : -1,
      center: between(rng, 0.44, 0.56),
      size: between(rng, 0.9, 1.08),
      neck: between(rng, 0.9, 1.1),
      lean: between(rng, -0.04, 0.04),
    },
  };
}

export function generateEdges(cols: number, rows: number, rng: Rng): EdgeSet {
  const horizontal: Edge[] = [];
  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c < cols; c++) horizontal.push(r === 0 || r === rows ? FLAT : randomTab(rng));
  }
  const vertical: Edge[] = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c <= cols; c++) vertical.push(c === 0 || c === cols ? FLAT : randomTab(rng));
  }
  return { cols, rows, horizontal, vertical };
}

export function horizontalEdge(set: EdgeSet, col: number, row: number): Edge {
  return set.horizontal[row * set.cols + col] ?? FLAT;
}

export function verticalEdge(set: EdgeSet, col: number, row: number): Edge {
  return set.vertical[row * (set.cols + 1) + col] ?? FLAT;
}
