import type { OntologyClass, Rule } from "../../api/types";

export type Node = { readonly item: OntologyClass; readonly x: number; readonly y: number };
export type Edge = { readonly from: Node; readonly to: Node };
export type Layout = {
  readonly nodes: readonly Node[];
  readonly edges: readonly Edge[];
  readonly width: number;
  readonly height: number;
};

export const BOX = { width: 178, height: 30, columnGap: 46, rowGap: 14 } as const;

export function layout(classes: readonly OntologyClass[]): Layout {
  const byId = new Map(classes.map((item) => [item.id, item]));
  const shown = ancestorsOf(byId, classes.filter((item) => item.vocabulary === "shop").map((item) => item.id));
  const depths = new Map<string, number>();
  for (const id of shown) depthOf(byId, id, depths);

  const nodes = new Map<string, Node>();
  const columns = Math.max(-1, ...depths.values()) + 1;
  for (let column = 0; column < columns; column += 1) {
    const ids = [...shown].filter((id) => depths.get(id) === column);
    const placed = ids
      .map((id) => ({ id, rank: parentRank(byId, nodes, id) }))
      .toSorted((a, b) => a.rank - b.rank || a.id.localeCompare(b.id));
    placed.forEach(({ id }, row) => {
      const item = byId.get(id);
      if (item) {
        nodes.set(id, { item, x: column * (BOX.width + BOX.columnGap), y: row * (BOX.height + BOX.rowGap) });
      }
    });
  }

  const all = [...nodes.values()];
  return {
    nodes: all,
    edges: all.flatMap((to) =>
      to.item.parents.flatMap((parent) => {
        const from = nodes.get(parent);
        return from ? [{ from, to }] : [];
      }),
    ),
    width: Math.max(0, ...all.map((node) => node.x + BOX.width)),
    height: Math.max(0, ...all.map((node) => node.y + BOX.height)),
  };
}

export function rulesFor(classes: readonly OntologyClass[], rules: readonly Rule[], id: string): readonly Rule[] {
  const lineage = ancestorsOf(new Map(classes.map((item) => [item.id, item])), [id]);
  return rules.filter((rule) => lineage.has(rule.target));
}

function ancestorsOf(byId: ReadonlyMap<string, OntologyClass>, start: readonly string[]): ReadonlySet<string> {
  const found = new Set<string>();
  const pending = [...start];
  for (let id = pending.pop(); id !== undefined; id = pending.pop()) {
    const item = byId.get(id);
    if (!item || found.has(id)) continue;
    found.add(id);
    pending.push(...item.parents);
  }
  return found;
}

function depthOf(byId: ReadonlyMap<string, OntologyClass>, id: string, depths: Map<string, number>): number {
  const known = depths.get(id);
  if (known !== undefined) return known;
  const parents = (byId.get(id)?.parents ?? []).filter((parent) => byId.has(parent));
  const depth = Math.max(-1, ...parents.map((parent) => depthOf(byId, parent, depths))) + 1;
  depths.set(id, depth);
  return depth;
}

function parentRank(byId: ReadonlyMap<string, OntologyClass>, nodes: ReadonlyMap<string, Node>, id: string): number {
  const rows = (byId.get(id)?.parents ?? []).flatMap((parent) => nodes.get(parent)?.y ?? []);
  return rows.length === 0 ? 0 : rows.reduce((sum, row) => sum + row, 0) / rows.length;
}
