import { expect, test } from "vitest";
import { aClass, aRule } from "../../test/builders";
import { layout, rulesFor } from "./hierarchy";

const classes = [
  aClass("schema:Thing"),
  aClass("schema:Action", ["schema:Thing"]),
  aClass("schema:PayAction", ["schema:Action"]),
  aClass("prov:Activity"),
  aClass("schema:Unrelated", ["schema:Thing"]),
  aClass("shop:RefundAction", ["schema:PayAction", "prov:Activity"]),
];

test("the graph shows shop classes with their ancestors and leaves out the rest of schema.org", () => {
  const ids = layout(classes).nodes.map((node) => node.item.id);
  expect(ids.toSorted()).toEqual([
    "prov:Activity",
    "schema:Action",
    "schema:PayAction",
    "schema:Thing",
    "shop:RefundAction",
  ]);
});

test("every parent sits left of its child, so the graph reads in one direction", () => {
  const { edges } = layout(classes);
  expect(edges).toHaveLength(4);
  expect(edges.filter((edge) => edge.from.x >= edge.to.x)).toEqual([]);
});

test("no two classes share a place", () => {
  const { nodes } = layout(classes);
  expect(new Set(nodes.map((node) => `${node.x} ${node.y}`)).size).toBe(nodes.length);
});

test("an empty ontology has an empty graph", () => {
  expect(layout([])).toEqual({ nodes: [], edges: [], width: 0, height: 0 });
});

test("a class inherits the rules of its ancestors and never those of its children", () => {
  const rules = [aRule("price", "schema:Action"), aRule("once", "shop:RefundAction")];
  expect(rulesFor(classes, rules, "shop:RefundAction").map((rule) => rule.id)).toEqual(["price", "once"]);
  expect(rulesFor(classes, rules, "schema:PayAction").map((rule) => rule.id)).toEqual(["price"]);
});
