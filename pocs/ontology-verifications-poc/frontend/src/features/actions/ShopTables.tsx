import { createColumnHelper } from "@tanstack/react-table";
import type { Decision, Order } from "../../api/types";
import { DataTable, plainFeatures } from "../../components/DataTable";
import { Pill } from "../../components/Feedback";
import { summary } from "./proposal";

const orders = createColumnHelper<typeof plainFeatures, Order>();
const orderColumns = orders.columns([
  orders.accessor("id", { header: "Order" }),
  orders.accessor("customer", { header: "Customer" }),
  orders.accessor("status", { header: "Status" }),
  orders.accessor("payment", { header: "Payment" }),
  orders.accessor((order) => `${order.total} ${order.currency}`, { id: "total", header: "Total" }),
  orders.accessor((order) => order.refunded ?? "No", { id: "refunded", header: "Refunded" }),
]);

const decisions = createColumnHelper<typeof plainFeatures, Decision>();
const decisionColumns = decisions.columns([
  decisions.accessor("id", { header: "No." }),
  decisions.accessor((decision) => summary(decision.proposal), { id: "action", header: "Action" }),
  decisions.accessor((decision) => decision.proposal.proposer, { id: "proposer", header: "Proposed by" }),
  decisions.accessor((decision) => decision.verdict.allowed, {
    id: "verdict",
    header: "Answer",
    cell: ({ getValue }) => (
      <Pill tone={getValue() ? "pass" : "block"}>{getValue() ? "Allowed" : "Blocked"}</Pill>
    ),
  }),
  decisions.accessor((decision) => brokenRules(decision), { id: "rules", header: "Broken rules" }),
  decisions.accessor((decision) => (decision.executed ? "Yes" : "No"), { id: "ran", header: "Ran" }),
]);

export function OrdersTable({ data }: { readonly data: readonly Order[] }) {
  return <DataTable caption="Orders" columns={orderColumns} data={data} empty="No orders yet" />;
}

export function DecisionsTable({ data }: { readonly data: readonly Decision[] }) {
  return (
    <DataTable
      caption="Decisions, newest first"
      columns={decisionColumns}
      data={data}
      empty="No decisions yet. Check an action to see it here."
    />
  );
}

function brokenRules(decision: Decision): string {
  const broken = decision.verdict.rules.filter((rule) => !rule.passed).map((rule) => rule.rule);
  return broken.join(", ") || "None";
}
