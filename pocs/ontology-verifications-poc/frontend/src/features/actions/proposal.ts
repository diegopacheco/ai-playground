import type { Kind, Proposal } from "../../api/types";

export type ProposalForm = {
  readonly kind: Kind;
  readonly proposer: string;
  readonly approver: string;
  readonly order: string;
  readonly amount: string;
  readonly currency: string;
  readonly recipient: string;
  readonly status: string;
  readonly limit: string;
};

export const KINDS: readonly { readonly kind: Kind; readonly label: string }[] = [
  { kind: "refund", label: "Refund an order" },
  { kind: "change_status", label: "Change order status" },
  { kind: "change_limit", label: "Change refund limit" },
];

export const EMPTY_FORM: ProposalForm = {
  kind: "refund",
  proposer: "refund-agent",
  approver: "",
  order: "O-1001",
  amount: "120.00",
  currency: "USD",
  recipient: "ana",
  status: "OrderInTransit",
  limit: "1000.00",
};

export function toProposal(form: ProposalForm): Proposal {
  const signed = { proposer: form.proposer.trim(), approver: form.approver.trim() || null };
  const order = form.order.trim();
  switch (form.kind) {
    case "refund":
      return {
        ...signed,
        kind: form.kind,
        order,
        amount: form.amount.trim(),
        currency: form.currency.trim(),
        recipient: form.recipient.trim(),
      };
    case "change_status":
      return { ...signed, kind: form.kind, order, status: form.status.trim() };
    case "change_limit":
      return { ...signed, kind: form.kind, limit: form.limit.trim() };
    default: {
      const unreachable: never = form.kind;
      return unreachable;
    }
  }
}

export function toForm(proposal: Proposal): ProposalForm {
  const { approver, ...rest } = proposal;
  return { ...EMPTY_FORM, ...rest, approver: approver ?? "" };
}

export function summary(proposal: Proposal): string {
  switch (proposal.kind) {
    case "refund":
      return `Refund ${proposal.amount} ${proposal.currency} on ${proposal.order} to ${proposal.recipient}`;
    case "change_status":
      return `Move ${proposal.order} to ${proposal.status}`;
    case "change_limit":
      return `Set the refund limit to ${proposal.limit}`;
    default: {
      const unreachable: never = proposal;
      return unreachable;
    }
  }
}
