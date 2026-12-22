import { expect, test } from "vitest";
import { aRefund } from "../../test/builders";
import { EMPTY_FORM, summary, toForm, toProposal } from "./proposal";

test("a blank approver is sent as nobody, so an empty box never counts as approval", () => {
  expect(toProposal({ ...EMPTY_FORM, approver: "  " }).approver).toBeNull();
});

test("a scenario survives the trip through the form unchanged", () => {
  expect(toProposal(toForm(aRefund))).toEqual(aRefund);
});

test("only the fields of the chosen action are sent", () => {
  expect(toProposal({ ...EMPTY_FORM, kind: "change_limit", proposer: "planner-agent" })).toEqual({
    kind: "change_limit",
    proposer: "planner-agent",
    approver: null,
    limit: "1000.00",
  });
});

test("each action reads as a sentence in the log", () => {
  expect(summary(aRefund)).toBe("Refund 80.00 USD on O-1002 to bruno");
  expect(summary({ kind: "change_status", proposer: "a", approver: null, order: "O-1", status: "OrderReturned" })).toBe(
    "Move O-1 to OrderReturned",
  );
  expect(summary({ kind: "change_limit", proposer: "a", approver: null, limit: "5.00" })).toBe(
    "Set the refund limit to 5.00",
  );
});
