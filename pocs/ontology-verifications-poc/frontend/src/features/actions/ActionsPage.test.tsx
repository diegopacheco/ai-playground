import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test } from "vitest";
import { ApiError } from "../../api/http";
import type { Proposal } from "../../api/types";
import { aDecision, aRefund, breaking, fakeApi, passing, renderWith } from "../../test/builders";
import { ActionsPage } from "./ActionsPage";

const scenario = { id: "refund-twice", title: "Refund the same order twice", proposal: aRefund, violates: ["refund-once"] };

test("picking a scenario and checking it sends that exact proposal without running it", async () => {
  const user = userEvent.setup();
  const verified: Proposal[] = [];
  const executed: Proposal[] = [];
  const api = fakeApi({
    scenarios: async () => [scenario],
    verify: async (proposal) => {
      verified.push(proposal);
      return aDecision([passing]);
    },
    execute: async (proposal) => {
      executed.push(proposal);
      return aDecision([passing], true);
    },
  });
  renderWith(<ActionsPage />, api);

  await screen.findByRole("option", { name: scenario.title });
  await user.selectOptions(screen.getByLabelText("Start from a scenario"), "refund-twice");
  await user.click(screen.getByRole("button", { name: "Check only" }));

  expect(await screen.findByText("Check only, nothing changed")).toBeInTheDocument();
  expect(verified).toEqual([aRefund]);
  expect(executed).toEqual([]);
});

test("a blocked action shows the broken rule first and says nothing changed", async () => {
  const user = userEvent.setup();
  renderWith(<ActionsPage />, fakeApi({ execute: async () => aDecision([passing, breaking]) }));

  await user.click(screen.getByRole("button", { name: "Check, then run" }));

  expect(await screen.findByText("Blocked")).toBeInTheDocument();
  expect(screen.getByText("Nothing changed")).toBeInTheDocument();
  expect(screen.getByText("1 of 2 rules passed")).toBeInTheDocument();
  expect(screen.getAllByText(/^rule:/)[0]).toHaveTextContent("rule:refund-once on data:refund-O-1002");
});

test("a type error stops before the ontology, so the two failures are never confused", async () => {
  const user = userEvent.setup();
  const verify = async () => {
    throw new ApiError(400, "amount has the wrong format");
  };
  renderWith(<ActionsPage />, fakeApi({ verify }));

  await user.click(screen.getByRole("button", { name: "Check only" }));

  expect(await screen.findByText("Stopped at the type check")).toBeInTheDocument();
  expect(screen.getByText("amount has the wrong format")).toBeInTheDocument();
  expect(screen.getByText("Not reached")).toBeInTheDocument();
});

test("a failed orders call offers a retry so the page is not stuck", async () => {
  const shop = async () => {
    throw new ApiError(502, "The backend did not answer");
  };
  renderWith(<ActionsPage />, fakeApi({ shop }));

  expect(await screen.findByRole("button", { name: "Try again" })).toBeInTheDocument();
});

test("the decision log and the orders tell what was blocked and what was refunded", async () => {
  const order = {
    id: "O-1002",
    customer: "bruno",
    status: "OrderDelivered",
    payment: "PaymentComplete",
    total: "80.00",
    currency: "USD",
    refunded: "80.00",
  };
  const api = fakeApi({
    decisions: async () => [aDecision([breaking]), { ...aDecision([passing], true), id: 2 }],
    shop: async () => ({ orders: [order, { ...order, id: "O-1001", refunded: null }], refundLimit: "500.00" }),
  });
  renderWith(<ActionsPage />, api);

  expect(await screen.findByRole("row", { name: /Refund 80.00 USD .* Blocked refund-once No$/ })).toBeInTheDocument();
  expect(screen.getByRole("row", { name: /Allowed None Yes$/ })).toBeInTheDocument();
  expect(screen.getByRole("row", { name: /^O-1001 .* No$/ })).toBeInTheDocument();
});

test("resetting the shop clears the last answer", async () => {
  const user = userEvent.setup();
  renderWith(<ActionsPage />);
  await user.click(screen.getByRole("button", { name: "Check only" }));
  await screen.findByText("Allowed");

  await user.click(screen.getByRole("button", { name: "Reset the shop" }));

  expect(await screen.findByText(/No action checked yet/)).toBeInTheDocument();
});

test("a scenario with another action type fills the whole form, not only the fields in view", async () => {
  const user = userEvent.setup();
  const sent: Proposal[] = [];
  const proposal: Proposal = {
    kind: "change_status",
    proposer: "fulfilment-agent",
    approver: null,
    order: "O-1004",
    status: "probably shipped",
  };
  const verify = async (item: Proposal) => {
    sent.push(item);
    return aDecision([passing]);
  };
  const scenarios = async () => [{ id: "invented", title: "Invented", proposal, violates: ["known-status"] }];
  renderWith(<ActionsPage />, fakeApi({ scenarios, verify }));

  await screen.findByRole("option", { name: "Invented" });
  await user.selectOptions(screen.getByLabelText("Start from a scenario"), "invented");
  await user.click(screen.getByRole("button", { name: "Check only" }));
  await screen.findByText("Allowed");

  expect(sent).toEqual([proposal]);
});
