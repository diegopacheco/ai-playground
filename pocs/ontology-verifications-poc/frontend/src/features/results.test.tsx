import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test } from "vitest";
import { aClass, aDecision, aRefund, aRule, breaking, fakeApi, renderWith } from "../test/builders";
import { LintPage } from "./lint/LintPage";
import { OntologyView } from "./ontology/OntologyPage";
import { ScenariosPage } from "./scenarios/ScenariosPage";

test("a lint check that looked at nothing is shown as failed", async () => {
  const empty = { check: "rules-complete", description: "Every rule is complete", checked: 0, problems: [] };
  renderWith(<LintPage />, fakeApi({ lint: async () => [empty] }));

  expect(await screen.findByText("Fail")).toBeInTheDocument();
  expect(screen.getByText("0 of 1 checks passed")).toBeInTheDocument();
});

test("a lint problem names the term to fix", async () => {
  const problems = [{ subject: "schema:ordrStatus", message: "is used but no vocabulary defines it" }];
  const lint = async () => [{ check: "terms-exist", description: "Terms exist", checked: 55, problems }];
  renderWith(<LintPage />, fakeApi({ lint }));

  expect(await screen.findByText("schema:ordrStatus")).toBeInTheDocument();
});

test("a scenario with the wrong answer is a mismatch and lowers the count", async () => {
  const user = userEvent.setup();
  const scenario = { id: "x", title: "Refund twice", proposal: aRefund, violates: [] };
  const result = { scenario, verdict: aDecision([breaking]).verdict, asExpected: false };
  renderWith(<ScenariosPage />, fakeApi({ runScenarios: async () => [result] }));

  await user.click(screen.getByRole("button", { name: "Run all scenarios" }));

  expect(await screen.findByText("Mismatch")).toBeInTheDocument();
  expect(screen.getByText("0 of 1 answers match")).toBeInTheDocument();
  expect(screen.getByText("Blocked by refund-once")).toBeInTheDocument();
});

test("choosing a class with the keyboard shows the rules it inherits", async () => {
  const user = userEvent.setup();
  const classes = [aClass("schema:TradeAction"), aClass("shop:RefundAction", ["schema:TradeAction"])];
  const rules = [aRule("positive-price", "schema:TradeAction"), aRule("refund-once", "shop:RefundAction")];
  renderWith(
    <OntologyView ontology={{ sources: [], classes, properties: [], transitions: [], rules }} />,
  );
  expect(screen.getByText("Rules that apply, own and inherited: 2")).toBeInTheDocument();

  screen.getByRole("button", { name: "schema:TradeAction" }).focus();
  await user.keyboard("{Enter}");

  expect(screen.getByText("Rules that apply, own and inherited: 1")).toBeInTheDocument();
});
