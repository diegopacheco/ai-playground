import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page, request }) => {
  await request.post("/api/reset");
  await page.goto("/");
});

test("a refund runs once and the second try is blocked by name", async ({ page }) => {
  const run = page.getByRole("button", { name: "Check, then run" });
  await run.click();
  await expect(page.getByText("The shop was changed")).toBeVisible();
  await expect(page.getByRole("row", { name: /O-1001 ana .* 120\.00$/ })).toBeVisible();

  await run.click();
  await expect(page.getByText("This order already has a completed refund.")).toBeVisible();
  await expect(page.getByText("Nothing changed", { exact: true })).toBeVisible();
});

test("a made up status passes the type check and fails the ontology", async ({ page }) => {
  await page.getByLabel("Start from a scenario").selectOption("status-invented");
  await page.getByRole("button", { name: "Check only" }).click();

  await expect(page.getByText("Every field has the right type")).toBeVisible();
  await expect(page.getByText("The target status is not a schema.org OrderStatus.")).toBeVisible();
});

test("a malformed amount stops at the type check", async ({ page }) => {
  await page.getByLabel("Amount").fill("a lot");
  await page.getByRole("button", { name: "Check only" }).click();

  await expect(page.getByText("Stopped at the type check")).toBeVisible();
});

test("an agent cannot raise its own limit, and with Dana the limit really changes", async ({ page }) => {
  await page.getByLabel("Start from a scenario").selectOption("limit-self-approved");
  await page.getByRole("button", { name: "Check, then run" }).click();
  await expect(page.getByText("Blocked", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Refunds above 500.00 need a person")).toBeVisible();

  await page.getByLabel("Start from a scenario").selectOption("limit-approved");
  await page.getByRole("button", { name: "Check, then run" }).click();
  await expect(page.getByText("Refunds above 1000.00 need a person")).toBeVisible();
});

test("the ontology page explains a class with its inherited rules", async ({ page }) => {
  await page.getByRole("link", { name: "Ontology" }).click();
  await page.getByRole("button", { name: "schema:TradeAction" }).click();

  await expect(page.getByText("Rules that apply, own and inherited: 1")).toBeVisible();
});

test("every scenario and every lint check passes in the browser", async ({ page }) => {
  await page.getByRole("link", { name: "Scenarios" }).click();
  await page.getByRole("button", { name: "Run all scenarios" }).click();
  await expect(page.getByText("19 of 19 answers match")).toBeVisible({ timeout: 20_000 });

  await page.getByRole("link", { name: "Lint" }).click();
  await expect(page.getByText("8 of 8 checks passed")).toBeVisible();
});

for (const path of ["/", "/ontology", "/scenarios", "/lint"]) {
  test(`${path} fits a phone without sideways page scroll`, async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 2 }).first()).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  });
}
