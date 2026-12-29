import { test } from "@playwright/test";
import { scenarios } from "../scenarios/index.ts";

for (const scenario of scenarios) {
  test.describe(scenario.id, () => {
    test.use({
      ...(scenario.viewport && { viewport: scenario.viewport }),
      ...(scenario.timezoneId && { timezoneId: scenario.timezoneId }),
      ...(scenario.permissions && { permissions: [...scenario.permissions] }),
    });

    test(scenario.title, async ({ page }) => {
      await page.goto("/");
      await scenario.run(page);
    });
  });
}
