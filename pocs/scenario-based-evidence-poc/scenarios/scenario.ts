import type { Page } from "@playwright/test";

export type Scenario = {
  readonly id: string;
  readonly title: string;
  readonly steps: string;
  readonly focus?: string;
  readonly viewport?: { readonly width: number; readonly height: number };
  readonly timezoneId?: string;
  readonly permissions?: readonly string[];
  readonly fullSpeed?: boolean;
  readonly run: (page: Page) => Promise<void>;
};
