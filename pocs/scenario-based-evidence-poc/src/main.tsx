import { MutationCache, QueryCache, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createRouter, RouterProvider } from "@tanstack/react-router";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { syncTabs } from "./features/notes/hooks.ts";
import { logger } from "./logger.ts";
import { routeTree } from "./routeTree.gen.ts";
import "./styles.css";

const logFailure = (event: string) => (error: Error) => logger.error(event, { message: error.message });

const queryClient = new QueryClient({
  queryCache: new QueryCache({ onError: logFailure("read failed") }),
  mutationCache: new MutationCache({ onError: logFailure("write failed") }),
  defaultOptions: { queries: { networkMode: "always" }, mutations: { networkMode: "always" } },
});

syncTabs(queryClient);

const router = createRouter({ routeTree });

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}

const root = document.getElementById("root");
if (!root) throw new Error("root element is missing");

createRoot(root).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
);
