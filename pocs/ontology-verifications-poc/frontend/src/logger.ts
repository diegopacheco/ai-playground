import { config } from "./config";

export const correlationId = crypto.randomUUID();

export function logError(message: string, detail: string): void {
  console.error(
    JSON.stringify({ app: config.appName, correlationId, route: window.location.pathname, message, detail }),
  );
}
