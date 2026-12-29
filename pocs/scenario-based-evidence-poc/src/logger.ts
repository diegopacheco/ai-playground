import { config } from "./config.ts";

type Level = "info" | "warn" | "error";
type Fields = Readonly<Record<string, string | number | boolean | undefined>>;

const correlationId = crypto.randomUUID();

function write(level: Level, event: string, fields: Fields): void {
  console[level](JSON.stringify({ level, event, correlationId, route: window.location.pathname, app: config.appName, ...fields }));
}

export const logger = {
  info: (event: string, fields: Fields = {}) => write("info", event, fields),
  warn: (event: string, fields: Fields = {}) => write("warn", event, fields),
  error: (event: string, fields: Fields = {}) => write("error", event, fields),
};
