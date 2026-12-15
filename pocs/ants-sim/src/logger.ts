type Level = "info" | "warn" | "error";
type Fields = Readonly<Record<string, string | number | boolean | undefined>>;

const APP = "ants-sim";
const session = Math.random().toString(36).slice(2, 10);

function write(level: Level, event: string, fields: Fields): void {
  const entry = { level, event, session, app: APP, route: window.location.pathname, ...fields };
  console[level](JSON.stringify(entry));
}

export const logger = {
  info: (event: string, fields: Fields = {}) => write("info", event, fields),
  warn: (event: string, fields: Fields = {}) => write("warn", event, fields),
  error: (event: string, fields: Fields = {}) => write("error", event, fields),
};
