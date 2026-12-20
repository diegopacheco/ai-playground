import { config } from "./config";
import { CORRELATION_HEADER, currentCorrelationId, logger } from "./logger";

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

function errorText(body: string): string {
  try {
    const raw: unknown = JSON.parse(body);
    if (typeof raw === "object" && raw !== null && "error" in raw && typeof raw.error === "string") return raw.error;
  } catch {
    return body;
  }
  return body;
}

async function request<T>(path: string, parse: (raw: unknown) => T, init?: RequestInit): Promise<T> {
  const res = await fetch(`${config.apiBase}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", [CORRELATION_HEADER]: currentCorrelationId(), ...init?.headers },
  });
  if (!res.ok) {
    const message = errorText(await res.text());
    logger.error("api call failed", { path, status: res.status, message });
    throw new ApiError(res.status, message);
  }
  return parse(await res.json());
}

export const http = {
  get: <T>(path: string, parse: (raw: unknown) => T) => request(path, parse),
  post: <T>(path: string, body: unknown, parse: (raw: unknown) => T) => request(path, parse, { method: "POST", body: JSON.stringify(body) }),
};
