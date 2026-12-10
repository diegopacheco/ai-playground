import { config } from "./config";
import { CORRELATION_HEADER, currentCorrelationId, logger } from "./logger";

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

export function detailOf(body: string, status: number): string {
  const fallback = `request failed with ${status}`;
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch {
    return fallback;
  }
  if (typeof parsed !== "object" || parsed === null) return fallback;
  if ("detail" in parsed && typeof parsed.detail === "string" && parsed.detail.trim() !== "") return parsed.detail;
  if ("error" in parsed && typeof parsed.error === "string" && /^[A-Za-z ]{1,40}$/.test(parsed.error.trim())) return `${parsed.error.trim()} (${status})`;
  return fallback;
}

async function request<T>(path: string, parse: (raw: unknown) => T, init?: RequestInit): Promise<T> {
  const res = await fetch(`${config.apiUrl}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      [CORRELATION_HEADER]: currentCorrelationId(),
      ...init?.headers,
    },
  });
  if (!res.ok) {
    const error = new ApiError(res.status, detailOf(await res.text(), res.status));
    logger.warn("api call failed", { path, status: res.status, detail: error.message });
    throw error;
  }
  return parse(await res.json());
}

export const http = {
  get: <T,>(path: string, parse: (raw: unknown) => T) => request(path, parse),
  post: <T,>(path: string, body: unknown, parse: (raw: unknown) => T) =>
    request(path, parse, { method: "POST", body: JSON.stringify(body) }),
  put: <T,>(path: string, body: unknown, parse: (raw: unknown) => T) =>
    request(path, parse, { method: "PUT", body: JSON.stringify(body) }),
};
