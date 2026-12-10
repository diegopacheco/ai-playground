import { config } from "./config";
import { CORRELATION_HEADER, currentCorrelationId, logger } from "./logger";

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

function detailOf(body: string, status: number): string {
  try {
    const parsed: unknown = JSON.parse(body);
    if (typeof parsed === "object" && parsed !== null && "detail" in parsed && typeof parsed.detail === "string") {
      return parsed.detail;
    }
  } catch {
    return body || `request failed with ${status}`;
  }
  return body || `request failed with ${status}`;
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
