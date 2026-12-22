import { config } from "../config";
import { correlationId, logError } from "../logger";
import { Reader } from "./reader";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export async function request<T>(
  method: "GET" | "POST",
  path: string,
  decode: (raw: unknown) => T,
  body?: unknown,
): Promise<T> {
  const response = await fetch(`${config.apiBase}${path}`, {
    method,
    headers: { "Content-Type": "application/json", "X-Correlation-Id": correlationId },
    body: body === undefined ? null : JSON.stringify(body),
  });
  if (!response.ok) throw await toError(response, path);
  return decode(await response.json());
}

async function toError(response: Response, path: string): Promise<ApiError> {
  const isJson = response.headers.get("content-type")?.includes("json") ?? false;
  const message = isJson
    ? new Reader(await response.json(), path).string("error")
    : `The backend did not answer (${response.status}). Run ./scripts/start-all.sh and try again.`;
  logError("request failed", `${response.status} ${path} ${message}`);
  return new ApiError(response.status, message);
}
