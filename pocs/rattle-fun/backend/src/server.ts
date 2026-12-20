import { config } from "./config";
import { logger } from "./logger";
import { runProofs } from "./proofs";
import { rattleSources, rattleStatus } from "./rattle";
import { InputError, parseSimInput, simulate } from "./simulate";
import { runVariants } from "./variants";

const CORRELATION_HEADER = "X-Correlation-Id";

function json(body: unknown, status: number, correlationId: string): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Headers": `Content-Type, ${CORRELATION_HEADER}`,
      [CORRELATION_HEADER]: correlationId,
    },
  });
}

async function modelSources(): Promise<Readonly<Record<string, string>>> {
  const files = ["Elevator.antt", "Guarantees.antt"];
  const texts = await Promise.all(files.map((f) => Bun.file(`${config.proofDir}/src/${f}`).text()));
  return Object.fromEntries(files.map((f, i) => [f, texts[i] ?? ""]));
}

async function route(req: Request, path: string): Promise<unknown> {
  if (req.method === "GET" && path === "/api/health") return { ok: true };
  if (req.method === "GET" && path === "/api/proofs") return runProofs();
  if (req.method === "GET" && path === "/api/variants") return runVariants();
  if (req.method === "GET" && path === "/api/sources") return { antt: await modelSources(), rattle: await rattleSources() };
  if (req.method === "GET" && path === "/api/rattle") return rattleStatus();
  if (req.method === "POST" && path === "/api/simulate") return simulate(parseSimInput(await req.json()));
  return null;
}

export function startServer(port: number) {
  return Bun.serve({
    port,
    async fetch(req) {
      const correlationId = req.headers.get(CORRELATION_HEADER) ?? crypto.randomUUID();
      const path = new URL(req.url).pathname;
      if (req.method === "OPTIONS") return json({}, 204, correlationId);
      const started = performance.now();
      try {
        const body = await route(req, path);
        const status = body === null ? 404 : 200;
        logger.info("request", { correlationId, path, method: req.method, status, ms: Math.round(performance.now() - started) });
        return json(body ?? { error: "not found" }, status, correlationId);
      } catch (e) {
        const message = e instanceof Error ? e.message : String(e);
        const status = e instanceof InputError || e instanceof SyntaxError ? 400 : 500;
        logger.error("request failed", { correlationId, path, method: req.method, status, message });
        return json({ error: message }, status, correlationId);
      }
    },
  });
}

if (import.meta.main) {
  const server = startServer(config.port);
  logger.info("listening", { url: `http://localhost:${server.port}` });
}
