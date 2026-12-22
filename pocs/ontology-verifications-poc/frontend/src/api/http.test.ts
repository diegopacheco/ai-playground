import { afterEach, expect, test, vi } from "vitest";
import { decodeDecision, decodeShop } from "./decoders";
import { request } from "./http";

afterEach(() => vi.unstubAllGlobals());

function answer(status: number, body: string, type = "application/json"): void {
  vi.stubGlobal("fetch", async () => new Response(body, { status, headers: { "content-type": type } }));
}

test("a rejected request carries the reason the backend gave", async () => {
  answer(400, '{"error":"amount has the wrong format"}');
  await expect(request("POST", "/actions/verify", decodeDecision, {})).rejects.toMatchObject({
    status: 400,
    message: "amount has the wrong format",
  });
});

test("a dead backend tells the user which script to run", async () => {
  answer(502, "", "text/plain");
  await expect(request("GET", "/shop", decodeShop)).rejects.toThrow("./scripts/start-all.sh");
});

test("money sent as a number is refused, because a float can lose a cent", async () => {
  answer(200, '{"orders":[],"refund_limit":500}');
  await expect(request("GET", "/shop", decodeShop)).rejects.toThrow("shop.refund_limit is not a string");
});
