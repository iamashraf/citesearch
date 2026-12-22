import { afterEach, describe, expect, test, vi } from "vitest";
import { POST } from "../app/api/ask/route";

function makeRequest(body: unknown) {
  return new Request("http://localhost/api/ask", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

describe("POST /api/ask", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  test("proxies a successful backend response", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ answer: "A", citations: ["x"] }), {
          status: 200,
        }),
      ),
    );

    const res = await POST(makeRequest({ query: "q" }));

    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ answer: "A", citations: ["x"] });
  });

  test("surfaces a backend non-2xx as an error with the same status", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ error: "unavailable", request_id: "r1" }), {
          status: 503,
        }),
      ),
    );

    const res = await POST(makeRequest({ query: "q" }));

    expect(res.status).toBe(503);
    expect((await res.json()).error).toMatch(/not available/i);
  });

  test("returns a 502 error when the backend is unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("fetch failed")));

    const res = await POST(makeRequest({ query: "q" }));

    expect(res.status).toBe(502);
    expect((await res.json()).error).toBeTruthy();
  });

  test("returns a 502 error when the backend's body isn't valid JSON", async () => {
    // e.g. an unhandled exception in FastAPI that falls through to
    // Starlette's default plain-text 500 handler.
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("Internal Server Error", { status: 500 })),
    );

    const res = await POST(makeRequest({ query: "q" }));

    expect(res.status).toBe(502);
    expect((await res.json()).error).toBeTruthy();
  });

  test("names the offending field for a 422 validation error", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ error: "invalid", field: "query", request_id: "r1" }), { status: 422 }),
      ),
    );

    const res = await POST(makeRequest({ query: "q" }));

    expect(res.status).toBe(422);
    expect((await res.json()).error).toContain('"query"');
  });

  test("falls back to the generic message for a code it does not know", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: "brand_new_code" }), { status: 500 })),
    );

    const res = await POST(makeRequest({ query: "q" }));

    expect((await res.json()).error).toBe("Request failed.");
  });
});
