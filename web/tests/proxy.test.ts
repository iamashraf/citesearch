import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { POST as ingest } from "../app/api/ingest/route";
import { config, proxy } from "../proxy";

const JSON_TYPE = "application/json";
let fetchMock: ReturnType<typeof vi.fn>;

function call(headers: Record<string, string>, method = "POST", url = "http://localhost:3000/api/ingest") {
  const hasBody = method !== "GET";
  return new NextRequest(url, { method, headers: { Host: "localhost:3000", ...headers }, body: hasBody ? '{"source":"a.md"}' : undefined });
}

// What Next does: the proxy runs first, and the route handler only when the proxy lets the request on.
async function through(request: NextRequest): Promise<Response> {
  const verdict = proxy(request);
  return verdict.headers.has("x-middleware-next") ? ingest(request) : verdict;
}

beforeEach(() => {
  fetchMock = vi.fn().mockImplementation(async () => new Response(JSON.stringify({ job_id: "j1", status: "queued" }), { status: 202 }));
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("proxy: state-changing /api requests", () => {
  test("a cross-site text/plain POST is refused and never forwarded", async () => {
    const res = await through(call({ "Content-Type": "text/plain", Origin: "https://evil.example", "Sec-Fetch-Site": "cross-site" }));

    expect(res.status).toBe(403);
    expect(await res.json()).toEqual({ error: "forbidden" });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("a same-origin JSON POST is forwarded with the bearer token", async () => {
    const res = await through(call({ "Content-Type": JSON_TYPE, Origin: "http://localhost:3000", "Sec-Fetch-Site": "same-origin" }));

    expect(res.status).toBe(202);
    expect(new Headers(fetchMock.mock.calls[0][1].headers).get("Authorization")).toBe("Bearer test-write-token");
  });

  test("a rejection never carries a token", async () => {
    const res = await through(call({ "Content-Type": "text/plain", "Sec-Fetch-Site": "cross-site" }));

    const text = JSON.stringify(await res.json()) + [...res.headers.values()].join();
    expect(text).not.toContain("test-write-token");
    expect(text).not.toContain("test-api-token");
  });

  test.each([
    ["cross-site", "cross-site"],
    ["same-site (a sibling subdomain)", "same-site"],
    ["an unknown value", "bogus"],
  ])("JSON from %s is refused", async (_name, site) => {
    const res = await through(call({ "Content-Type": JSON_TYPE, "Sec-Fetch-Site": site }));

    expect(res.status).toBe(403);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test.each(["same-origin", "none"])("Sec-Fetch-Site %s is let through", async (site) => {
    expect((await through(call({ "Content-Type": JSON_TYPE, "Sec-Fetch-Site": site }))).status).toBe(202);
  });

  test.each([
    ["text/plain"],
    ["application/x-www-form-urlencoded"],
    ["multipart/form-data; boundary=x"],
    ["application/jsonx"],
  ])("a same-origin %s body is refused", async (type) => {
    const res = await through(call({ "Content-Type": type, "Sec-Fetch-Site": "same-origin" }));

    expect(res.status).toBe(403);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("a request with no Content-Type is refused", async () => {
    const request = new NextRequest("http://localhost:3000/api/ingest", { method: "POST", headers: { Host: "localhost:3000", "Sec-Fetch-Site": "same-origin" } });

    expect((await through(request)).status).toBe(403);
  });

  test("a charset and any case on the JSON type are fine", async () => {
    expect((await through(call({ "Content-Type": "Application/JSON; charset=utf-8", "Sec-Fetch-Site": "same-origin" }))).status).toBe(202);
  });

  describe("a client that sends no Sec-Fetch-Site", () => {
    test("with no Origin is let through (curl, a server)", async () => {
      expect((await through(call({ "Content-Type": JSON_TYPE }))).status).toBe(202);
    });

    test("with an Origin that matches Host is let through", async () => {
      expect((await through(call({ "Content-Type": JSON_TYPE, Origin: "http://localhost:3000" }))).status).toBe(202);
    });

    test.each(["https://evil.example", "http://localhost:3001", "null", "not a url"])("with Origin %s is refused", async (origin) => {
      const res = await through(call({ "Content-Type": JSON_TYPE, Origin: origin }));

      expect(res.status).toBe(403);
      expect(fetchMock).not.toHaveBeenCalled();
    });
  });

  describe("the Host allowlist (DNS rebinding)", () => {
    afterEach(() => {
      vi.unstubAllEnvs();
    });

    test("a rebound page is refused: an evil Host with a matching Origin and same-origin headers", async () => {
      const res = await through(call({ Host: "evil.example:3000", "Content-Type": JSON_TYPE, Origin: "http://evil.example:3000", "Sec-Fetch-Site": "same-origin" }));

      expect(res.status).toBe(403);
      expect(await res.json()).toEqual({ error: "forbidden" });
      expect(fetchMock).not.toHaveBeenCalled();
    });

    test("a read is refused too, since a rebound page could read the answers", () => {
      const verdict = proxy(call({ Host: "evil.example:3000" }, "GET", "http://evil.example:3000/api/jobs"));

      expect(verdict.status).toBe(403);
    });

    test("a request with no Host is refused", () => {
      const request = new NextRequest("http://localhost:3000/api/jobs");
      request.headers.delete("host");

      expect(proxy(request).status).toBe(403);
    });

    test.each(["localhost:3000", "127.0.0.1:3000", "LOCALHOST:3000"])("the default allows %s", (host) => {
      expect(proxy(call({ Host: host }, "GET", "http://localhost:3000/api/jobs")).status).toBe(200);
    });

    test("the default refuses localhost on another port", () => {
      expect(proxy(call({ Host: "localhost:3001" }, "GET")).status).toBe(403);
    });

    test("ALLOWED_HOSTS replaces the default, and ignores spaces around each entry", () => {
      vi.stubEnv("ALLOWED_HOSTS", "docs.lan:8080, localhost:4000");

      expect(proxy(call({ Host: "docs.lan:8080" }, "GET")).status).toBe(200);
      expect(proxy(call({ Host: "localhost:4000" }, "GET")).status).toBe(200);
      expect(proxy(call({ Host: "localhost:3000" }, "GET")).status).toBe(403);
    });
  });

  test.each(["PUT", "PATCH", "DELETE"])("%s is guarded like POST", (method) => {
    expect(proxy(call({ "Content-Type": "text/plain", "Sec-Fetch-Site": "cross-site" }, method)).status).toBe(403);
  });

  test("a GET is not touched", () => {
    const verdict = proxy(call({ "Sec-Fetch-Site": "cross-site" }, "GET", "http://localhost:3000/api/jobs"));

    expect(verdict.headers.has("x-middleware-next")).toBe(true);
  });

  test("it runs on every /api route", () => {
    expect(config.matcher).toBe("/api/:path*");
  });
});
