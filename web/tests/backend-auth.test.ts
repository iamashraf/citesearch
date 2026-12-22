import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { POST as ask } from "../app/api/ask/route";
import { POST as index } from "../app/api/index/route";
import { POST as ingest } from "../app/api/ingest/route";
import { GET as jobs } from "../app/api/jobs/route";
import { GET as job } from "../app/api/jobs/[id]/route";

const API_TOKEN = "api-secret-token";
const WRITE_TOKEN = "write-secret-token";

let dir: string;
let fetchMock: ReturnType<typeof vi.fn>;

function backendReplies(status: number, body: unknown) {
  fetchMock = vi.fn().mockImplementation(async () => new Response(JSON.stringify(body), { status }));
  vi.stubGlobal("fetch", fetchMock);
}

function sentAuthorization(): string | null {
  return new Headers(fetchMock.mock.calls[0][1].headers).get("Authorization");
}

const post = (body: unknown = {}) => new Request("http://localhost/api/x", { method: "POST", body: JSON.stringify(body) });

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "tokens-"));
  writeFileSync(join(dir, "api"), API_TOKEN + "\n");
  writeFileSync(join(dir, "write"), WRITE_TOKEN + "\n");
  vi.stubEnv("API_TOKEN_FILE", join(dir, "api"));
  vi.stubEnv("WRITE_TOKEN_FILE", join(dir, "write"));
  backendReplies(200, {});
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  rmSync(dir, { recursive: true });
});

describe("the bearer token the proxy adds", () => {
  test("ask and the job routes use the API token", async () => {
    await ask(post({ query: "q" }));
    expect(sentAuthorization()).toBe(`Bearer ${API_TOKEN}`);

    await jobs(new Request("http://localhost/api/jobs"));
    expect(new Headers(fetchMock.mock.calls[1][1].headers).get("Authorization")).toBe(`Bearer ${API_TOKEN}`);

    await job(new Request("http://localhost/api/jobs/1"), { params: Promise.resolve({ id: "1" }) });
    expect(new Headers(fetchMock.mock.calls[2][1].headers).get("Authorization")).toBe(`Bearer ${API_TOKEN}`);
  });

  test("ingest and index use the WRITE token", async () => {
    await ingest(post({ source: "a.pdf" }));
    expect(sentAuthorization()).toBe(`Bearer ${WRITE_TOKEN}`);

    await index();
    expect(new Headers(fetchMock.mock.calls[1][1].headers).get("Authorization")).toBe(`Bearer ${WRITE_TOKEN}`);
  });

  test("the content type the route set is kept", async () => {
    await ask(post({ query: "q" }));
    expect(new Headers(fetchMock.mock.calls[0][1].headers).get("Content-Type")).toBe("application/json");
  });

  test("the file is read on every request, so a rotated token needs no restart", async () => {
    await ask(post({ query: "q" }));
    writeFileSync(join(dir, "api"), "rotated\n");
    await ask(post({ query: "q" }));

    expect(new Headers(fetchMock.mock.calls[1][1].headers).get("Authorization")).toBe("Bearer rotated");
  });
});

describe("a token that is not configured", () => {
  test.each([
    ["the env var is unset", () => vi.stubEnv("API_TOKEN_FILE", "")],
    ["the file is missing", () => vi.stubEnv("API_TOKEN_FILE", join(dir, "nope"))],
    ["the file is blank", () => writeFileSync(join(dir, "api"), " \n")],
  ])("is a 503 with a friendly message when %s, and the backend is never called", async (_name, breakIt) => {
    breakIt();

    const res = await ask(post({ query: "q" }));

    expect(res.status).toBe(503);
    expect((await res.json()).error).toMatch(/not configured/i);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("only the missing role is affected", async () => {
    vi.stubEnv("WRITE_TOKEN_FILE", "");

    expect((await ingest(post({ source: "a" }))).status).toBe(503);
    expect((await ask(post({ query: "q" }))).status).toBe(200);
  });
});

describe("the backend's own refusals", () => {
  test("a 401 reads as a credentials problem and never carries a token", async () => {
    backendReplies(401, { error: "unauthorized", request_id: "r1" });

    const res = await ask(post({ query: "q" }));
    const text = await res.text();

    expect(res.status).toBe(401);
    expect(JSON.parse(text).error).toMatch(/token/i);
    expect(text).not.toContain(API_TOKEN);
  });

  test("a 503 reads as unavailable", async () => {
    backendReplies(503, { error: "unavailable" });

    const res = await ask(post({ query: "q" }));

    expect(res.status).toBe(503);
    expect((await res.json()).error).toMatch(/not available/i);
  });

  test("a body with no error code reads as the generic message", async () => {
    backendReplies(404, { detail: "Job not found" });

    expect((await (await ask(post({ query: "q" }))).json()).error).toBe("Request failed.");
  });
});
