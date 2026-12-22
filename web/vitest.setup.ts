import { cleanup } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, afterEach } from "vitest";

// The proxy routes refuse to call the backend without a token file; give every test one.
const tokenDir = mkdtempSync(join(tmpdir(), "citesearch-web-tokens-"));
writeFileSync(join(tokenDir, "api"), "test-api-token");
writeFileSync(join(tokenDir, "write"), "test-write-token");
process.env.API_TOKEN_FILE = join(tokenDir, "api");
process.env.WRITE_TOKEN_FILE = join(tokenDir, "write");

afterEach(() => {
  cleanup();
});

afterAll(() => {
  rmSync(tokenDir, { recursive: true, force: true });
});

// jsdom doesn't implement scrollIntoView at all -- stub it globally so
// components that call it don't crash; individual tests spy on it to
// assert it was called.
Element.prototype.scrollIntoView = Element.prototype.scrollIntoView ?? (() => {});
