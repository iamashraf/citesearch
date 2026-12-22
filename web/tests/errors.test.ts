import { describe, expect, test } from "vitest";

import { errorMessage, GENERIC_ERROR, shownError } from "../lib/errors";

describe("shownError", () => {
  test("turns a raw code, such as the proxy's, into its message", () => {
    expect(shownError("forbidden", "x")).toBe(errorMessage({ error: "forbidden" }));
  });

  test("leaves text that is already a message alone, and falls back when there is none", () => {
    expect(shownError("job store down", "x")).toBe("job store down");
    expect(shownError(undefined, "Job lookup failed.")).toBe("Job lookup failed.");
  });
});

describe("errorMessage", () => {
  test("maps each known code to its own message", () => {
    for (const code of ["unauthorized", "unavailable", "model_unavailable", "internal", "unsupported_media_type", "forbidden", "queue_unavailable", "overloaded", "path_not_allowed", "url_not_allowed", "unsupported_type", "not_found", "method_not_allowed"]) {
      const message = errorMessage({ error: code });
      expect(message).not.toBe(GENERIC_ERROR);
      expect(message).not.toContain(code);
    }
  });

  test("names the field for an invalid request", () => {
    expect(errorMessage({ error: "invalid", field: "query" })).toContain('"query"');
    expect(errorMessage({ error: "invalid" })).toBe("The request is not valid.");
  });

  test("an unknown or malformed code reads as the generic message", () => {
    expect(errorMessage({ error: "brand_new_code" })).toBe(GENERIC_ERROR);
    expect(errorMessage({ error: "toString" })).toBe(GENERIC_ERROR);
    expect(errorMessage({ error: 7 })).toBe(GENERIC_ERROR);
    expect(errorMessage({})).toBe(GENERIC_ERROR);
  });
});
