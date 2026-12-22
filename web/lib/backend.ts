import { readFile } from "node:fs/promises";

import { errorMessage } from "./errors";

const BACKEND_URL = process.env.BACKEND_URL ?? "http://localhost:8000";

// Which backend credential a route needs: "api" reads, asks and lists jobs; "write" ingests and indexes.
// Server-side only: the token file path comes from a plain (non NEXT_PUBLIC_) env var and is read on
// every request, so a rotated token needs no restart and nothing secret reaches the browser.
export type Role = "api" | "write";

const TOKEN_FILE_ENV: Record<Role, string> = { api: "API_TOKEN_FILE", write: "WRITE_TOKEN_FILE" };

async function readToken(role: Role): Promise<string | null> {
  const path = process.env[TOKEN_FILE_ENV[role]];
  if (!path) return null;
  try {
    return (await readFile(path, "utf8")).trim() || null;
  } catch {
    return null;
  }
}

// Shared proxy logic for every /api/* route that forwards to the FastAPI
// backend: it adds the role's bearer token, and a fetch failure or a non-JSON
// backend body (an unhandled exception falls through to a plain-text 500)
// must degrade to a visible JSON error, never an uncaught throw.
export async function proxyToBackend(role: Role, path: string, init: RequestInit): Promise<Response> {
  const token = await readToken(role);
  if (token === null) {
    return Response.json(
      { error: `The ${role.toUpperCase()} token is not configured on the web server.` },
      { status: 503 },
    );
  }
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);

  let backendResponse: Response;
  try {
    backendResponse = await fetch(`${BACKEND_URL}${path}`, { ...init, headers });
  } catch {
    return Response.json(
      { error: "Couldn't reach the citesearch backend." },
      { status: 502 },
    );
  }

  let data: unknown;
  try {
    data = await backendResponse.json();
  } catch {
    return Response.json(
      { error: "The backend returned an unexpected response." },
      { status: 502 },
    );
  }

  if (!backendResponse.ok) {
    return Response.json(
      { error: errorMessage((data ?? {}) as { error?: unknown; field?: unknown }) },
      { status: backendResponse.status },
    );
  }

  return Response.json(data, { status: backendResponse.status });
}
