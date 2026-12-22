import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";

// A browser sends a text/plain or form POST to another site's address with no preflight, and the
// /api routes would add their bearer token to it. So a state-changing call must be JSON from our own origin.
// This does not log anyone in: the UI has no login, and any local process can still call these routes.
const STATE_CHANGING = new Set(["POST", "PUT", "PATCH", "DELETE"]);

function fromOwnOrigin(request: NextRequest): boolean {
  // A page cannot change Sec-Fetch-Site, but a browser sends it only to a trustworthy origin (HTTPS or
  // localhost). Over plain HTTP from another address it is absent, and the Origin check below is the gate.
  const site = request.headers.get("sec-fetch-site");
  if (site !== null) return site === "same-origin" || site === "none";
  // A client without it (curl, a server) is fine unless it names another origin.
  const origin = request.headers.get("origin");
  if (origin === null) return true;
  try {
    return new URL(origin).host === request.headers.get("host");
  } catch {
    return false;
  }
}

// Binding to 127.0.0.1 does not stop DNS rebinding: a rebound page reaches this server under its own
// hostname, which is same-origin to itself. Refusing any Host we were not told about stops it, reads included.
function allowedHost(request: NextRequest): boolean {
  const allowed = (process.env.ALLOWED_HOSTS ?? "localhost:3000,127.0.0.1:3000").split(",").map((host) => host.trim().toLowerCase());
  return allowed.includes(request.headers.get("host")?.toLowerCase() ?? "");
}

export function proxy(request: NextRequest) {
  if (!allowedHost(request)) return NextResponse.json({ error: "forbidden" }, { status: 403 });
  if (!STATE_CHANGING.has(request.method)) return NextResponse.next();
  const mediaType = request.headers.get("content-type")?.split(";")[0].trim().toLowerCase();
  if (mediaType === "application/json" && fromOwnOrigin(request)) return NextResponse.next();
  return NextResponse.json({ error: "forbidden" }, { status: 403 });
}

export const config = { matcher: "/api/:path*" };
