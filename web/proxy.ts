import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";

// A browser sends a text/plain or form POST to another site's address with no preflight, and the
// /api routes would add their bearer token to it. So a state-changing call must be JSON from our own origin.
// This does not log anyone in: the UI has no login, and any local process can still call these routes.
const STATE_CHANGING = new Set(["POST", "PUT", "PATCH", "DELETE"]);

function fromOwnOrigin(request: NextRequest): boolean {
  // Browsers always send Sec-Fetch-Site, and a page cannot change it.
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

export function proxy(request: NextRequest) {
  if (!STATE_CHANGING.has(request.method)) return NextResponse.next();
  const mediaType = request.headers.get("content-type")?.split(";")[0].trim().toLowerCase();
  if (mediaType === "application/json" && fromOwnOrigin(request)) return NextResponse.next();
  return NextResponse.json({ error: "forbidden" }, { status: 403 });
}

export const config = { matcher: "/api/:path*" };
