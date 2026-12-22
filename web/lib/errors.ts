// The backend's error body is {"error": <code>, "field"?}. This map is the only place a code becomes
// text for the user; a code it does not know reads as the generic message.
const MESSAGES: Record<string, string> = {
  unauthorized: "The backend rejected this app's token. Check the API and WRITE token files.",
  unavailable: "The citesearch backend is not available, or its token is not configured.",
  model_unavailable: "The language model is not available. The server log says why: a missing or rejected credential, a rate limit or an unreachable provider.",
  internal: "The citesearch backend hit an unexpected error. The server log has the details.",
  unsupported_media_type: "The request body must be JSON.",
  forbidden: "The web server refused this request. Reload the page and try again.",
  queue_unavailable: "The ingestion queue is not available. Try again in a moment.",
  overloaded: "The backend is busy. Try again in a moment.",
  path_not_allowed: "That path is outside the folders citesearch may read.",
  url_not_allowed: "That URL is not allowed.",
  unsupported_type: "That file type is not supported.",
  not_found: "Not found.",
  method_not_allowed: "That request is not supported.",
};

export const GENERIC_ERROR = "Request failed.";

// For a page: an error that is still a raw code (the web server's proxy answers one) becomes its message; text from errorMessage passes through.
export function shownError(error: unknown, fallback: string): string {
  if (typeof error !== "string") return fallback;
  return Object.hasOwn(MESSAGES, error) ? MESSAGES[error] : error;
}

export function errorMessage(body: { error?: unknown; field?: unknown }): string {
  const { error, field } = body;
  if (error === "invalid") {
    return typeof field === "string" ? `The request is not valid: check "${field}".` : "The request is not valid.";
  }
  return typeof error === "string" && Object.hasOwn(MESSAGES, error) ? MESSAGES[error] : GENERIC_ERROR;
}
