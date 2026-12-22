from citesearch.answer import answer
from citesearch.config import get_settings
from citesearch.router import Turn


def call_api(prompt, options, context):
    """promptfoo entrypoint: runs one question through the real answer pipeline, uncached."""
    history = [Turn(**t) for t in (context.get("vars") or {}).get("history") or []] or None
    try:
        result = answer(prompt, get_settings(), history=history, use_cache=False)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "output": result.text,
        "metadata": {"kind": result.kind, "citations": result.citations, "context": result.context, "degraded": result.degraded},
    }
