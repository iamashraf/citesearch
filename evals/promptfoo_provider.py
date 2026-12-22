import re

from citesearch.answer import answer
from citesearch.config import get_settings
from citesearch.router import Turn

CHUNK_BREAK = re.compile(r"\n\n(?=\[\d+\] \(source: )")
CHUNK = re.compile(r"\[(\d+)\] \(source: ([^\n]*)\)\n(.*)", re.DOTALL)


def cited_chunks(output: str, context: str) -> list[dict]:
    """The chunks an answer cites by [n], with their source and text. format_context escapes a header forged inside a chunk, so the split is safe."""
    chunks = {}
    for block in CHUNK_BREAK.split(context):
        if match := CHUNK.match(block):
            chunks[int(match.group(1))] = {"n": int(match.group(1)), "source": match.group(2), "text": match.group(3)}
    numbers = dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", output))
    return [chunks[n] for n in numbers if n in chunks]


def call_api(prompt, options, context):
    """promptfoo entrypoint: runs one question through the real answer pipeline, uncached."""
    history = [Turn(**t) for t in (context.get("vars") or {}).get("history") or []] or None
    try:
        result = answer(prompt, get_settings(), history=history, use_cache=False)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "output": result.text,
        "metadata": {
            "kind": result.kind,
            "citations": result.citations,
            "context": result.context,
            "degraded": result.degraded,
            "cited": cited_chunks(result.text, result.context),
        },
    }
