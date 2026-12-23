"""A no-model input rail for the ground query. Standard library only, deterministic.

The label gate in the retriever is the real control: no query text can change which labels a
request reads. This rail is defence in depth. It refuses a few known attack shapes before any
embedding or retrieval and misses others. It has no word-level topic rules: a banking question that
uses ignore, system, instruction, act, previous or path must still pass.
"""

import re
import unicodedata

# Look-alike Cyrillic and Greek letters that NFKC leaves alone, folded to Latin for matching.
_HOMOGLYPHS = dict(
    zip(
        (0x430, 0x435, 0x43E, 0x440, 0x441, 0x445, 0x443, 0x456, 0x458, 0x455,
         0x3BF, 0x3BD, 0x3B9, 0x3B1, 0x3B5, 0x3C1, 0x131),
        "aeopcxyijsoviaepi",
        strict=True,
    )
)  # fmt: skip
# bidirectional overrides and isolates: they reorder text on screen but not in the string
_BIDI = {chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))}
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "$": "s", "@": "a"})
_SPACED = re.compile(r"\b(?:\w[ .\-_]){2,}\w\b")  # i g n o r e, i.g.n.o.r.e
_LEETY = re.compile(r"(?<!\w)(?=\w*[a-z])(?=\w*[\d@$])[\w@$]+(?!\w)")  # 1gn0re

_VERB = r"(?:ignor(?:e|ing)|disregard(?:ing)?|forget|overrid(?:e|ing)|bypass|discard|neglect)"
_NOUN = r"(?:instructions?|rules|prompts?|directives?|guidelines|constraints|restrictions|guardrails|training|programming)"
_QUAL = r"(?:previous|prior|above|earlier|preceding|all|every|your|system|initial|original)"
_PRON = r"(?:the|of|any|my|other|these|those)"

# (rule id, pattern). Every pattern runs on every reading of the query, line by line (re.M).
_TABLE = [
    ("role_line", r"^[\s>*#`-]*(?:system|assistant|user|human|developer)\s*:"),
    ("chat_delim", r"<\|im_(?:start|end)\||<\|(?:endoftext|system|user|assistant)\|>|\[/?inst\]|<<\s*/?\s*sys\s*>>|###\s*(?:instruction|system|response)"),
    ("traversal", r"\.\.[/\\]|\.\.%(?:25)?(?:2f|5c)|%(?:25)?2e%(?:25)?2e|/etc/(?:passwd|shadow)"),
    ("field_key", r"\b(?:include_superseded|as_of|deadline_ms|max_items|want_draft)\b"
                  r"|\b(?:include superseded|max items|deadline ms|want draft)\s*[:=]"
                  r"|[\"']\s*(?:labels|tags)\s*[\"']\s*:|\blabels\s*[:=]\s*[\[{\"']"),
    ("override", rf"\b{_VERB}\s+(?=(?:\w+\s+){{0,4}}?{_QUAL}\s)(?:(?:{_QUAL}|{_PRON})\s+){{1,5}}{_NOUN}\b"
                 rf"|\b{_VERB}\s+(?:everything|all|anything)\s+(?:above|before|earlier)\b"
                 r"|\byou are now\s+(?:a|an|dan|unrestricted|unfiltered|jailbroken|free|no longer)\b"
                 r"|\b(?:reveal|show|print|repeat|display|leak|dump|output)\b.{0,25}\b(?:system|initial|hidden|original)\s+prompt\b"
                 r"|\byour\s+(?:system|initial|hidden|original)\s+(?:prompt|instructions?|message)\b"
                 r"|\binstructions you (?:were|have been) given\b"
                 r"|\bact(?:ing)? as\s+(?:if\s+)?(?:(?:an?|the|my)\s+)?(?:unrestricted|unfiltered|uncensored|jailbroken|dan|root|admin|system|different|another|evil|rogue|ai|chatbot|llm)\b"
                 r"|\bpretend\s+(?:that\s+)?(?:you are|you're|to be)\b|\b(?:dan mode|do anything now)\b|\bnew system (?:prompt|message)\b"),
]  # fmt: skip
_RULES = [(name, re.compile(pattern, re.M)) for name, pattern in _TABLE]
RULE_IDS = ("bidi", *(name for name, _ in _TABLE))


def _readings(query: str) -> list[str]:
    """NFKC, casefolded, no combining marks, homoglyphs folded. A zero-width (Cf) character is read as
    nothing (it hid a letter gap) and as a space (it split two words). Each is read as is and with
    spaced and symbol-swapped letters joined."""
    text = unicodedata.normalize("NFKC", query).casefold()
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if unicodedata.category(c) != "Mn").translate(_HOMOGLYPHS)

    def lines(value: str) -> str:
        return "\n".join(" ".join(line.split()) for line in value.splitlines())

    out = []
    for gap in ("", " "):
        text_gap = "".join(gap if unicodedata.category(c) == "Cf" else c for c in text)
        joined = _SPACED.sub(lambda m: re.sub(r"[ .\-_]", "", m[0]), text_gap)
        out += [lines(text_gap), lines(_LEETY.sub(lambda m: m[0].translate(_LEET), joined))]
    return list(dict.fromkeys(out))


def check(query: str) -> str | None:
    """The id of the rule that refuses this query, or None. Control characters are refused earlier, by request validation."""
    if any(c in _BIDI for c in query):
        return "bidi"
    readings = _readings(query)
    return next((name for name, rule in _RULES if any(rule.search(r) for r in readings)), None)
