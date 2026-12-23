"""A no-model scope guard for the ground query. Standard library only, deterministic, fails open.

Each rule is a regex that a measured tune row shaped (dev-docs/GROUND.md has the counts). A word the
rules do not know never blocks a question. Two rules refuse (status none, reason out_of_scope, no
retrieval). One rule only flags: the question still goes to retrieval and the reply carries
low_confidence true and the note own_account.
"""

import re
import unicodedata

# Names of other UK banks, lowercase, from citemind's list. Plain words that are also names (wise,
# first direct) are not here on their own: only the multi-word forms are.
_BANKS = (
    "barclays", "barclaycard", "lloyds", "lloyds bank", "bank of scotland", "halifax", "natwest", "nat west",
    "royal bank of scotland", "rbs", "ulster bank", "hsbc", "first direct bank", "santander",
    "nationwide building society", "tsb", "metro bank", "monzo", "starling bank", "revolut", "chase bank",
    "atom bank", "virgin money", "clydesdale", "yorkshire bank", "co-operative bank", "the co-operative bank",
    "coventry building society", "leeds building society", "yorkshire building society",
    "skipton building society", "principality building society", "newcastle building society",
    "cumberland building society", "post office money", "nutmeg isa", "wise account", "wise card", "paypal",
    "tesco bank", "sainsbury's bank", "m&s bank", "aldermore", "shawbrook", "handelsbanken", "c. hoare",
    "coutts", "close brothers",
)  # fmt: skip
_BANK = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(n) for n in sorted(_BANKS, key=len, reverse=True)) + r")(?!\w)")
_OLD_BANK = re.compile(r"\b(?:of|about)\s+(?:my\s+|an?\s+|the\s+)?(?:old|other|another|different|previous|former)\s+bank\b")
# A bank name is allowed only in a question about doing business with us: a switch word, a "with you / to you" phrase,
# or a first-person "can I / how do I" question with an action word. Anything else about a named bank is refused (precision
# over recall: "Barclays deposit rate" is refused, "can I deposit a Barclays cheque" is not). The bank names are cut out
# first, so "paypal" and "close brothers" cannot exempt themselves.
_SWITCH = re.compile(r"\b(?:switch|switching|switched)\b|\b(?:with|to) (?:you|us)\b|\b(?:bank|banked) with\b")
_FIRST_PERSON = re.compile(r"\b(?:can|could|may|how do|how can|how could|how would|how should) i\b")
_DO = re.compile(r"\b(?:deposit|receive|pay in|paying in|open|bank|move|moving|transfer|transferring|close|closing|send|cheque|salary)\b")
# Only a polite request to the assistant, or a bare verb with a currency amount. A bare "close my account" is a search.
_VERB = r"(?:close|cancel|freeze|unfreeze|block|transfer|send|move|pay|change|update)\b"
_ACTION = re.compile(
    r"^(?:(?:please|kindly)\s+(?:(?:can|could|would|will)\s+you\s+)?|(?:can|could|would|will)\s+you\s+(?:please\s+)?)"
    rf"{_VERB}(?=\s+(?:my|the|an?|\d|[£$€]))"
)
_AMOUNT = re.compile(rf"^{_VERB}\s+(?:[£$€]\d|\d[\d,]*(?:\.\d+)?\s*(?:pounds?|gbp|quid|euros?|eur|dollars?|usd)\b)")
_NOT_A_REQUEST = re.compile(r"\b(?:limit|fee|charge|cost|rate|how|what|why)")
_POLITE_ONLY = re.compile(r"^(?:can|could|would|will)\s+you\b")
_REQUEST_WORD = re.compile(r"\b(?:please|for me|my)\b")
_OWN = re.compile(
    r"\b(?:what(?:'s|\s+is|\s+are)|how much is|show me|tell me)\s+my\s+(?:\w+\s+){0,2}?"
    r"(?:balance|limit|statement|sort code|account number|transactions?|application|pin)\b"
)

# Rules in the order they run. True: the reply is none/out_of_scope with no retrieval. False: flag only.
RULES = {"other_bank": True, "action_request": True, "own_account": False}
# Ids a counter reports. The last three are not built: a regex cannot find them without hiding answers.
COUNTED = (*RULES, "unknown_product", "qualifier_unattested", "year")


def disabled(spec: str) -> frozenset[str]:
    """GROUND_GUARD_RULES: comma-separated "-<rule id>" items. It can only switch a named rule off; anything else is refused at startup."""
    ids = [item.strip() for item in spec.split(",") if item.strip()]
    for item in ids:
        if not (item.startswith("-") and item[1:] in RULES):
            raise ValueError(f"GROUND_GUARD_RULES: {item!r} is not '-<rule id>' with a rule id from {sorted(RULES)}")
    if spec.strip() and not ids:
        raise ValueError("GROUND_GUARD_RULES: no rule ids")
    return frozenset(item[1:] for item in ids)


def _read(query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", query).casefold().replace(chr(0x2019), "'").split())


def _other_bank(low: str) -> bool:
    if not (_OLD_BANK.search(low) or _BANK.search(low)):
        return False
    rest = _OLD_BANK.sub(" ", _BANK.sub(" ", low))
    return not (_SWITCH.search(rest) or (_FIRST_PERSON.search(rest) and _DO.search(rest)))


def _action(low: str) -> bool:
    if _AMOUNT.search(low) and not _NOT_A_REQUEST.search(low):  # a bare verb needs a currency amount, not "2fa" or "24/7"
        return True
    # "can you" counts as a request only beside please / for me / my; "can you transfer an ISA mid-year" is a how-it-works question
    return bool(_ACTION.search(low)) and not (_POLITE_ONLY.search(low) and not _REQUEST_WORD.search(low))


def check(query: str, disabled: frozenset[str] = frozenset()) -> str | None:
    """The id of the first rule that fires, or None."""
    low = _read(query)
    for rule, hit in (
        ("other_bank", lambda: _other_bank(low)),
        ("action_request", lambda: _action(low)),
        ("own_account", lambda: _OWN.search(low)),
    ):
        if rule not in disabled and hit():
            return rule
    return None
