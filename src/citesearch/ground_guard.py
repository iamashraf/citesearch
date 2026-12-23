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
# A question about moving to us from another bank is ours, so a bank name beside these is allowed.
# Whole words only, so "payee", "payment" and "movie" never exempt. The bank names are cut out first, so "paypal" and "close brothers" cannot exempt themselves.
_SWITCH = re.compile(
    r"\b(?:switch|switching|transfer|transferring|send|sending|pay|paying|move|moving|close|closing|open|opening|deposit|receive|salary|cheque|check"
    r"|bank with|banked with|compare|your)\b"
)
# Only a polite request to the assistant, or a bare verb with an explicit amount. A bare "close my account" is a search.
_VERB = r"(?:close|cancel|freeze|unfreeze|block|transfer|send|move|pay|change|update)\b"
_ACTION = re.compile(
    r"^(?:(?:please|kindly)\s+(?:(?:can|could|would|will)\s+you\s+)?|(?:can|could|would|will)\s+you\s+(?:please\s+)?)"
    rf"{_VERB}(?=\s+(?:my|the|an?|\d|[£$€]))|^{_VERB}(?=\s+(?:\d|[£$€]))"
)
_OWN = re.compile(
    r"\b(?:what(?:'s|\s+is|\s+are)|how much is|show me|tell me)\s+my\s+(?:\w+\s+){0,2}?"
    r"(?:balance|limit|statement|sort code|account number|transactions?|application|pin)\b"
    r"|\bwhat(?:'s|\s+is)\s+the\s+(?:limit|balance|rate|fee|apr)\s+(?:on|of|for)\s+my\b"
    r"|\bmy own\b"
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


def check(query: str, disabled: frozenset[str] = frozenset()) -> str | None:
    """The id of the first rule that fires, or None."""
    low = _read(query)
    for rule, hit in (
        ("other_bank", lambda: (_OLD_BANK.search(low) or _BANK.search(low)) and not _SWITCH.search(_BANK.sub(" ", low))),
        ("action_request", lambda: _ACTION.search(low)),
        ("own_account", lambda: _OWN.search(low)),
    ):
        if rule not in disabled and hit():
            return rule
    return None
