"""Retained editions (contract v0.4): which records name which ids, what a PUT may supersede, and the fields a retained edition carries. Pure functions over the state's documents, no files and no index."""

from collections.abc import Mapping

from citesearch.errors_http import HttpError

RETAINED_FIELDS = ("superseded_by", "valid_until", "superseded_index_version")


def retain_names(entry: Mapping) -> tuple[str, ...]:
    """The ids a held retain record, or the tombstone of one, names in supersedes."""
    if (live := entry.get("live")) and live.get("keep_superseded"):
        return tuple(live["supersedes"])
    return tuple((entry.get("tombstone") or {}).get("supersedes", ()))


def naming(documents: Mapping[str, dict]) -> dict[str, set[str]]:
    """Id to the ids of the records that name it in a retain supersedes (E4, E5, E17). One pass over the state, made when a snapshot is parsed, so no request scans it; the state is bounded by max_documents plus max_tombstones."""
    found: dict[str, set[str]] = {}
    for record_id, entry in documents.items():
        for named in retain_names(entry):
            found.setdefault(named, set()).add(record_id)
    return found


def _is_retained(entry: Mapping | None) -> bool:
    return bool(entry and (entry.get("live") or {}).get("superseded_by"))


def check_tombstone_targets(documents: Mapping[str, dict], names: Mapping[str, set[str]], supersedes: tuple[str, ...] | list[str]) -> None:
    """E5: a tombstone PUT never erases history, so it may not name a retained edition or an absent id a retain record names."""
    for old in supersedes:
        entry = documents.get(old)
        if _is_retained(entry) or (not (entry or {}).get("live") and "tombstone" not in (entry or {}) and old in names):
            raise HttpError(409, "superseded", field="supersedes")


def check_retain_targets(documents: Mapping[str, dict], document_id: str, supersedes: tuple[str, ...] | list[str], at_commit: bool = False) -> tuple[list[str], int]:
    """E4 (and E8 at commit). Returns the ids of the editions this PUT retains, and the count of withdrawn targets that keep no history. Raises 422 or 409 with field supersedes."""
    targets = set(supersedes)
    own = documents.get(document_id) or {}
    stored = {name for kind in (("live",) if at_commit else ("live", "pending")) if (record := own.get(kind)) and record.get("keep_superseded") for name in record["supersedes"]}
    stored_by_targets = {name for target in targets for name in retain_names(documents.get(target) or {})}
    retained, withdrawn = [], 0
    for target in sorted(targets):
        entry = documents.get(target)
        if entry is None:
            if target in stored or target in stored_by_targets:
                continue  # the target was unrouted: nothing to keep, nothing to change
            raise HttpError(422, "invalid", field="supersedes")
        if "tombstone" in entry:
            withdrawn += 1
            continue
        live = entry.get("live")
        if live and (successor := live.get("superseded_by")):
            if successor == document_id or successor in targets:
                continue
            raise HttpError(409, "superseded", field="supersedes")
        if live:
            retained.append(target)
        else:
            raise HttpError(422, "invalid", field="supersedes")  # E4 at accept, E8 at commit: a target with no live revision is not current
    return retained, withdrawn


def check_labels(documents: Mapping[str, dict], document_id: str, labels: tuple[str, ...] | list[str], supersedes: tuple[str, ...] | list[str]) -> None:
    """E18: the labels of a retain PUT must be a subset of the labels of every live edition it supersedes directly or that is still current."""
    for target in supersedes:
        live = (documents.get(target) or {}).get("live")
        if live and live.get("superseded_by") in (None, "", document_id) and not set(labels) <= set(live["labels"]):
            raise HttpError(422, "invalid", field="labels")


def successor(documents: Mapping[str, dict], names: Mapping[str, set[str]], document_id: str) -> tuple[str, str | None, Mapping | None] | None:
    """E17: for an id with no record, the immediate successor that names it: its id, its effective_date and its live record (None when withdrawn). None when no record names the id."""
    namers = names.get(document_id)
    if not namers:
        return None
    first = sorted(name for name in namers if not set(retain_names(documents[name])) & namers)
    chosen = (first or sorted(namers))[0]
    entry = documents[chosen]
    live = entry.get("live")
    return chosen, (live or entry["tombstone"]).get("effective_date"), live


def restore_links(documents: Mapping[str, dict], document_id: str, restored_date: str, naming_id: str, naming_date: str | None) -> dict[str, tuple[str, str | None]]:
    """E17 rev 7: the held editions the naming record names, the restored one included, ordered by (effective_date, id). Each is superseded by the next, the last by the naming record. Returns id to (superseded_by, valid_until)."""
    held = {name: documents[name]["live"]["effective_date"] for name in retain_names(documents.get(naming_id) or {}) if (documents.get(name) or {}).get("live")}
    held[document_id] = restored_date
    order = sorted(held, key=lambda name: (held[name], name))
    return {name: (order[i + 1], held[order[i + 1]]) if i + 1 < len(order) else (naming_id, naming_date) for i, name in enumerate(order)}


def tombstone(entry: Mapping, stamp: str, index_version: str, revision: int) -> dict:
    """The tombstone of a record. A held retain record keeps its supersedes and effective_date, so E5 and E17 still see what it named."""
    kept = {}
    if (live := entry.get("live")) and live.get("keep_superseded"):
        kept = {"supersedes": list(live["supersedes"]), "effective_date": live["effective_date"]}
    return {"tombstone": {"withdrawn_at": stamp, "withdrawn_index_version": index_version, "revision": revision, **kept}}
