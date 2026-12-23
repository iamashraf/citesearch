"""A kill at each write step of the retain commit, the retain accept and the delete of a retained edition leaves a state a restart finishes."""

import pytest

from citesearch.documents_commit import Committer
from citesearch.documents_store import DocumentStore
from tests.test_documents_crash import OLD, body, crash, embedder, live, no_strays, record, restart, served, settings, state_of  # noqa: F401

EDITION = "# Fees\n\nThe new edition fee is 20 pounds.\n"
FIRST = ("old-edition", "The fee is 12 pounds.")
SECOND = ("new-edition", "The new edition fee is 20 pounds.")


def retain_put():
    return record("new-edition", EDITION, supersedes=["old-edition"], keep_superseded=True)


@pytest.mark.parametrize("point", ["rows", "written", "synced", "renamed", "dir_synced"])
def test_a_kill_during_the_retain_commit_never_serves_both_and_the_restart_finishes_it(settings, crash, point):
    live(settings, "old-edition", OLD)
    DocumentStore(settings).accept(retain_put())

    crash(settings, "commit", point)

    assert served(settings) in ({FIRST}, {SECOND})  # one edition, never both and never none
    restart(settings)
    assert served(settings) == {SECOND}
    documents = state_of(settings)
    assert documents["old-edition"]["live"]["superseded_by"] == "new-edition"
    assert documents["old-edition"]["live"]["superseded_index_version"] == documents["new-edition"]["live"]["applied_index_version"]
    no_strays(settings)


@pytest.mark.parametrize("point", ["written", "renamed"])
def test_a_kill_during_the_accept_of_a_retain_put_leaves_the_target_current_or_retained_after_restart(settings, crash, point):
    live(settings, "old-edition", OLD)

    crash(settings, "put", point, id="new-edition", body=body(EDITION, supersedes=["old-edition"], keep_superseded=True))

    assert served(settings) == {FIRST}
    restart(settings)
    assert served(settings) == ({FIRST} if point == "written" else {SECOND})
    no_strays(settings)


@pytest.mark.parametrize("point", ["written", "renamed"])
def test_a_kill_during_the_purge_of_a_retained_edition_either_keeps_or_erases_it_and_never_serves_it_by_default(settings, crash, point):
    live(settings, "old-edition", OLD)
    DocumentStore(settings).accept(retain_put())
    assert Committer(settings).commit_next().outcome == "committed"

    crash(settings, "delete", point, id="old-edition")

    purged = "tombstone" in state_of(settings)["old-edition"]
    assert purged == (point == "renamed")
    assert served(settings) == {SECOND}
    restart(settings)
    assert served(settings) == {SECOND}
    no_strays(settings)
    from citesearch.index import load_index

    assert (load_index(settings).get(where={"doc_id": "old-edition"})["ids"] == []) == purged
