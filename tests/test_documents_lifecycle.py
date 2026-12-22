"""v0.3 ingest cases: what a reader sees after a DELETE, a re-PUT of a withdrawn id, and the content hash."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import hashlib
import unicodedata

import pytest
from fastapi.testclient import TestClient

from citesearch.documents_commit import Committer
from citesearch.documents_texts import stored_tokens
from citesearch.index import load_index
from tests.test_documents_routes import (  # noqa: F401
    GROUND,
    client,
    commit,
    embedder,
    error,
    put,
    settings,
    sha,
)
from tests.test_ground import BODY

ID = "fees-cards-2026"
QUESTION = {**BODY, "query": "late payment fee", "labels": ["public", "verified"], "max_items": 5}
BOM, NBSP, ZWSP, ACUTE = chr(0xFEFF), chr(0xA0), chr(0x200B), chr(0x301)


def ground(client) -> dict:
    return TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"}).post("/v1/ground", json=QUESTION).json()


def rows(settings, document_id=ID) -> list[str]:
    return load_index(settings).get(where={"doc_id": document_id})["ids"]


@pytest.mark.parametrize("reason", ["withdrawn", "unrouted"])
def test_a_deleted_document_is_gone_from_the_next_ground_before_its_rows_are_and_after(client, settings, reason):
    other = "# Other\n\nThe late payment grace period is 5 days.\n"
    put(client)
    put(client, "other-doc", text=other, content_sha256=sha(other))
    commit(settings)
    commit(settings)
    assert ID in {item["document_id"] for item in ground(client)["evidence"]}
    assert rows(settings)

    client.delete(f"/v1/documents/{ID}?reason={reason}")

    # the DELETE reply is the cut-off: the very next read no longer returns it, though its rows are still stored
    assert rows(settings), "the rows are still there, so the state alone hides the document"
    assert ID not in {item["document_id"] for item in ground(client)["evidence"]}

    Committer(settings).clean(ID)

    assert rows(settings) == []
    assert ID not in stored_tokens(settings.index_dir)
    assert {item["document_id"] for item in ground(client)["evidence"]} == {"other-doc"}
    assert rows(settings, "other-doc")


def test_a_delete_of_a_pending_document_cancels_it_before_it_is_ever_served(client, settings):
    put(client)

    client.delete(f"/v1/documents/{ID}")

    assert commit(settings) is None
    assert ground(client)["status"] == "none"


def test_a_re_put_of_a_withdrawn_id_is_409_for_any_revision_and_changes_nothing(client, settings):
    put(client)
    commit(settings)
    client.delete(f"/v1/documents/{ID}")
    before = client.get(f"/v1/documents/{ID}").json()

    for revision in (1, 2, 50):
        response = put(client, revision=revision)
        assert (response.status_code, error(response)) == (409, {"error": "withdrawn"})
    other = "# Fees\n\nA different text.\n"
    assert put(client, text=other, content_sha256=sha(other)).status_code == 409

    assert client.get(f"/v1/documents/{ID}").json() == before
    assert commit(settings) is None
    assert ground(client)["status"] == "none"


def test_a_re_put_of_a_withdrawn_id_is_still_409_after_its_rows_are_cleaned(client, settings):
    put(client)
    commit(settings)
    client.delete(f"/v1/documents/{ID}")
    Committer(settings).clean(ID)

    assert put(client).status_code == 409


@pytest.mark.parametrize(
    "text",
    [
        "# Fees\n\nThe late fee is £12 — naïve café 日本語 😀.\n",
        "# Fees\n\nTrailing spaces and tabs   \t\n\n\n",
        "# Fees\n\nNo final newline",
        "# Fees\n\nLone LF only\nsecond line\n",
        f"# Fees\n\nA{NBSP}no-break and a zero{ZWSP}width space.\n",
        f"# Fees\n\ne{ACUTE} decomposed, \xe9 composed.\n",
        f"# Fees\n\nBOM {BOM} inside.\n",
    ],
)
def test_content_sha256_is_the_sha256_of_the_raw_utf8_text_bytes(client, text):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

    response = put(client, text=text, content_sha256=digest)

    assert response.status_code == 202
    assert response.json()["content_sha256"] == digest


def test_the_hash_of_normalised_or_stripped_text_is_a_sha_mismatch(client):
    text = f"# Fees\n\ne{ACUTE} and trailing   \n"
    variants = [unicodedata.normalize("NFC", text), text.rstrip() + "\n", text.replace(ACUTE, ""), text.replace("\n", "\r\n"), BOM + text]
    assert text not in variants

    for variant in variants:
        response = put(client, text=text, content_sha256=sha(variant))
        assert (response.status_code, error(response)) == (422, {"error": "sha_mismatch", "field": "content_sha256"})


@pytest.mark.parametrize("text", ["# Fees\r\n\r\nCRLF text.\r\n", "# Fees\n\nA lone \r in the text.\n", BOM + "# Fees\n\nBOM first.\n"])
def test_a_cr_or_a_leading_bom_is_refused_as_invalid_text_even_with_the_right_hash(client, text):
    response = put(client, text=text, content_sha256=sha(text))

    assert (response.status_code, error(response)) == (422, {"error": "invalid", "field": "text"})
    assert client.get(f"/v1/documents/{ID}").status_code == 404


def test_the_same_bytes_twice_is_a_no_op_that_keeps_the_revision_and_the_index_version(client, settings):
    first = put(client)
    commit(settings)
    live = client.get(f"/v1/documents/{ID}").json()

    again = put(client)

    assert (first.status_code, again.status_code) == (202, 200)
    assert again.json() == live
    assert commit(settings) is None
    assert client.get(f"/v1/documents/{ID}").json() == live


def test_a_wrong_hash_claim_is_refused_and_the_live_record_is_untouched(client, settings):
    put(client)
    commit(settings)
    live = client.get(f"/v1/documents/{ID}").json()

    response = put(client, content_sha256="0" * 64)

    assert response.status_code == 422
    assert client.get(f"/v1/documents/{ID}").json() == live
