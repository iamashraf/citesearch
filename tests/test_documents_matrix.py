"""v0.3 ingest cases: the token matrix, limits, races, supersede and failure serving, PII hygiene and cheap capabilities on /v1/documents."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import logging
import re
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from citesearch.app import create_app
from citesearch.documents_commit import Committer
from citesearch.documents_startup import claim_index
from citesearch.documents_texts import stored_tokens
from citesearch.index_state import get_store
from tests.test_documents_commit import Clock
from tests.test_documents_routes import (  # noqa: F401
    DOCS,
    GROUND,
    client,
    commit,
    embedder,
    error,
    make_settings,
    put,
    put_body,
    settings,
    sha,
)
from tests.test_ground import BODY

ID = "fees-cards-2026"
QUESTION = {**BODY, "query": "late payment fee", "labels": ["public", "verified"], "max_items": 10}
PII = "4929 1234 5678 9010"
PII_DIGITS = "123456789012345"


def ask(client) -> dict:
    return TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"}).post("/v1/ground", json=QUESTION).json()


def texts(client) -> list[str]:
    return [item["text"] for item in ask(client)["evidence"]]


def doc(fee: str) -> dict:
    text = f"# Card fees\n\nThe late payment fee is {fee} pounds.\n"
    return {"text": text, "content_sha256": sha(text)}


# --- write token versus read token ---


def calls(client, headers):
    return [
        client.put(f"/v1/documents/{ID}", json=put_body(), headers=headers),
        client.put(f"/v1/documents/{ID}?dry_run=true", json=put_body(), headers=headers),
        client.delete(f"/v1/documents/{ID}", headers=headers),
        client.get(f"/v1/documents/{ID}", headers=headers),
        client.get("/v1/documents", headers=headers),
    ]


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": f"Bearer {GROUND}"}, {"Authorization": f"Basic {DOCS}"}, {"Authorization": DOCS}])
def test_no_token_a_wrong_token_or_the_read_token_is_401_on_every_documents_call_and_stores_nothing(client, settings, headers):
    client.headers.pop("Authorization")

    responses = calls(client, headers)

    assert [r.status_code for r in responses] == [401] * 5
    assert all(r.headers["www-authenticate"] == "Bearer" for r in responses)
    assert get_store(settings.index_dir).snapshot().documents == {}


@pytest.mark.parametrize("state", ["missing", "blank", "directory"])
def test_a_write_token_file_that_is_missing_blank_or_a_directory_is_503_for_every_caller(tmp_path, embedder, state):
    settings = make_settings(tmp_path)
    claim_index(settings)
    token = tmp_path / "documents.token"
    token.unlink()
    if state == "blank":
        token.write_text("\n")
    elif state == "directory":
        token.mkdir()
    client = TestClient(create_app(settings))

    for headers in ({"Authorization": f"Bearer {DOCS}"}, {"Authorization": f"Bearer {GROUND}"}, {}):
        assert [r.status_code for r in calls(client, headers)] == [503] * 5
    assert get_store(settings.index_dir).snapshot().documents == {}


def test_the_503_does_not_open_the_read_route_with_the_write_token_and_a_rotation_recovers(tmp_path, embedder):
    settings = make_settings(tmp_path)
    claim_index(settings)
    client = TestClient(create_app(settings))
    docs, ground = {"Authorization": f"Bearer {DOCS}"}, {"Authorization": f"Bearer {GROUND}"}
    (tmp_path / "documents.token").write_text(GROUND + "\n")  # a rotation that makes both roles share a secret

    assert client.get(f"/v1/documents/{ID}", headers=ground).status_code == 503
    assert client.post("/v1/ground", json=QUESTION, headers=ground).status_code == 503
    (tmp_path / "documents.token").write_text("rotated-write-token\n")

    assert client.get(f"/v1/documents/{ID}", headers=docs).status_code == 401
    assert client.get(f"/v1/documents/{ID}", headers={"Authorization": "Bearer rotated-write-token"}).status_code == 404
    assert client.post("/v1/ground", json=QUESTION, headers=ground).status_code == 200


# --- dry run, size, concurrency ---


def test_dry_run_leaves_state_file_text_dir_and_index_version_byte_identical(client, settings, embedder):
    put(client, "other-doc")
    commit(settings)
    state_file = Path(settings.index_dir) / "documents" / "state.json"
    before = (state_file.read_bytes(), sorted(p.name for p in Path(settings.index_dir).rglob("*") if p.is_file()))
    embedder.during = lambda: pytest.fail("a dry run must not embed")

    for document_id, overrides in ((ID, {}), ("other-doc", {}), ("other-doc", {"revision": 2, **doc("15")})):
        assert put(client, document_id, params="?dry_run=true", **overrides).status_code == 200

    assert (state_file.read_bytes(), sorted(p.name for p in Path(settings.index_dir).rglob("*") if p.is_file())) == before
    assert client.get(f"/v1/documents/{ID}").status_code == 404


@pytest.mark.parametrize(("size", "status"), [(65535, 202), (65536, 202), (65537, 413)])
def test_the_text_limit_is_65536_utf8_bytes_exactly(client, settings, size, status):
    head = "# Big\n\n"
    text = head + "a" * (size - len(head))
    assert len(text.encode()) == size

    response = put(client, ID, text=text, content_sha256=sha(text))

    assert response.status_code == status
    if status == 413:
        assert error(response) == {"error": "too_large", "field": "text"}
        assert client.get(f"/v1/documents/{ID}").status_code == 404


def test_the_limit_counts_bytes_not_characters(client):
    head = "# Big\n\n"
    fits = head + "é" * ((65536 - len(head)) // 2)
    over = fits + "é"

    assert len(fits.encode()) <= 65536 < len(over.encode()) and len(over) < 65536
    assert put(client, ID, text=fits, content_sha256=sha(fits)).status_code == 202
    assert put(client, "other", text=over, content_sha256=sha(over)).status_code == 413


def test_concurrent_puts_of_one_id_keep_exactly_one_pending_revision_and_one_text(client, settings):
    revisions = list(range(1, 9))

    def send(revision):
        return TestClient(client.app, headers=client.headers).put(f"/v1/documents/{ID}", json=put_body(revision=revision, **doc(str(revision))))

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(send, revisions))

    assert {r.status_code for r in results} <= {202, 409}
    assert all(error(r) == {"error": "stale_revision"} for r in results if r.status_code == 409)
    entry = get_store(settings.index_dir).snapshot().documents[ID]
    assert set(entry) == {"pending"} and entry["pending"]["revision"] == 8
    assert stored_tokens(settings.index_dir) == {ID: {entry["pending"]["token"]}}
    commit(settings)
    assert commit(settings) is None
    assert texts(client) == ["The late payment fee is 8 pounds."]


def test_concurrent_puts_of_one_revision_with_different_content_accept_one_and_conflict_the_rest(client, settings):
    barrier = threading.Barrier(6)

    def send(n):
        other = TestClient(client.app, headers=client.headers)
        barrier.wait()
        return other.put(f"/v1/documents/{ID}", json=put_body(revision=1, **doc(str(n))))

    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(send, range(6)))

    assert sorted(r.status_code for r in results) == [202] + [409] * 5
    assert {error(r)["error"] for r in results if r.status_code == 409} == {"revision_conflict"}
    assert len(stored_tokens(settings.index_dir)[ID]) == 1


# --- supersede and failure keep serving ---


def test_a_new_revision_is_invisible_until_it_commits_and_the_old_one_is_served_until_then(client, settings):
    put(client, **doc("12"))
    commit(settings)
    put(client, revision=2, **doc("20"))

    assert texts(client) == ["The late payment fee is 12 pounds."]
    assert client.get(f"/v1/documents/{ID}").json()["state"] == "pending"

    commit(settings)

    assert texts(client) == ["The late payment fee is 20 pounds."]


def test_a_supersedes_edition_hides_the_old_document_only_in_the_commit_that_makes_the_new_one_live(client, settings):
    put(client, "fees-2025", **doc("12"))
    commit(settings)
    put(client, "fees-2026", supersedes=["fees-2025"], **doc("20"))

    assert texts(client) == ["The late payment fee is 12 pounds."]
    assert client.get("/v1/documents/fees-2025").json()["state"] == "indexed"

    commit(settings)

    assert texts(client) == ["The late payment fee is 20 pounds."]
    assert put(client, "fees-2025", **doc("12")).status_code == 409


def test_a_failed_embedding_keeps_the_old_revision_served_through_the_retries_and_the_failure(client, settings, embedder):
    clock = Clock()
    put(client, **doc("12"))
    commit(settings)
    put(client, revision=2, **doc("20"))
    clock.now = datetime.now(UTC)  # the app accepted with the real clock
    embedder.down = True
    committer = Committer(settings, clock=clock)

    assert committer.commit_next().outcome == "retry"
    assert texts(client) == ["The late payment fee is 12 pounds."]
    clock.now += timedelta(minutes=11)
    result = committer.commit_next()

    assert result.outcome == "failed"
    view = client.get(f"/v1/documents/{ID}").json()
    assert (view["state"], view["error"]) == ("failed", {"code": "unavailable"})
    assert texts(client) == ["The late payment fee is 12 pounds."]
    embedder.down = False
    assert put(client, revision=3, **doc("30")).status_code == 202
    commit(settings)
    assert texts(client) == ["The late payment fee is 30 pounds."]


def test_every_evidence_document_id_is_the_put_id_for_a_document_of_many_chunks(client, settings):
    long = "# Long\n\n" + "\n\n".join(f"Paragraph {n} about the late payment fee. " + "word " * 120 for n in range(40)) + "\n"
    put(client, "long-doc", text=long, content_sha256=sha(long))
    put(client, "short-doc", **doc("12"))
    commit(settings)
    commit(settings)

    evidence = ask(client)["evidence"]

    assert {item["document_id"] for item in evidence} == {"long-doc", "short-doc"}
    assert all(item["id"].startswith(f"citesearch:{item['document_id']}@r1#") for item in evidence)
    assert sum(item["document_id"] == "long-doc" for item in evidence) > 1


# --- PII ---


def test_pii_digits_in_a_put_never_reach_a_log_line_or_an_error_body(client, settings, embedder, caplog):
    pii_text = f"# Account\n\nCard {PII} and ref {PII_DIGITS} belong to the customer.\n"
    good = {"text": pii_text, "content_sha256": sha(pii_text)}
    wrong_hash = put_body(**{**good, "content_sha256": "0" * 64})
    cases = [
        client.put("/v1/documents/a", json=wrong_hash),
        client.put("/v1/documents/a", json=put_body(**good, labels=[f"x {PII}"])),
        client.put("/v1/documents/a", json=put_body(**good, effective_date=PII)),
        client.put("/v1/documents/a", json=put_body(**good, tags=[PII])),
        client.put("/v1/documents/a", json=put_body(**good, approved_by=PII * 20)),
        client.put("/v1/documents/a", json=put_body(**good, source=PII * 20)),
        client.put("/v1/documents/a", json=put_body(**good, revision=PII)),
        client.put("/v1/documents/a", json=put_body(**good, supersedes=[PII])),
        client.put("/v1/documents/a", json={**put_body(**good), "text": pii_text + "x" * 70000, "content_sha256": sha(pii_text + "x" * 70000)}),
        client.put("/v1/documents/a", content=f'{{"text": "{PII}", '.encode(), headers={"Content-Type": "application/json"}),
        client.put("/v1/documents/a", content=pii_text.encode(), headers={"Content-Type": "text/plain"}),
        client.put("/v1/documents/a?dry_run=true", json=wrong_hash),
        client.put("/v1/documents/a", json={**put_body(**good), "text": f"{PII}\n\nno title"}),
    ]
    with caplog.at_level(logging.DEBUG):
        cases.append(client.put("/v1/documents/a", json=put_body(**good)))
        embedder.down = True
        commit(settings)
        embedder.down = False
        commit(settings)
        cases += [client.put("/v1/documents/a", json=put_body(**good, revision=1, labels=["public"])), client.get("/v1/documents/a"), client.get("/v1/documents"), client.delete("/v1/documents/a")]

    assert {r.status_code for r in cases} >= {202, 413, 415, 422, 409}
    secrets = (PII, PII_DIGITS)
    groups = re.compile(r"(?<![0-9a-f])(4929|9010)(?![0-9a-f])")  # a hash prefix or request id may hold these digits by chance
    for response in cases:
        assert not any(secret in response.text or secret in str(response.headers) for secret in secrets)
        assert not groups.search(response.text + str(response.headers))
    logged = "\n".join(f"{r.getMessage()} {r.exc_text or ''} {r.args}" for r in caplog.records)
    assert "document.write" in logged
    assert not any(secret in logged for secret in (*secrets, "belong to the customer"))
    assert not groups.search(logged)


def test_an_audit_line_cannot_be_forged_through_the_path_id(client, caplog):
    with caplog.at_level(logging.INFO):
        client.put("/v1/documents/a%0Adocument.write op=put id=forged result=accepted", json=put_body())
        client.delete("/v1/documents/a%0Adocument.write op=delete id=forged result=withdrawn")

    audit = [r.getMessage() for r in caplog.records if r.getMessage().startswith("document.write")]
    assert len(audit) == 2 and all("\n" not in line and "id=invalid" in line for line in audit)


# --- capabilities, contract, index_version ---


def test_capabilities_do_no_retrieval_no_embedding_no_index_open_and_no_directory_scan(client, settings, embedder, monkeypatch):
    for n in range(4):
        put(client, f"doc-{n}", **doc(str(n)))
        commit(settings)
    ground = TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"})
    assert ground.get("/v1/capabilities").status_code == 200  # warms the state cache and the lazy imports
    embeds = []
    monkeypatch.setattr(type(embedder), "embed_documents", lambda self, items: embeds.append(items))
    monkeypatch.setattr(type(embedder), "embed_query", lambda self, item: embeds.append(item))
    monkeypatch.setattr("citesearch.index.load_index", lambda s: pytest.fail("capabilities must not open the index"))
    monkeypatch.setattr("citesearch.retrieve.retrieve", lambda *a, **k: pytest.fail("capabilities must not retrieve"), raising=False)
    for owner, name in ((os, "scandir"), (os, "listdir"), (os, "walk"), (Path, "glob"), (Path, "rglob"), (Path, "iterdir")):
        monkeypatch.setattr(owner, name, lambda *a, _n=name, **k: pytest.fail(f"capabilities must not scan the disk ({_n})"))

    response = ground.get("/v1/capabilities")

    assert response.status_code == 200 and response.json()["labels"] == ["public", "verified"]
    assert embeds == []


def test_the_contract_is_0_4_with_or_without_documents(client, settings):
    caps = TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"}).get("/v1/capabilities").json()

    assert caps["contract"] == "0.4"


def test_an_index_version_is_never_repeated_across_a_simulated_rebuild_of_the_same_directory(tmp_path, embedder):
    settings = make_settings(tmp_path)

    def life() -> tuple[list[str], list[int]]:
        claim_index(settings)
        client = TestClient(create_app(settings), headers={"Authorization": f"Bearer {DOCS}"})
        ground = TestClient(client.app, headers={"Authorization": f"Bearer {GROUND}"})
        seen = [ground.get("/v1/capabilities").json()["index_version"]]
        put(client)
        Committer(settings).commit_next()
        seen.append(ground.get("/v1/capabilities").json()["index_version"])
        client.delete(f"/v1/documents/{ID}")
        seen.append(ground.get("/v1/capabilities").json()["index_version"])
        assert ground.post("/v1/ground", json=QUESTION).json()["index_version"] == seen[-1]
        return seen, [int(v.rsplit("-", 1)[1]) for v in seen]

    first, first_generations = life()
    shutil.rmtree(settings.index_dir)
    from citesearch import index

    with index._index_cache_lock:
        index._index_cache.clear()
    index.SharedSystemClient.clear_system_cache()
    second, second_generations = life()

    assert first_generations == second_generations  # a bare generation counter would repeat here
    assert len(set(first)) == 3 and len(set(second)) == 3
    assert not set(first) & set(second)
    assert {v.rsplit("-", 1)[0] for v in first}.isdisjoint({v.rsplit("-", 1)[0] for v in second})
