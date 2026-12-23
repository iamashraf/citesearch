"""The demo corpus over the real HTTP routes: three retained editions and one purged document."""
# ruff: noqa: F811  (imported fixtures are used as arguments)

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from citesearch.app import create_app
from citesearch.documents_commit import Committer
from citesearch.documents_purge import Purger
from citesearch.documents_startup import claim_index
from citesearch.routes.purge import get_purger
from tests.conftest import FakeCache
from tests.test_documents_crash import embedder  # noqa: F401
from tests.test_purge_auth import DOCS, GROUND, PURGE, REQUEST, bearer, make_settings

CORPUS = Path(__file__).parent.parent / "examples" / "demo_runbook"
LABELS = ["public", "verified"]
ZEROS = "0" * 64


class Demo:
    def __init__(self, tmp_path):
        self.settings = make_settings(tmp_path)
        claim_index(self.settings)
        app = create_app(self.settings)
        app.dependency_overrides[get_purger] = lambda: Purger(self.settings, cache=lambda: FakeCache())
        self.client = TestClient(app)

    def send(self, name, **extra):
        text = (CORPUS / f"{name}.md").read_text()
        body = {"text": text, "content_sha256": hashlib.sha256(text.encode()).hexdigest(), "labels": LABELS, **extra}
        return self.client.put(f"/v1/documents/{name}", json=body, headers=bearer(DOCS))

    def put(self, name, **extra):
        assert self.send(name, **extra).status_code == 202
        assert Committer(self.settings).commit_next().outcome == "committed"

    def runbooks(self, **extra):
        """The fake embedder ranks every document, so keep only the runbook editions."""
        return {doc for doc in self.ground("deploy script release", **extra) if doc.startswith("deploy-runbook")}

    def ground(self, query, **extra):
        body = {"query": query, "labels": LABELS, "deadline_ms": 2000, "max_items": 10, **extra}
        reply = self.client.post("/v1/ground", json=body, headers=bearer(GROUND))
        assert reply.status_code == 200
        return {item["document_id"] for item in reply.json()["evidence"]}

    def purge(self, document_id, **fields):
        return self.client.post(f"/v1/documents/{document_id}/purge", json={**REQUEST, "expected_record_sha256": ZEROS, **fields}, headers=bearer(PURGE))


@pytest.fixture
def demo(tmp_path, embedder):
    demo = Demo(tmp_path)
    demo.put("deploy-runbook-v1", effective_date="2025-01-01")
    demo.put("deploy-runbook-v2", effective_date="2025-06-01", supersedes=["deploy-runbook-v1"], keep_superseded=True)
    demo.put("deploy-runbook-v3", effective_date="2026-01-01", supersedes=["deploy-runbook-v2"], keep_superseded=True)
    demo.put("retired-pager-rota", effective_date="2025-01-01")
    return demo


ALL = {"deploy-runbook-v1", "deploy-runbook-v2", "deploy-runbook-v3"}


def test_default_ground_returns_only_v3(demo):
    assert demo.runbooks() == {"deploy-runbook-v3"}


def test_include_superseded_returns_the_older_editions(demo):
    assert demo.runbooks(include_superseded=True) == ALL


def test_as_of_between_v1_and_v2_returns_v1(demo):
    assert demo.runbooks(as_of="2025-03-01", include_superseded=True) == {"deploy-runbook-v1"}


def test_a_withdrawn_then_purged_document_stays_a_tombstone(demo):
    rota = "night pager rota alerts"
    assert "retired-pager-rota" in demo.ground(rota)
    assert demo.client.delete("/v1/documents/retired-pager-rota?reason=withdrawn", headers=bearer(DOCS)).json()["state"] == "withdrawn"

    dry = demo.purge("retired-pager-rota", dry_run=True)
    assert (dry.status_code, dry.json()["state"]) == (200, "withdrawn")
    done = demo.purge("retired-pager-rota", dry_run=False)
    assert (done.status_code, set(done.json()["stores"].values())) == (200, {"erased"})

    for extra in ({}, {"include_superseded": True}, {"as_of": "2025-03-01"}):
        assert "retired-pager-rota" not in demo.ground(rota, **extra)
    assert demo.runbooks() == {"deploy-runbook-v3"}  # the runbook editions are untouched
    gone = demo.client.get("/v1/documents/retired-pager-rota", headers=bearer(DOCS))
    assert (gone.status_code, gone.json()["error"]) == (410, "purged")
    put = demo.send("retired-pager-rota", effective_date="2025-01-01")
    assert (put.status_code, put.json()["error"]) == (409, "purged")
