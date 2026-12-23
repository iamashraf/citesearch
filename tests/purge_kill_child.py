"""Child process for test_purge_kill: runs a purge that SIGKILLs itself at a seam, or starts fresh on the same dir and finishes the job."""

import json
import os
import signal
import sys
from pathlib import Path

import citesearch.index
from fastapi.testclient import TestClient

from citesearch.app import create_app
from citesearch.documents_purge import Purger
from citesearch.documents_startup import claim_index
from citesearch.documents_sweep import sweep
from citesearch.index_state import StateStore
from citesearch.routes.purge import get_purger
from tests.conftest import FakeCache
from tests.test_documents_commit import Embedder
from tests.test_ground import BODY
from tests.test_purge_auth import GROUND, PURGE, REQUEST, bearer, make_settings

mode, tmp_path, sha = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
citesearch.index.get_embeddings = lambda settings: Embedder()
settings = make_settings(tmp_path)
cache = FakeCache()
app = create_app(settings)
app.dependency_overrides[get_purger] = lambda: Purger(settings, cache=lambda: cache)
client = TestClient(app)


def purge():
    return client.post("/v1/documents/runbook-v1/purge", json={**REQUEST, "dry_run": False, "expected_record_sha256": sha}, headers=bearer(PURGE))


if mode == "kill":
    target, name = sys.argv[4], sys.argv[5]
    module, attr = target.rsplit(".", 1)
    seam = __import__(module, fromlist=[attr])
    setattr(seam, attr, lambda step: os.kill(os.getpid(), signal.SIGKILL) if step == name else None)
    purge()
    sys.exit(3)  # the seam never fired
claim_index(settings)
sweep(settings, StateStore(settings.index_dir), cache=lambda: cache)
swept = (StateStore(settings.index_dir).snapshot().documents.get("runbook-v1") or {}).get("purged", {}).get("stores")  # before any retry
retry = purge()
ground = client.post("/v1/ground", json={**BODY, "query": "restart worker script", "labels": ["public"], "max_items": 10, "include_superseded": True}, headers=bearer(GROUND))
print(json.dumps({"swept": swept, "status": retry.status_code, "stores": retry.json().get("stores"), "ground": ground.text}))
