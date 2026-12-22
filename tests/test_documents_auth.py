from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from citesearch.app import create_app
from citesearch.config import Settings
from citesearch.documents_startup import claim_index
from citesearch.security import assert_distinct_tokens

DOCS, GROUND = "documents-token", "ground-token"


def settings(tmp_path: Path, mode: str = "full", documents: str | None = DOCS, ground: str = GROUND) -> Settings:
    files = {}
    for name, token in (("documents", documents), ("ground", ground)):
        if token is not None:
            path = tmp_path / f"{name}.token"
            path.write_text(token + "\n")
            files[f"{name}_token_file"] = path
    return Settings(serve_mode=mode, index_dir=tmp_path / "index", **files)


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize("mode", ["full", "provider"])
def test_without_a_documents_token_the_routes_do_not_exist(tmp_path, mode):
    client = TestClient(create_app(settings(tmp_path, mode, documents=None)))

    assert client.get("/v1/documents/a", headers=bearer(DOCS)).status_code == 404
    assert client.get("/v1/documents", headers=bearer(DOCS)).status_code == 404


@pytest.mark.parametrize("mode", ["full", "provider"])
def test_the_documents_token_opens_the_documents_routes_in_both_modes(tmp_path, mode):
    owned = settings(tmp_path, mode)
    claim_index(owned)
    client = TestClient(create_app(owned))

    response = client.get("/v1/documents/a", headers=bearer(DOCS))

    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


@pytest.mark.parametrize("token", [GROUND, "nope", None])
def test_the_read_token_or_no_token_is_401_on_the_documents_routes(tmp_path, token):
    client = TestClient(create_app(settings(tmp_path)))

    response = client.get("/v1/documents/a", headers=bearer(token) if token else {})

    assert response.status_code == 401


def test_the_documents_token_is_401_on_the_ground_routes(tmp_path):
    client = TestClient(create_app(settings(tmp_path)))

    assert client.get("/v1/capabilities", headers=bearer(DOCS)).status_code == 401
    assert client.post("/v1/ground", json={}, headers=bearer(DOCS)).status_code == 401


def test_equal_ground_and_documents_tokens_refuse_to_start(tmp_path):
    with pytest.raises(ValueError, match="same secret"):
        assert_distinct_tokens(settings(tmp_path, documents=GROUND))
