"""A JSON body route reads only application/json: anything else is a form or text a page can send without a preflight."""

import pytest
from fastapi.testclient import TestClient

from citesearch.config import Settings, get_settings
from citesearch.deps import get_answerer, get_evaluator, get_job_store, get_source_validator
from citesearch.ingest import PathSecurityError

BODIES = [("/v1/ask", b'{"query": "hi"}'), ("/v1/evaluate", b"{}"), ("/v1/ingest", b'{"source": "a.md"}')]


@pytest.fixture
def client(app):
    def refuse(source):
        raise PathSecurityError("outside")

    def reached(*args, **kwargs):
        raise AssertionError("the handler ran on a body it should have refused")

    app.dependency_overrides[get_answerer] = lambda: reached
    app.dependency_overrides[get_evaluator] = lambda: reached
    app.dependency_overrides[get_job_store] = lambda: None
    app.dependency_overrides[get_source_validator] = lambda: refuse
    return TestClient(app)


@pytest.mark.usefixtures("open_roles")
@pytest.mark.parametrize(("path", "body"), BODIES)
@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded", "application/jsonx", "multipart/form-data", None])
def test_a_body_that_is_not_application_json_is_415(client, path, body, content_type):
    headers = {"Content-Type": content_type} if content_type else {}

    response = client.post(path, content=body, headers=headers)

    assert response.status_code == 415
    assert response.json()["error"] == "unsupported_media_type"
    assert response.json()["request_id"]


@pytest.mark.usefixtures("open_roles")
@pytest.mark.parametrize("content_type", ["application/json", "application/json; charset=utf-8", "Application/JSON"])
def test_application_json_with_a_charset_or_any_case_is_read(client, content_type):
    response = client.post("/v1/ingest", content=b'{"source": "a.md"}', headers={"Content-Type": content_type})

    assert response.json()["error"] == "path_not_allowed"


def test_the_token_is_checked_before_the_media_type(app, client, tmp_path):
    token_file = tmp_path / "write.token"
    token_file.write_text("write-secret")
    app.dependency_overrides[get_settings] = lambda: Settings(write_token_file=token_file)

    refused = client.post("/v1/ingest", content=b"{}", headers={"Content-Type": "text/plain"})
    allowed = client.post("/v1/ingest", content=b"{}", headers={"Content-Type": "text/plain", "Authorization": "Bearer write-secret"})

    assert (refused.status_code, allowed.status_code) == (401, 415)
