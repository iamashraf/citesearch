import logging

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from citesearch.config import Settings, get_settings
from citesearch.errors_http import HttpError, http_error_handler
from citesearch.security import Role, TokenSource, require

TOKEN = "s3cret-token"


def make_client(tmp_path, token: str | None = TOKEN) -> tuple[TestClient, Settings]:
    path = tmp_path / "ground_token"
    if token is not None:
        path.write_text(token + "\n")
    settings = Settings(ground_token_file=path)
    app = FastAPI()
    app.add_exception_handler(HttpError, http_error_handler)
    app.dependency_overrides[get_settings] = lambda: settings
    app.get("/guarded", dependencies=[Depends(require(Role.GROUND))])(lambda: {"ok": True})
    return TestClient(app), settings


def test_the_right_token_is_let_through(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.get("/guarded", headers={"Authorization": f"Bearer {TOKEN}"}).json() == {"ok": True}


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": f"Basic {TOKEN}"}, {"Authorization": TOKEN}])
def test_a_missing_or_wrong_credential_is_401_with_a_fixed_body(tmp_path, headers):
    client, _ = make_client(tmp_path)
    response = client.get("/guarded", headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert {k: v for k, v in response.json().items() if k != "request_id"} == {"error": "unauthorized"}
    assert response.json()["request_id"]


@pytest.mark.parametrize("token", [None, "", "  \n"])
def test_an_unconfigured_role_fails_closed_with_503(tmp_path, token):
    client, _ = make_client(tmp_path, token)
    response = client.get("/guarded", headers={"Authorization": f"Bearer {TOKEN}"})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "1"
    assert response.json()["error"] == "unavailable"


@pytest.mark.parametrize(
    "header", ["Bearer ", f"Bearer  {TOKEN}", f"Bearer {TOKEN} ", f"Bearer {TOKEN}x", "Bearer tök".encode(), "Bearer " + "a" * 200_000]
)
def test_a_malformed_authorization_header_is_401(tmp_path, header):
    client, _ = make_client(tmp_path)

    assert client.get("/guarded", headers={"Authorization": header}).status_code == 401


@pytest.mark.parametrize("scheme", ["bearer", "BEARER"])
def test_the_scheme_is_case_insensitive(tmp_path, scheme):
    client, _ = make_client(tmp_path)

    assert client.get("/guarded", headers={"Authorization": f"{scheme} {TOKEN}"}).status_code == 200


def test_a_role_with_no_file_setting_is_unconfigured():
    assert TokenSource(None).read() is None


def test_the_file_is_read_on_every_call_so_rotation_needs_no_restart(tmp_path):
    client, settings = make_client(tmp_path)
    settings.ground_token_file.write_text("rotated\n")
    assert client.get("/guarded", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 401
    assert client.get("/guarded", headers={"Authorization": "Bearer rotated"}).status_code == 200


def test_nothing_secret_reaches_the_logs(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    client, _ = make_client(tmp_path)
    client.get("/guarded", headers={"Authorization": "Bearer wrong-guess"})
    client.get("/guarded", headers={"Authorization": f"Bearer {TOKEN}"})
    assert "wrong-guess" not in caplog.text
    assert TOKEN not in caplog.text
