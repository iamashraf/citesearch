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


def warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "citesearch.security" and r.levelno == logging.WARNING]


def call_twice(tmp_path, caplog, token=None, prepare=None):
    client, settings = make_client(tmp_path, token)
    if prepare:
        prepare(settings.ground_token_file)
    for _ in range(2):
        assert client.get("/guarded", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 503
    return warnings(caplog)


def test_a_missing_token_file_is_logged_once_with_its_state(tmp_path, caplog):
    assert call_twice(tmp_path, caplog) == ["ground token file is missing; the role answers 503"]


def test_a_blank_token_file_is_logged_once(tmp_path, caplog):
    assert call_twice(tmp_path, caplog, token=" ") == ["ground token file is blank; the role answers 503"]


def test_a_directory_in_place_of_the_token_file_is_logged_once(tmp_path, caplog):
    assert call_twice(tmp_path, caplog, prepare=lambda path: path.mkdir()) == ["ground token file is a directory; the role answers 503"]


def test_an_unreadable_token_file_is_logged_with_the_exception_class_only(tmp_path, caplog, monkeypatch):
    def deny(self):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr("pathlib.Path.read_bytes", deny)

    logged = call_twice(tmp_path, caplog, token=TOKEN)

    assert logged == ["ground token file is unreadable (PermissionError); the role answers 503"]
    assert str(tmp_path) not in caplog.text


def test_a_role_with_no_file_setting_logs_nothing(caplog):
    TokenSource(None, Role.GROUND).read()

    assert warnings(caplog) == []


def test_a_new_state_is_logged_again(tmp_path, caplog):
    client, settings = make_client(tmp_path, None)
    client.get("/guarded")
    settings.ground_token_file.write_text("")
    client.get("/guarded")

    assert len(warnings(caplog)) == 2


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


def test_a_role_that_recovers_and_fails_again_is_logged_again(tmp_path, caplog):
    client, settings = make_client(tmp_path, None)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    client.get("/guarded", headers=headers)
    settings.ground_token_file.write_text(TOKEN)
    assert client.get("/guarded", headers=headers).status_code == 200
    settings.ground_token_file.unlink()
    client.get("/guarded", headers=headers)

    assert warnings(caplog) == ["ground token file is missing; the role answers 503"] * 2


def test_a_shared_secret_is_logged_once_per_episode_and_again_after_a_fix(tmp_path, caplog):
    client, settings = make_client(tmp_path)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    settings.api_token_file = tmp_path / "api_token"

    def clash(on: bool) -> None:
        settings.api_token_file.write_text(TOKEN if on else "another-secret")

    clash(True)
    client.get("/guarded", headers=headers)
    client.get("/guarded", headers=headers)
    clash(False)
    assert client.get("/guarded", headers=headers).status_code == 200
    clash(True)
    client.get("/guarded", headers=headers)

    assert len(warnings(caplog)) == 2
