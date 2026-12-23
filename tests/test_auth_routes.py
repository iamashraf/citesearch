import logging
import uuid

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from citesearch.answer import AnswerResult
from citesearch.app import create_app
from citesearch.config import Settings
from citesearch.deps import get_answerer, get_evaluator, get_job_store, get_publisher, get_source_validator
from citesearch.security import Role, assert_distinct_tokens, require
from tests.test_ingest_routes import FakePublisher, FakeStore

JOB = f"/v1/jobs/{uuid.uuid4()}"
ROUTES = [
    ("post", "/v1/ask", Role.API),
    ("post", "/v1/evaluate", Role.API),
    ("get", "/v1/jobs", Role.API),
    ("get", JOB, Role.API),
    ("post", "/v1/ingest", Role.WRITE),
    ("post", "/v1/index", Role.WRITE),
    ("post", "/v1/ground", Role.GROUND),
    ("get", "/v1/capabilities", Role.GROUND),
]
APP_ROUTES = [route for route in ROUTES if route[2] is not Role.GROUND]
QUERY = "zebra-quartz-secret"
ROLES_BY_ROUTE = {  # the table in USAGE.md
    ("POST", "/v1/ask"): Role.API,
    ("POST", "/v1/evaluate"): Role.API,
    ("GET", "/v1/jobs"): Role.API,
    ("GET", "/v1/jobs/{job_id}"): Role.API,
    ("POST", "/v1/ingest"): Role.WRITE,
    ("POST", "/v1/index"): Role.WRITE,
    ("POST", "/v1/ground"): Role.GROUND,
    ("GET", "/v1/capabilities"): Role.GROUND,
}


def api_routes(routes):
    """Every APIRoute, looking inside the routers the app includes."""
    for route in routes:
        if isinstance(route, APIRoute):
            yield route
        elif hasattr(route, "original_router"):
            yield from api_routes(route.original_router.routes)


def guard_roles(app) -> dict[tuple[str, str], list[Role]]:
    """The require(role) checks each route the app mounts carries, hidden from the schema or not."""
    checks = {require(role): role for role in Role}
    return {
        (method, route.path): [checks[d.call] for d in route.dependant.dependencies if d.call in checks]
        for route in api_routes(app.routes)
        for method in route.methods
    }


@pytest.mark.parametrize("serve_mode", ["full", "provider"])
def test_every_v1_route_the_app_mounts_carries_exactly_its_documented_role(serve_mode):
    guards = guard_roles(create_app(Settings(serve_mode=serve_mode)))
    mounted = {route for route in guards if route[1].startswith("/v1/")}

    assert {route: guards[route] for route in mounted} == {route: [ROLES_BY_ROUTE[route]] for route in mounted}
    assert mounted == (set(ROLES_BY_ROUTE) if serve_mode == "full" else {r for r, role in ROLES_BY_ROUTE.items() if role is Role.GROUND})


class Secured:
    """An app with a token file per role, and fakes for every collaborator behind the app routes."""

    def __init__(self, tmp_path):
        self.tokens = {role: f"{role.value}-token-{uuid.uuid4().hex}" for role in Role}
        files = {}
        for role, token in self.tokens.items():
            files[f"{role.value}_token_file"] = tmp_path / role.value
            files[f"{role.value}_token_file"].write_text(token + "\n")
        self.settings = Settings(**files)
        self.files = files
        self.app = create_app(self.settings)
        for dependency, fake in {
            get_job_store: FakeStore(), get_publisher: FakePublisher(), get_source_validator: lambda source: None,
            get_answerer: lambda *a, **k: AnswerResult(text="ok", citations=[]), get_evaluator: lambda *a, **k: [],
        }.items():
            self.app.dependency_overrides[dependency] = lambda fake=fake: fake
        self.client = TestClient(self.app)

    def call(self, method, path, token=None, **kwargs):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return getattr(self.client, method)(path, headers=headers, **kwargs)

    def unconfigure(self, role):
        self.files[f"{role.value}_token_file"].write_text("")


@pytest.fixture
def secured(tmp_path):
    return Secured(tmp_path)


@pytest.mark.parametrize("method, path, role", ROUTES)
def test_no_credential_is_401_with_a_fixed_body(secured, method, path, role):
    response = secured.call(method, path)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert {k: v for k, v in response.json().items() if k != "request_id"} == {"error": "unauthorized"}


@pytest.mark.parametrize("method, path, role", ROUTES)
def test_a_wrong_token_is_401(secured, method, path, role):
    assert secured.call(method, path, "not-the-token").status_code == 401


@pytest.mark.parametrize("method, path, role", ROUTES)
def test_a_token_never_authorises_another_role(secured, method, path, role):
    for other in Role:
        if other is not role:
            expected = 403 if other is Role.PURGE else 401  # rev 8: the purge token is refused, not unknown
            assert secured.call(method, path, secured.tokens[other]).status_code == expected, other


@pytest.mark.parametrize("method, path, role", ROUTES)
def test_a_role_with_no_usable_token_fails_closed_with_503(secured, method, path, role):
    secured.unconfigure(role)

    response = secured.call(method, path, secured.tokens[role])

    assert response.status_code == 503
    assert response.headers["retry-after"] == "1"
    assert {k: v for k, v in response.json().items() if k != "request_id"} == {"error": "unavailable"}


EXPECTED = {
    ("post", "/v1/ask"): (200, {"json": {"query": "q"}}),
    ("post", "/v1/evaluate"): (200, {"json": {}}),
    ("get", "/v1/jobs"): (200, {}),
    ("get", JOB): (404, {}),  # the fake store holds no such job, so a 404 means the check passed
    ("post", "/v1/ingest"): (202, {"json": {"source": "a.pdf"}}),
    ("post", "/v1/index"): (202, {}),
}


@pytest.mark.parametrize("method, path, role", APP_ROUTES)
def test_the_right_token_passes_the_check(secured, method, path, role):
    status, kwargs = EXPECTED[(method, path)]

    assert secured.call(method, path, secured.tokens[role], **kwargs).status_code == status


def test_auth_is_checked_before_the_body_is_validated(secured):
    assert secured.call("post", "/v1/ask", "nope", json={"query": ""}).status_code == 401
    assert secured.call("post", "/v1/ask", secured.tokens[Role.API], json={"query": ""}).status_code == 422


BODY_ROUTES = [("/v1/ask", Role.API), ("/v1/evaluate", Role.API), ("/v1/ingest", Role.WRITE)]


@pytest.mark.parametrize("path, role", BODY_ROUTES)
def test_auth_is_checked_before_a_malformed_json_body_is_parsed(secured, path, role):
    def post(token=None):
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}
        return secured.client.post(path, content=b"{bad", headers=headers)

    assert post().status_code == 401
    assert post("nope").status_code == 401
    with_token = post(secured.tokens[role])
    assert with_token.status_code == 422
    assert with_token.json()["error"] == "invalid"
    assert with_token.json()["field"] == "body"


def test_a_rotated_token_file_takes_effect_without_a_restart(secured):
    old = secured.tokens[Role.API]
    secured.files["api_token_file"].write_text("rotated")

    assert secured.call("get", "/v1/jobs", old).status_code == 401
    assert secured.call("get", "/v1/jobs", "rotated").status_code == 200


@pytest.mark.parametrize("path", ["/health", "/healthz"])
def test_the_liveness_probes_stay_open(secured, path):
    assert secured.call("get", path).status_code == 200


def test_neither_the_query_nor_a_token_reaches_the_logs(secured, caplog):
    caplog.set_level(logging.DEBUG)

    secured.call("post", "/v1/ask", "wrong-guess-token", json={"query": QUERY})
    secured.call("post", "/v1/ask", secured.tokens[Role.API], json={"query": QUERY})
    secured.call("post", "/v1/ingest", secured.tokens[Role.API], json={"source": QUERY})

    assert QUERY not in caplog.text
    assert "wrong-guess-token" not in caplog.text
    assert not any(token in caplog.text for token in secured.tokens.values())


def test_two_roles_holding_the_same_secret_are_refused_at_startup(secured):
    secured.files["write_token_file"].write_text(secured.tokens[Role.API])

    with pytest.raises(ValueError, match="API.*WRITE|WRITE.*API"):
        assert_distinct_tokens(secured.settings)
    with pytest.raises(ValueError), TestClient(create_app(secured.settings)):
        pass


def test_a_rotation_that_makes_two_roles_share_a_secret_fails_both_closed(secured, caplog):
    shared = secured.tokens[Role.API]
    secured.files["ground_token_file"].write_text(shared)

    assert secured.call("get", "/v1/jobs", shared).status_code == 503
    assert secured.call("get", "/v1/capabilities", shared).status_code == 503
    assert secured.call("post", "/v1/ingest", secured.tokens[Role.WRITE], json={"source": "a.pdf"}).status_code == 202
    assert [r.getMessage() for r in caplog.records if "shares a secret" in r.getMessage()] == [
        "api token file shares a secret with another role; the role answers 503",
        "ground token file shares a secret with another role; the role answers 503",
    ]
    assert shared not in caplog.text


def test_the_startup_check_never_prints_the_secret(secured):
    secured.files["write_token_file"].write_text(secured.tokens[Role.API])

    with pytest.raises(ValueError) as error:
        assert_distinct_tokens(secured.settings)

    assert secured.tokens[Role.API] not in str(error.value)


def test_unconfigured_roles_do_not_count_as_equal(secured):
    secured.unconfigure(Role.API)
    secured.unconfigure(Role.WRITE)

    assert_distinct_tokens(secured.settings)


@pytest.mark.parametrize("credential", [None, "not-the-token"])
def test_a_caller_without_the_token_cannot_learn_that_two_roles_share_a_secret(secured, caplog, credential):
    shared = secured.tokens[Role.API]
    secured.files["ground_token_file"].write_text(shared)

    response = secured.call("get", "/v1/jobs", credential)

    assert response.status_code == 401
    assert "shares a secret" not in caplog.text
