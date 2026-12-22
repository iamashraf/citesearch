import json

from starlette.requests import Request

from citesearch.errors_http import RETRY_MS, error_response, request_id


def make_request() -> Request:
    return Request({"type": "http", "headers": []})


def body(response) -> dict:
    return json.loads(response.body)


def test_the_body_is_just_the_error_when_nothing_else_is_given():
    response = error_response(401, "unauthorized")
    assert response.status_code == 401
    assert body(response) == {"error": "unauthorized"}
    assert "retry-after" not in response.headers


def test_field_and_request_id_are_added_when_given():
    assert body(error_response(422, "invalid", "abc", "query")) == {"error": "invalid", "field": "query", "request_id": "abc"}


def test_503_carries_retry_after_but_no_retry_after_ms():
    response = error_response(503, "unavailable")
    assert response.headers["retry-after"] == str(RETRY_MS // 1000)
    assert "retry_after_ms" not in body(response)


def test_429_carries_retry_after_header_and_ms():
    response = error_response(429, "overloaded")
    assert response.headers["retry-after"] == str(RETRY_MS // 1000)
    assert body(response)["retry_after_ms"] == RETRY_MS


def test_extra_headers_are_kept():
    assert error_response(401, "unauthorized", headers={"WWW-Authenticate": "Bearer"}).headers["www-authenticate"] == "Bearer"


def test_request_id_is_stable_within_a_request_and_differs_between_requests():
    first, second = make_request(), make_request()
    assert request_id(first) == request_id(first)
    assert request_id(first) != request_id(second)
