"""The protected routes document their error replies with the one shared body model."""

import pytest
from fastapi.testclient import TestClient

from citesearch.app import create_app
from citesearch.config import Settings

DOCUMENTED = {
    ("post", "/v1/ask"): {"401", "415", "422", "503"},
    ("post", "/v1/evaluate"): {"401", "415", "422", "503"},
    ("post", "/v1/ingest"): {"401", "415", "422", "503"},
    ("post", "/v1/index"): {"401", "503"},
    ("get", "/v1/jobs"): {"401", "422", "503"},
    ("get", "/v1/jobs/{job_id}"): {"401", "404", "503"},
}


@pytest.fixture(scope="module")
def schema():
    return TestClient(create_app(Settings(serve_mode="full"))).get("/openapi.json").json()


@pytest.mark.parametrize(("method", "path"), DOCUMENTED)
def test_each_protected_route_lists_its_error_statuses_with_the_shared_model(schema, method, path):
    responses = schema["paths"][path][method]["responses"]

    for status in DOCUMENTED[(method, path)]:
        assert responses[status]["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/ErrorBody"}, status


def test_the_error_model_matches_the_body_the_app_sends(schema):
    body = schema["components"]["schemas"]["ErrorBody"]

    assert set(body["properties"]) == {"error", "field", "retry_after_ms", "request_id"}
    assert body["required"] == ["error"]
