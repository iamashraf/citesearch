from fastapi.testclient import TestClient

from citesearch.app import create_app
from tests.test_purge_auth import GROUND, bearer, make_settings


def capabilities(tmp_path, purge=True, **extra):
    settings = make_settings(tmp_path, purge="purge-token" if purge else None, **extra)
    return TestClient(create_app(settings)).get("/v1/capabilities", headers=bearer(GROUND)).json()


def test_a_provider_with_a_purge_token_declares_purge_and_its_limits(tmp_path):
    body = capabilities(tmp_path, backup_retention_days=35)

    assert body["supports"]["purge"] is True
    assert body["limits"]["purge_complete_days"] == 35 and body["limits"]["backup_retention_days"] == 35


def test_purge_complete_days_is_zero_without_backups(tmp_path):
    assert capabilities(tmp_path)["limits"]["purge_complete_days"] == 0


def test_the_retention_default_is_zero(tmp_path):
    assert capabilities(tmp_path)["limits"]["backup_retention_days"] == 0


def test_without_a_purge_token_nothing_about_purge_is_declared(tmp_path):
    body = capabilities(tmp_path, purge=False)

    assert "purge" not in body["supports"]
    assert "purge_complete_days" not in body["limits"] and "backup_retention_days" not in body["limits"]
