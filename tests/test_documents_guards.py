import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from citesearch.config import ProviderConfig, Settings
from citesearch.documents_startup import claim_index
from citesearch.index import IndexWriteError, build_index, load_index, prune_missing_docs_sources, remove_sources
from citesearch.index_state import get_store
from citesearch.seed import seed_if_needed
from tests.test_app import startup_stubs  # noqa: F401
from tests.test_ground_index import HashEmbeddings, _doc


def settings_for(tmp_path, **overrides) -> Settings:
    return Settings(
        generator=ProviderConfig(provider="ollama", model="llama3.1:8b"),
        judge=ProviderConfig(provider="anthropic", model="claude-sonnet-5-5", api_key="x"),
        index_dir=tmp_path / "index",
        **overrides,
    )


@pytest.fixture
def owned(tmp_path, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: HashEmbeddings())
    settings = settings_for(tmp_path)
    claim_index(settings)
    return settings


def test_an_owned_index_refuses_build_index_and_writes_nothing(owned):
    with pytest.raises(IndexWriteError, match="document API"):
        build_index([_doc("# T\n\nbody", "a", "public")], owned)

    assert load_index(owned)._collection.count() == 0


def test_an_owned_index_refuses_remove_sources_and_prune(owned):
    with pytest.raises(IndexWriteError):
        remove_sources({"a"}, owned)
    with pytest.raises(IndexWriteError):
        prune_missing_docs_sources(owned)


def test_an_owned_index_is_not_seeded_and_gets_no_marker(owned, monkeypatch, tmp_path):
    monkeypatch.setattr("citesearch.seed.dispatch", lambda source: pytest.fail("must not fetch a source"))
    seeds = tmp_path / "seed.yaml"
    seeds.write_text("- http://example.invalid/a\n")

    assert seed_if_needed(owned, seeds) == 0
    assert not (owned.index_dir / ".seeded").exists()


def test_an_index_without_a_state_file_is_still_written_by_build_index(tmp_path, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: HashEmbeddings())
    settings = settings_for(tmp_path)

    build_index([_doc("# T\n\nbody", "a", "public")], settings)

    assert load_index(settings)._collection.count() == 1


def test_documents_and_graph_together_are_refused_at_settings_load(tmp_path):
    with pytest.raises(ValidationError, match="GRAPH_ENABLED"):
        settings_for(tmp_path, documents_token_file=tmp_path / "t", graph_enabled=True, neo4j_password="a-unique-test-secret")


def test_claim_index_records_the_embeddings_backend_and_model_once(tmp_path):
    settings = settings_for(tmp_path)
    claim_index(settings)
    version = get_store(settings.index_dir).snapshot().index_version
    claim_index(settings)

    snapshot = get_store(settings.index_dir).snapshot()
    assert dict(snapshot.embeddings) == {"backend": "ollama", "model": "nomic-embed-text"}
    assert snapshot.index_version == version


@pytest.mark.parametrize("change", [{"ollama_embedding_model": "other-model"}, {"embeddings_backend": "huggingface"}])
def test_a_different_embeddings_backend_or_model_refuses_to_start(tmp_path, change):
    claim_index(settings_for(tmp_path))

    with pytest.raises(ValueError, match="embeddings"):
        claim_index(settings_for(tmp_path, **change))


@pytest.mark.usefixtures("startup_stubs")
def test_startup_with_a_documents_token_claims_the_index_and_does_not_seed(tmp_path, monkeypatch):
    from citesearch.app import create_app

    monkeypatch.setattr("citesearch.app.seed_if_needed", seed_if_needed)  # the real one, which must find the index claimed
    monkeypatch.setattr("citesearch.seed.dispatch", lambda source: pytest.fail("a provider that takes documents starts empty"))
    token = tmp_path / "documents.token"
    token.write_text("t\n")
    settings = settings_for(tmp_path, documents_token_file=token, serve_mode="provider")

    with TestClient(create_app(settings)):
        pass

    assert get_store(settings.index_dir).snapshot() is not None
    assert not (settings.index_dir / ".seeded").exists()


@pytest.mark.parametrize("leftover", [".generation", ".seeded"])
def test_claiming_an_index_a_full_mode_writer_already_used_is_refused(tmp_path, leftover):
    settings = settings_for(tmp_path)
    settings.index_dir.mkdir(parents=True)
    (settings.index_dir / leftover).write_text("1")

    with pytest.raises(ValueError, match="dedicated INDEX_DIR"):
        claim_index(settings)

    assert get_store(settings.index_dir).snapshot() is None
