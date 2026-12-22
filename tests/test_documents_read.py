import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from citesearch.config import get_settings
from citesearch.documents_record import DocumentPut, build_record
from citesearch.documents_rows import row_documents
from citesearch.index import get_index_version, list_labels, list_sources, load_index
from citesearch.index_state import get_store
from tests.test_documents_record import body as put_body
from tests.test_documents_record import sha
from tests.test_ground import AUTH, BODY, TOKEN, make_settings
from tests.test_ground_index import HashEmbeddings

QUERY = {**BODY, "query": "late payment fee", "max_items": 5}


def record(document_id="fees", text="# Fees\n\nThe late payment fee is 12 pounds.\n", **overrides):
    put = DocumentPut.model_validate({**put_body(), "text": text, "content_sha256": sha(text), "labels": ["public"], **overrides})
    return build_record(document_id, put, make_settings())


@pytest.fixture
def owned(tmp_path, monkeypatch, dependency_overrides):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: HashEmbeddings())
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    settings = make_settings(index_dir=tmp_path / "index", rerank_enabled=False, docs_dir=tmp_path, ground_token_file=token_file)
    dependency_overrides[get_settings] = lambda: settings
    return settings


def put_rows(settings, rec, token):
    ids, docs = row_documents(rec, token, settings.ollama_embedding_model)
    load_index(settings).add_documents(docs, ids=ids)


def go_live(settings, rec, token, **extra):
    with get_store(settings.index_dir).transaction() as draft:
        entry = draft.documents.setdefault(rec.id, {})
        entry["live"] = {"token": token, "revision": rec.revision, "labels": list(rec.labels), **extra}
        entry.pop("pending", None)
        draft.bump()


def ask(app):
    return TestClient(app, headers=AUTH).post("/v1/ground", json=QUERY).json()


def test_a_live_document_is_served_with_its_put_id_as_document_id(app, owned):
    rec = record()
    put_rows(owned, rec, "t1")
    go_live(owned, rec, "t1")

    reply = ask(app)

    assert reply["status"] == "found"
    (item,) = reply["evidence"]
    assert item["document_id"] == "fees"
    assert item["id"] == "citesearch:fees@r1#0"
    assert item["title"] == "Fees"
    assert item["labels"] == ["public"]
    assert item["effective_date"] == "2026-01-01"
    assert item["superseded_by"] is None
    assert item["text"] == "The late payment fee is 12 pounds."
    assert reply["index_version"] == get_index_version(owned)


def test_rows_of_a_pending_revision_stay_hidden_until_it_goes_live(app, owned):
    old, new = record(), record(text="# Fees\n\nThe late payment fee is 20 pounds.\n", revision=2)
    put_rows(owned, old, "t1")
    go_live(owned, old, "t1")
    put_rows(owned, new, "t2")

    assert [i["text"] for i in ask(app)["evidence"]] == ["The late payment fee is 12 pounds."]

    go_live(owned, new, "t2")
    assert [i["text"] for i in ask(app)["evidence"]] == ["The late payment fee is 20 pounds."]


def test_a_document_with_no_live_token_is_hidden_whether_orphan_or_withdrawn(app, owned):
    orphan, withdrawn = record("orphan"), record("gone")
    put_rows(owned, orphan, "t1")
    put_rows(owned, withdrawn, "t2")
    with get_store(owned.index_dir).transaction() as draft:
        draft.documents["gone"] = {"tombstone": {"withdrawn_at": "2026-01-01T00:00:00+00:00", "revision": 1}}
        draft.bump()

    assert ask(app)["status"] == "none"


def test_two_tokens_of_one_id_never_collide_in_the_merge(app, owned):
    first, second = record(), record(text="# Fees\n\nThe late payment fee is 12 pounds.\n\nSecond.\n", revision=2)
    put_rows(owned, first, "t1")
    put_rows(owned, second, "t2")
    go_live(owned, second, "t2")

    items = ask(app)["evidence"]

    assert len({i["id"] for i in items}) == len(items)
    assert {i["id"].split("#")[0] for i in items} == {"citesearch:fees@r2"}


def test_the_label_rule_still_applies_to_live_rows(app, owned):
    rec = record(labels=["staff"])
    put_rows(owned, rec, "t1")
    go_live(owned, rec, "t1")

    assert ask(app)["status"] == "none"


def test_capabilities_labels_come_from_live_records_without_touching_the_index(app, owned, monkeypatch):
    live = record("a", labels=["public", "verified"])
    go_live(owned, live, "t1", labels=["public", "verified"])
    with get_store(owned.index_dir).transaction() as draft:
        draft.documents["b"] = {"pending": {"token": "t2", "labels": ["secret"]}}
        draft.mark()
    monkeypatch.setattr("citesearch.index.load_index", lambda settings: pytest.fail("capabilities must not read the index"))

    assert list_labels(owned) == ["public", "verified"]


def test_the_source_list_of_the_ask_path_hides_rows_that_are_not_live(owned):
    live, other = record("a"), record("b")
    put_rows(owned, live, "t1")
    put_rows(owned, other, "t2")
    go_live(owned, live, "t1")

    assert list_sources(owned, frozenset({"public"})) == ["urn:citesearch:doc:a"]


def test_rows_of_other_writers_keep_showing_in_an_index_with_a_state_file(owned):
    load_index(owned).add_documents(
        [Document(page_content="plain", metadata={"source": "x.md", "source_doc_id": "x", "chunk_index": 0, "labels": "public"})], ids=["x:1"]
    )
    go_live(owned, record(), "t1")

    assert list_sources(owned, frozenset({"public"})) == ["x.md"]
