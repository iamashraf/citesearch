"""Visibility of retained editions. An API document's rows say superseded_by "" , so the state file alone decides whether a default request may see it."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from citesearch import retrieve as retrieve_module
from citesearch.access import servable
from citesearch.bm25_index import ChromaReadError
from citesearch.config import get_settings
from citesearch.index import list_sources, load_index
from citesearch.index_state import get_store
from citesearch.retrieve import retrieve
from tests.test_documents_read import ask, go_live, put_rows, record
from tests.test_ground import AUTH, BODY, TOKEN, make_settings
from tests.test_ground_index import HashEmbeddings

OLD = "# Fees\n\nThe late payment fee is 12 pounds.\n"
NEW = "# Fees\n\nThe late payment fee is 20 pounds.\n"
RETAINED = {"superseded_by": "fees-2026", "valid_until": "2026-01-01", "superseded_index_version": "e-2"}


@pytest.fixture
def owned(tmp_path, monkeypatch, dependency_overrides):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: HashEmbeddings())
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN)
    settings = make_settings(index_dir=tmp_path / "index", rerank_enabled=False, docs_dir=tmp_path, ground_token_file=token_file)
    dependency_overrides[get_settings] = lambda: settings
    return settings


def two_editions(settings, **old_extra):
    """fees-2025 retained by fees-2026; both live, both with rows whose own metadata says superseded_by ''."""
    old, new = record("fees-2025", OLD), record("fees-2026", NEW)
    for rec, token in ((old, "t1"), (new, "t2")):
        put_rows(settings, rec, token)
    go_live(settings, old, "t1", **(RETAINED if old_extra is None else {**RETAINED, **old_extra}))
    go_live(settings, new, "t2")


def ids(reply):
    return {item["document_id"] for item in reply["evidence"]}


def post(app, **extra):
    return TestClient(app, headers=AUTH).post("/v1/ground", json={**BODY, "query": "late payment fee", "max_items": 5, **extra}).json()


def test_a_default_request_never_returns_a_retained_edition(app, owned):  # E-04, E-10
    two_editions(owned)

    assert ids(ask(app)) == {"fees-2026"}
    assert ids(post(app, include_superseded=False)) == {"fees-2026"}


def test_include_superseded_returns_both_with_the_state_fields(app, owned):  # E-05
    two_editions(owned)

    items = {item["document_id"]: item for item in post(app, include_superseded=True)["evidence"]}

    assert set(items) == {"fees-2025", "fees-2026"}
    assert items["fees-2025"]["superseded_by"] == "fees-2026"
    assert items["fees-2025"]["valid_until"] == "2026-01-01"
    assert items["fees-2026"]["superseded_by"] is None
    assert items["fees-2026"]["valid_until"] is None


def test_the_successor_withdrawn_does_not_bring_the_old_edition_back(app, owned):  # E-22
    two_editions(owned)
    with get_store(owned.index_dir).transaction() as draft:
        draft.documents["fees-2026"] = {"tombstone": {"withdrawn_at": "2026-02-01T00:00:00+00:00", "withdrawn_index_version": "e-3", "revision": 1}}
        draft.bump()

    assert post(app)["status"] == "none"
    assert ids(post(app, include_superseded=True)) == {"fees-2025"}


def test_servable_alone_keeps_a_retained_edition_off_ground_without_the_pre_rank_filter(app, owned, monkeypatch):  # the state check is not guarded by hidden_ids alone
    monkeypatch.setattr(retrieve_module, "hidden_ids", lambda retained, include_superseded: frozenset())
    two_editions(owned)

    assert ids(post(app)) == {"fees-2026"}
    assert ids(post(app, include_superseded=True)) == {"fees-2025", "fees-2026"}


@pytest.mark.parametrize("broken", ["vector", "bm25"])
def test_each_search_side_alone_honours_the_state(owned, monkeypatch, broken):
    two_editions(owned)
    if broken == "vector":
        monkeypatch.setattr(retrieve_module, "load_index", lambda settings: (_ for _ in ()).throw(RuntimeError("down")))
    else:
        monkeypatch.setattr(retrieve_module, "bm25_score", lambda *a, **k: (_ for _ in ()).throw(ChromaReadError()))

    default = retrieve("late payment fee", owned, k=5)
    past = retrieve("late payment fee", owned, k=5, include_superseded=True)

    assert {c.metadata["doc_id"] for c in default} == {"fees-2026"}
    assert {c.metadata["doc_id"] for c in past} == {"fees-2025", "fees-2026"}


def test_a_retained_edition_is_gated_by_its_own_labels(app, owned):
    old, new = record("fees-2025", OLD, labels=["verified"]), record("fees-2026", NEW, labels=["verified"])
    put_rows(owned, old, "t1")
    put_rows(owned, new, "t2")
    go_live(owned, old, "t1", **RETAINED)
    go_live(owned, new, "t2")

    assert post(app, include_superseded=True)["status"] == "none"
    assert ids(post(app, include_superseded=True, labels=["public", "verified"])) == {"fees-2025", "fees-2026"}


def test_the_ask_path_source_list_hides_retained_editions_by_default(owned):
    two_editions(owned)

    assert list_sources(owned, frozenset({"public"})) == ["urn:citesearch:doc:fees-2026"]
    assert list_sources(owned, frozenset({"public"}), include_superseded=True) == ["urn:citesearch:doc:fees-2025", "urn:citesearch:doc:fees-2026"]


def row(**meta) -> Document:
    return Document(page_content="x", metadata={"labels": "public", **meta})


def test_state_and_row_metadata_never_disagree_open(owned):
    public = frozenset({"public"})
    api = {"doc_id": "a", "doc_token": "t"}
    live = {"a": "t"}
    # folder document: its row metadata decides
    assert servable(row(superseded_by="new.md"), public, None, None, False) is False
    assert servable(row(superseded_by="new.md"), public, None, None, True) is True
    assert servable(row(), public, None, None, False) is True
    # API document: state says retained, row says current
    assert servable(row(**api, superseded_by=""), public, live, {"a": {}}, False) is False
    # API document: row says superseded, state says current -> still hidden (fail closed)
    assert servable(row(**api, superseded_by="b"), public, live, {}, False) is False
    # API document, nothing known: state-less index or wrong token never shows
    assert servable(row(**api), public, None, None, True) is False
    assert servable(row(**api), public, {"a": "other"}, {}, True) is False
    assert servable(row(**api), public, live, {}, False) is True


class Pool(Embeddings):
    """Old editions and the query sit on one axis, the current edition on another, so every old row outranks it."""

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] if "OLDEDITION" in t else [0.0, 1.0, 0.0] for t in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


def test_sixty_retained_near_duplicates_cannot_crowd_out_the_current_edition(owned, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: Pool())
    settings = owned.model_copy(update={"candidate_pool_size": 5})
    current = record("fees-now", "# Fees\n\nThe late payment fee is 20 pounds.\n")
    put_rows(settings, current, "tc")
    go_live(settings, current, "tc")
    hidden = set()
    for n in range(60):
        old = record(f"fees-{n}", f"# Fees\n\nOLDEDITION late payment fee late payment fee {n}.\n")
        put_rows(settings, old, f"t{n}")
        go_live(settings, old, f"t{n}", superseded_by="fees-now", valid_until="2026-01-01")
        hidden.add(f"fees-{n}")
    load_index(settings).add_documents(
        [Document(page_content="# Folder\n\nlate payment fee in a folder", metadata={"source": "f.md", "source_doc_id": "f", "chunk_index": 0, "labels": "public"})], ids=["f:0"]
    )
    seen = []
    real = retrieve_module.hybrid_merge

    def spy(vector_hits, bm25_hits, alpha):
        seen.extend(doc.metadata.get("doc_id") for doc, _ in [*vector_hits, *bm25_hits])
        return real(vector_hits, bm25_hits, alpha)

    monkeypatch.setattr(retrieve_module, "hybrid_merge", spy)

    got = retrieve("late payment fee", settings, k=3)

    assert not hidden & set(seen), "a hidden edition reached the ranker"
    assert "fees-now" in {c.metadata.get("doc_id") for c in got}
    assert "f" in {c.metadata.get("source_doc_id") for c in retrieve("late payment fee folder", settings, k=10)}  # a row with no doc_id survives the pre-rank filter
    assert len(got) <= 3
    assert not hidden & {c.metadata.get("doc_id") for c in got}


def test_a_folder_row_survives_the_vector_pre_filter_with_the_keyword_side_down(owned, monkeypatch):
    two_editions(owned)
    load_index(owned).add_documents(
        [Document(page_content="# Folder\n\nlate payment fee in a folder", metadata={"source": "f.md", "source_doc_id": "f", "chunk_index": 0, "labels": "public"})], ids=["f:0"]
    )
    monkeypatch.setattr(retrieve_module, "bm25_score", lambda *a, **k: (_ for _ in ()).throw(ChromaReadError()))

    got = {c.metadata["source_doc_id"] for c in retrieve("late payment fee", owned, k=10)}

    assert "f" in got and "fees-2026" in got and "fees-2025" not in got


def test_a_folder_document_with_superseded_by_and_no_valid_until_is_only_served_on_request_with_a_null_date(app, owned):  # E-38
    two_editions(owned)
    load_index(owned).add_documents(
        [Document(page_content="# Folder\n\nlate payment fee in a folder", metadata={"source": "f.md", "source_doc_id": "f", "chunk_index": 0, "labels": "public", "superseded_by": "fees-2026"})], ids=["f:0"]
    )

    assert "f.md" not in ids(post(app))
    items = {item["document_id"]: item for item in post(app, include_superseded=True)["evidence"]}
    assert "f.md" in items and items["f.md"]["superseded_by"] == "fees-2026" and items["f.md"]["valid_until"] is None


def test_the_answer_cache_key_splits_on_include_superseded_and_on_the_index_generation(owned):
    from citesearch.answer import _doc_cache_key

    two_editions(owned)
    first = _doc_cache_key("q", 5, owned, "q", frozenset({"public"}), False)
    assert first != _doc_cache_key("q", 5, owned, "q", frozenset({"public"}), True)
    with get_store(owned.index_dir).transaction() as draft:
        draft.bump()
    assert first != _doc_cache_key("q", 5, owned, "q", frozenset({"public"}), False)


def test_the_answer_cache_key_differs_for_a_rebuilt_data_dir_at_the_same_generation(owned, tmp_path):  # M5
    from citesearch.answer import _doc_cache_key

    two_editions(owned)
    rebuilt = owned.model_copy(update={"index_dir": tmp_path / "rebuilt"})  # a wiped dir: a new epoch, the same generation count
    two_editions(rebuilt)
    assert get_store(owned.index_dir).snapshot().generation == get_store(rebuilt.index_dir).snapshot().generation

    assert _doc_cache_key("q", 5, owned, "q", frozenset({"public"}), False) != _doc_cache_key("q", 5, rebuilt, "q", frozenset({"public"}), False)


READ_CALLS = r"similarity_search|get_all_chunks|get_chunks_by_refs|bm25_score|get_bm25_index|\.get\(\s*(where|include)"
READERS = {"index.py", "bm25_index.py", "retrieve.py", "graph_retrieve.py", "app.py"}  # each filters its rows through servable or builds the keyword index it reads


def test_only_known_modules_read_rows_so_a_new_read_path_has_to_be_reviewed():
    readers = {path.name for path in SRC.glob("*.py") if re.search(READ_CALLS, path.read_text()) and not path.name.startswith("documents_")}

    assert readers <= READERS, readers - READERS
    assert "servable" in (SRC / "retrieve.py").read_text() and "servable" in (SRC / "index.py").read_text()


SRC = Path(__file__).resolve().parent.parent / "src" / "citesearch"


def test_every_servable_and_hidden_ids_call_passes_as_of_so_a_new_reader_cannot_drop_it():
    import ast

    missing = []
    for path in sorted(SRC.rglob("*.py")):
        for call in (n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Call)):
            name = getattr(call.func, "id", None)
            if name in ("servable", "hidden_ids") and "as_of" not in ast.unparse(call):
                missing.append(f"{path.name}:{call.lineno}")
    assert missing == [], missing


def test_the_source_list_follows_as_of(owned):
    old, new = record("fees-2025", OLD, effective_date="2025-01-01"), record("fees-2026", NEW, effective_date="2026-01-01")
    for rec, token in ((old, "t1"), (new, "t2")):
        put_rows(owned, rec, token)
    go_live(owned, old, "t1", **RETAINED)
    go_live(owned, new, "t2")

    assert list_sources(owned, frozenset({"public"}), as_of="2025-06-01") == ["urn:citesearch:doc:fees-2025"]
    assert list_sources(owned, frozenset({"public"}), True, as_of="2026-06-01") == ["urn:citesearch:doc:fees-2026"]


def test_no_read_path_decides_visibility_outside_access_py():
    """One function decides. A module that calls the older helpers or reads superseded_by from a row itself has bypassed it."""
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name in ("access.py", "ingest.py"):  # ingest writes the folder rows' metadata
            continue
        text = path.read_text()
        if re.search(r"\b(visible|published)\(", text) or re.search(r"meta(data)?\.get\([\"']superseded_by[\"']\)", text):
            offenders.append(path.name)
    assert offenders == [], offenders
