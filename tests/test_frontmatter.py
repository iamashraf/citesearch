import pytest

from citesearch.config import get_settings
from citesearch.index import chunk_documents
from citesearch.ingest import load_text

FM = (
    "---\naudience: verified\nlabels: [hr, eu]\neffective_date: 2026-01-15\n"
    "superseded_by: new.md\ntags: [a, b]\n---\n# Title\n\nBody text here.\n"
)


@pytest.fixture(autouse=True)
def _fresh_settings(monkeypatch):
    monkeypatch.delenv("DEFAULT_DOC_LABELS", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_frontmatter_parsed_and_stripped(tmp_path):
    p = tmp_path / "a.md"
    p.write_text(FM)
    (doc,) = load_text(p)
    assert doc.metadata["audience"] == "verified"
    assert doc.metadata["labels"] == "eu|hr|verified"
    assert doc.metadata["effective_date"] == "2026-01-15"
    assert doc.metadata["superseded_by"] == "new.md"
    assert "audience" not in doc.page_content
    assert doc.page_content.startswith("# Title")


def test_no_frontmatter_has_empty_labels(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("# T\n\nbody\n")
    (doc,) = load_text(p)
    assert doc.metadata["labels"] == ""
    assert doc.metadata["audience"] == ""
    assert doc.metadata["effective_date"] == ""
    assert doc.metadata["superseded_by"] == ""


def test_default_doc_labels_applies_when_no_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("DEFAULT_DOC_LABELS", "public")
    get_settings.cache_clear()
    plain = tmp_path / "a.md"
    plain.write_text("body\n")
    labelled = tmp_path / "b.md"
    labelled.write_text("---\naudience: verified\n---\nbody\n")
    assert load_text(plain)[0].metadata["labels"] == "public"
    assert load_text(labelled)[0].metadata["labels"] == "verified"


def test_txt_frontmatter_parsed(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("---\naudience: verified\n---\nhello\n")
    (doc,) = load_text(p)
    assert doc.metadata["labels"] == "verified"
    assert doc.page_content == "hello"


@pytest.mark.parametrize("raw", ["---\naudience: [unclosed\n---\nbody\n", "---\n- a\n- b\n---\nbody\n"])
def test_malformed_frontmatter_unchanged_and_fails_closed(tmp_path, monkeypatch, raw):
    monkeypatch.setenv("DEFAULT_DOC_LABELS", "public")
    get_settings.cache_clear()
    p = tmp_path / "a.md"
    p.write_text(raw)
    (doc,) = load_text(p)
    assert doc.metadata["labels"] == ""
    assert "---" in doc.page_content


@pytest.mark.parametrize(
    "front",
    ["labels: 5", "labels: true", "labels: {public: 1}", "labels: [[public]]", "labels: [1, true]", "labels: [null]", "audience: [public]", "audience: {a: b}"],
)
def test_non_string_labels_or_audience_fail_closed_instead_of_crashing_or_guessing(tmp_path, monkeypatch, front):
    monkeypatch.setenv("DEFAULT_DOC_LABELS", "public")
    get_settings.cache_clear()
    p = tmp_path / "a.md"
    p.write_text(f"---\n{front}\n---\nbody\n")
    (doc,) = load_text(p)
    assert doc.metadata["labels"] == ""
    assert "body" in doc.page_content


def test_unterminated_frontmatter_is_plain_text(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("---\naudience: verified\nbody\n")
    (doc,) = load_text(p)
    assert doc.metadata["labels"] == ""
    assert "audience: verified" in doc.page_content


def test_metadata_survives_chunking(tmp_path):
    p = tmp_path / "a.md"
    p.write_text(FM)
    chunks = chunk_documents(load_text(p), embedding_model="m")
    assert chunks
    assert all(c.metadata["labels"] == "eu|hr|verified" for c in chunks)
    assert all(c.metadata["superseded_by"] == "new.md" for c in chunks)


def test_label_change_changes_content_hash(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("---\naudience: public\n---\nbody\n")
    h1 = chunk_documents(load_text(p), "m")[0].metadata["content_hash"]
    p.write_text("---\naudience: verified\n---\nbody\n")
    h2 = chunk_documents(load_text(p), "m")[0].metadata["content_hash"]
    assert h1 != h2
