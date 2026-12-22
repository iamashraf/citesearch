import hashlib
from datetime import date

import pytest

from citesearch.config import Settings
from citesearch.documents_record import DocumentPut, build_record, max_ingest_body_bytes, record_sha256
from citesearch.errors_http import HttpError

TEXT = "# Card fees\n\nThe late payment fee is £12.\n"
TODAY = date(2026, 6, 1)
LONE = chr(0xD800)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def body(**overrides) -> dict:
    return {"text": TEXT, "content_sha256": sha(TEXT), "labels": ["verified", "public"], "effective_date": "2026-01-01", **overrides}


def build(document_id="fees-cards-2026", settings=None, **overrides):
    put = DocumentPut.model_validate({**body(), **overrides})
    return build_record(document_id, put, settings or Settings(), TODAY)


def refusal(document_id="fees-cards-2026", settings=None, **overrides) -> tuple[int, str, str | None]:
    with pytest.raises(HttpError) as caught:
        build(document_id, settings, **overrides)
    return caught.value.status, caught.value.error, caught.value.field


def test_the_conformance_vector_gives_the_published_record_hash():
    record = build()

    assert record.record_sha256 == "2e758a3ab774073243b06a686ee5c2896fb6abfb15634525bbf5a906e7aac1cb"
    assert record.content_sha256 == sha(TEXT)
    assert record.revision == 1
    assert record.labels == ("public", "verified")


def test_empty_optionals_and_the_revision_are_not_hashed():
    plain = build()

    assert build(revision=7, tags=[], approved_by="", source=None, supersedes=[]).record_sha256 == plain.record_sha256


@pytest.mark.parametrize(
    "overrides",
    [{"labels": ["public"]}, {"tags": ["a"]}, {"approved_by": "x"}, {"source": "urn:x"}, {"supersedes": ["old"]}, {"effective_date": "2026-01-02"}],
)
def test_each_hashed_field_changes_the_record_hash(overrides):
    assert build(**overrides).record_sha256 != build().record_sha256


def test_labels_tags_and_supersedes_hash_as_sorted_sets():
    one = build(labels=["b", "a", "a"], tags=["y", "x"], supersedes=["q", "p"])
    two = build(labels=["a", "b"], tags=["x", "y"], supersedes=["p", "q", "p"])

    assert one.record_sha256 == two.record_sha256
    assert one.labels == ("a", "b") and one.supersedes == ("p", "q")


def test_the_hash_keeps_non_ascii_text_unescaped():
    assert record_sha256({"id": "a", "text": "£"}) == hashlib.sha256(b'{"id":"a","text":"\xc2\xa3"}').hexdigest()


@pytest.mark.parametrize("document_id", ["", "Upper", "-lead", "a_b", "a/b", "a" * 101, "é"])
def test_a_bad_id_is_422_on_the_id(document_id):
    assert refusal(document_id) == (422, "invalid", "id")


def test_the_longest_id_is_accepted():
    assert build("a" * 100).id == "a" * 100


@pytest.mark.parametrize(
    "text",
    [
        "no title\n\nparagraph\n",
        "# Title\nno blank line\n",
        "# Title\n\n",
        "---\nlabels: [public]\n---\n# T\n\nbody\n",
        "# Title\r\n\r\nbody\n",
        chr(0xFEFF) + "# Title\n\nbody\n",
        "# Title\n\nbody\n\n# Related\n\n* x\n",
        "# Title\n\nlone " + LONE + " surrogate\n",
    ],
)
def test_a_text_that_is_not_a_title_blank_line_paragraph_body_is_422_on_text(text):
    assert refusal(text=text, content_sha256="0" * 64) == (422, "invalid", "text")


def test_the_size_limit_counts_utf8_bytes_and_one_byte_more_is_413():
    settings = Settings(max_document_bytes=len(TEXT.encode()))

    assert build(settings=settings).id == "fees-cards-2026"
    longer = TEXT + "x"
    assert refusal(settings=settings, text=longer, content_sha256=sha(longer)) == (413, "too_large", "text")


def test_a_wrong_content_hash_is_422_sha_mismatch():
    assert refusal(content_sha256="0" * 64) == (422, "sha_mismatch", "content_sha256")


def test_the_content_hash_is_over_the_raw_text_not_a_cleaned_one():
    padded = "# T\n\nbody" + chr(0x200B) + " with a zero width space\n"

    assert build(text=padded, content_sha256=sha(padded)).content_sha256 == sha(padded)


@pytest.mark.parametrize("stamp", ["2026-W01-1", "20260101", "2026-1-1", "2026-13-01", "2026-06-03", "", "2026-01-01T00:00"])
def test_a_bad_or_future_date_is_422_on_effective_date(stamp):
    assert refusal(effective_date=stamp) == (422, "invalid", "effective_date")


def test_a_date_one_day_ahead_is_accepted_for_clock_zones():
    assert build(effective_date="2026-06-02").effective_date == "2026-06-02"


@pytest.mark.parametrize("labels", [["bad label"], ["-x"], ["a" * 65], ["a|b"], ["é"]])
def test_a_label_outside_the_pattern_is_422_on_labels(labels):
    assert refusal(labels=labels) == (422, "invalid", "labels")


def test_empty_labels_fail_the_model_before_a_record_is_built():
    with pytest.raises(ValueError):
        DocumentPut.model_validate(body(labels=[]))


def test_a_label_outside_the_allowlist_is_403_and_one_inside_passes():
    settings = Settings(ingest_labels="public, verified")

    assert refusal(settings=settings, labels=["staff"]) == (403, "label_not_allowed", "labels")
    assert build(settings=settings).labels == ("public", "verified")


@pytest.mark.parametrize("supersedes", [["fees-cards-2026"], ["Bad"], ["a/b"], [""]])
def test_supersedes_naming_itself_or_a_bad_id_is_422_on_supersedes(supersedes):
    assert refusal(supersedes=supersedes) == (422, "invalid", "supersedes")


def test_more_than_sixteen_supersedes_fail_the_model():
    with pytest.raises(ValueError):
        DocumentPut.model_validate(body(supersedes=[f"d{n}" for n in range(17)]))


@pytest.mark.parametrize("tags", [["has space"], ["a,b"], [""], ["t" * 65], [f"t{n}" for n in range(33)]])
def test_a_bad_tag_list_is_422_on_tags(tags):
    assert refusal(tags=tags) == (422, "invalid", "tags")


@pytest.mark.parametrize("field", ["approved_by", "source"])
def test_an_over_long_free_text_field_is_422(field):
    assert refusal(**{field: "x" * 257}) == (422, "invalid", field)


def test_unknown_fields_are_ignored_and_a_wrong_type_is_not():
    assert DocumentPut.model_validate(body(extra="x")).revision == 1
    with pytest.raises(ValueError):
        DocumentPut.model_validate(body(revision="2"))
    with pytest.raises(ValueError):
        DocumentPut.model_validate(body(revision=0))


def test_a_lone_surrogate_in_json_does_not_crash_the_model():
    raw = ('{"text": "# T' + chr(92) + 'n' + chr(92) + 'nx ' + chr(92) + 'ud800", "content_sha256": "' + "0" * 64 + '", "labels": ["a"], "effective_date": "2026-01-01"}').encode()
    try:
        put = DocumentPut.model_validate_json(raw)
    except ValueError:
        return
    with pytest.raises(HttpError) as caught:
        build_record("a", put, Settings(), TODAY)
    assert caught.value.field == "text"


def test_the_body_cap_is_six_times_the_document_cap_plus_16_kib():
    assert max_ingest_body_bytes(Settings(max_document_bytes=1000)) == 6000 + 16384
