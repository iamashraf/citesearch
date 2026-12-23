"""keep_superseded in the PUT body and the record hash (E-29, E-39 rows 2 and 3, E6 step 1)."""

import pytest
from pydantic import ValidationError

from citesearch.documents_record import DocumentPut, record_sha256
from tests.test_documents_record import body, build, refusal

V03_VECTOR = "2e758a3ab774073243b06a686ee5c2896fb6abfb15634525bbf5a906e7aac1cb"


def test_false_and_absent_keep_the_v03_hash_and_true_changes_it():  # E-29
    absent = build()
    assert build(keep_superseded=False).record_sha256 == absent.record_sha256 == V03_VECTOR
    kept = build(supersedes=["old"], keep_superseded=True)
    assert kept.record_sha256 != build(supersedes=["old"]).record_sha256
    assert kept.keep_superseded is True and absent.keep_superseded is False


def test_the_omit_rule_tests_false_by_identity_so_zero_is_not_false():
    fields = {"id": "a", "text": "t", "labels": ["public"], "effective_date": "2026-01-01"}
    assert record_sha256({**fields, "keep_superseded": False}) == record_sha256(fields)
    assert record_sha256({**fields, "keep_superseded": 0}) != record_sha256(fields)
    assert record_sha256({**fields, "keep_superseded": True}) != record_sha256({**fields, "keep_superseded": 0})


@pytest.mark.parametrize("value", ["true", 1, 0, None, "false", [], {}])
def test_a_value_that_is_not_a_boolean_is_422_on_keep_superseded(value):
    with pytest.raises(ValidationError) as caught:
        DocumentPut.model_validate(body(supersedes=["old"], keep_superseded=value))
    assert caught.value.errors()[0]["loc"] == ("keep_superseded",)


def test_true_with_an_empty_supersedes_is_422_on_keep_superseded():  # E-25d, E6 step 1
    assert refusal(keep_superseded=True) == (422, "invalid", "keep_superseded")
    assert refusal(keep_superseded=True, supersedes=[]) == (422, "invalid", "keep_superseded")


def test_false_with_an_empty_supersedes_is_a_plain_v03_put():
    assert build(keep_superseded=False, supersedes=[]).record_sha256 == V03_VECTOR
