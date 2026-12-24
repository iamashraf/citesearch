"""The scrub zeroes only the unused HNSW slots; the scan finds bytes in any file."""

import chromadb
import numpy as np
import pytest
from chromadb.api.shared_system_client import SharedSystemClient

from citesearch.documents_scrub import HEADER, found, scrub

ROWS = [[1.0, 2.0, 1.0], [2.0, 4.0, 1.0], [3.0, 1.0, 1.0]]


@pytest.fixture
def segment(tmp_path):
    chromadb.PersistentClient(path=str(tmp_path)).get_or_create_collection("rows", embedding_function=None).add(ids=["a", "b", "c"], embeddings=ROWS, documents=["x", "y", "z"])
    SharedSystemClient.clear_system_cache()
    (header,) = tmp_path.glob("*/header.bin")
    return header.parent


def layout(segment):
    _, offset, most, count, size = HEADER.unpack_from((segment / "header.bin").read_bytes())
    return offset + count * size, offset + most * size


def test_the_scrub_zeroes_the_unused_slots_and_keeps_the_live_ones(tmp_path, segment):
    data = segment / "data_level0.bin"
    live, end = layout(segment)
    assert live < end
    before = data.read_bytes()
    data.write_bytes(before[:live] + b"\xab" * (end - live))

    scrub(tmp_path)

    after = data.read_bytes()
    assert after[:live] == before[:live] and not any(after[live:])
    SharedSystemClient.clear_system_cache()
    rows = chromadb.PersistentClient(path=str(tmp_path)).get_collection("rows").get(include=["embeddings"])
    assert sorted(rows["ids"]) == ["a", "b", "c"]  # the store still loads its rows


def test_a_data_file_the_header_does_not_explain_is_refused(tmp_path, segment):
    data = segment / "data_level0.bin"
    data.write_bytes(data.read_bytes() + b"\xab")

    with pytest.raises(OSError):
        scrub(tmp_path)

    assert data.read_bytes().endswith(b"\xab")  # nothing written


def test_a_short_header_is_refused_as_an_os_error(tmp_path, segment):
    (segment / "header.bin").write_bytes(b"\x01\x00")

    with pytest.raises(OSError):
        scrub(tmp_path)


def test_found_names_each_file_with_a_needle_and_skips_what_it_is_told(tmp_path, segment):
    vector = np.array(ROWS[0], dtype="float32").tobytes()
    (tmp_path / "stray").write_bytes(b"..." + vector)
    (tmp_path / "texts").mkdir()
    (tmp_path / "texts" / "t").write_bytes(vector)
    (tmp_path / "empty").write_bytes(b"")

    hits = found(tmp_path, [vector, b""], skip=[tmp_path / "texts"])

    assert tmp_path / "stray" in hits and tmp_path / "chroma.sqlite3" in hits  # the rows wait in the sqlite queue until a load
    assert tmp_path / "texts" / "t" not in hits
    assert found(tmp_path, [b"never written anywhere"]) == []
