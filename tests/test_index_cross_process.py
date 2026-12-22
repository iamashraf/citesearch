import subprocess
import sys

from langchain_core.documents import Document

from citesearch.index import build_index, load_index
from tests.test_index import FakeEmbeddings, make_settings

CHILD = """
import hashlib, sys
import chromadb

index_dir, text = sys.argv[1:3]
digest = hashlib.md5(text.encode()).digest()
vector = [b / 255 for b in digest[:8]]
collection = chromadb.PersistentClient(path=index_dir).get_or_create_collection("chunks_ollama")
collection.add(ids=["other:1"], embeddings=[vector], documents=[text], metadatas=[{"source": "b.md", "source_doc_id": "b", "chunk_index": 0, "labels": "public"}])
generation = open(index_dir + "/.generation").read()
open(index_dir + "/.generation", "w").write(str(int(generation) + 1))
"""


def test_a_vector_query_sees_rows_another_process_wrote_once_the_generation_moves(tmp_path, monkeypatch):
    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: FakeEmbeddings())
    settings = make_settings(tmp_path)
    build_index([Document(page_content="Apples are red fruit.", metadata={"source": "a.md", "source_doc_id": "a", "labels": "public"})], settings)
    before = load_index(settings).similarity_search_with_score("Apples are red fruit.", k=5)
    assert [doc.page_content for doc, _ in before] == ["Apples are red fruit."]

    done = subprocess.run([sys.executable, "-c", CHILD, str(settings.index_dir), "Bananas are yellow fruit."], check=False, capture_output=True)  # noqa: S603
    assert done.returncode == 0, done.stderr.decode()[-500:]

    after = load_index(settings).similarity_search_with_score("Bananas are yellow fruit.", k=5)
    assert "Bananas are yellow fruit." in [doc.page_content for doc, _ in after]


def test_readers_keep_working_while_the_generation_moves_under_them(tmp_path, monkeypatch):
    import threading

    from citesearch.index import _bump_index_generation

    monkeypatch.setattr("citesearch.index.get_embeddings", lambda settings: FakeEmbeddings())
    settings = make_settings(tmp_path)
    build_index([Document(page_content="Apples are red fruit.", metadata={"source": "a.md", "source_doc_id": "a", "labels": "public"})], settings)
    failures = []

    def reader():
        try:
            for _ in range(15):
                hits = load_index(settings).similarity_search_with_score("Apples are red fruit.", k=3)
                assert hits and hits[0][0].page_content == "Apples are red fruit."
        except Exception as error:  # noqa: BLE001
            failures.append(repr(error))

    def writer():
        for _ in range(15):
            _bump_index_generation(settings)

    threads = [threading.Thread(target=reader) for _ in range(6)] + [threading.Thread(target=writer)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)

    assert failures == []
