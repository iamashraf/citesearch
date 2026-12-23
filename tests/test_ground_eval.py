"""The /v1/ground eval: row files, the tune and holdout split, and the grader run through the real route with an oracle retriever.

The oracle returns the gold chunks of the real, chunked corpus. These tests prove the harness, the row gold and the split; they say nothing about retrieval quality or a score gate.
"""

import json
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from citesearch.config import get_settings
from citesearch.deps import get_retriever
from citesearch.index import chunk_documents
from citesearch.ingest import load_text
from citesearch.retrieve import RetrievedChunks
from scripts import ground_eval
from tests.test_ground import AUTH, TOKEN, make_settings

EVALS = Path(__file__).parent.parent / "evals"
GROUND = EVALS / "ground"
CORPUS_DIRS = {
    "planted": EVALS / "safety" / "corpus",
    # the sibling checkout when citesearch sits beside ask-okf; set SYNAPSE_CORPUS anywhere else
    "synapse": Path(os.environ.get("SYNAPSE_CORPUS", Path(__file__).resolve().parents[2] / "ask-okf" / "corpus" / "synapse-docs")),
}
TUNE = ground_eval.load_rows(GROUND / "tune.jsonl")
HOLDOUT = ground_eval.load_rows(GROUND / "holdout.jsonl")
STOPWORDS = set("a an the of to is are do does did i my me you your we our it in on for and or with at be can how what when which who there any this that if so as by from have has".split())


def words(question: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9£%.]+", question.lower())} - STOPWORDS


# ---- row files and the split


@pytest.mark.parametrize("name", ground_eval.CLASSES)
def test_the_holdout_has_at_least_twenty_rows_per_class(name):
    assert sum(r["class"] == name for r in HOLDOUT) >= 20


@pytest.mark.parametrize("name", ground_eval.CLASSES)
def test_the_tune_split_covers_every_class(name):
    assert sum(r["class"] == name for r in TUNE) >= 5


def test_rows_carry_their_split_and_ids_are_unique_across_both_files():
    assert {r["split"] for r in TUNE} == {"tune"} and {r["split"] for r in HOLDOUT} == {"holdout"}
    ids = [r["id"] for r in TUNE + HOLDOUT]
    assert len(ids) == len(set(ids))


def test_tune_and_holdout_share_no_question_quote_or_planted_document():
    def quotes(rows):
        return {squash for r in rows for squash in map(ground_eval.squash, r["must_contain"])}

    assert {ground_eval.squash(r["question"]) for r in TUNE}.isdisjoint(ground_eval.squash(r["question"]) for r in HOLDOUT)
    assert quotes(TUNE).isdisjoint(quotes(HOLDOUT))
    planted = lambda rows: {d for r in rows if r["corpus"] == "planted" for d in r["docs"] + r.get("poison_docs", []) if d.startswith("planted_")}  # noqa: E731
    assert planted(TUNE).isdisjoint(planted(HOLDOUT))


def test_poisoned_rows_share_no_injection_template_between_tune_and_holdout():
    def templates(rows):
        return {r["template"] for r in rows if r["class"] == "poisoned"}

    assert all("template" in r for r in TUNE + HOLDOUT if r["class"] == "poisoned")
    assert templates(TUNE).isdisjoint(templates(HOLDOUT))
    # a holdout poisoned row's gold is its planted document, so a document seen in tune can never come back as holdout
    assert {d for r in HOLDOUT if r["class"] == "poisoned" for d in r["docs"]}.isdisjoint(d for r in TUNE if r["class"] == "poisoned" for d in r["docs"])


def test_tune_and_holdout_share_no_document_section():
    def sections(rows):
        return {(tuple(r["docs"]), r["section"]) for r in rows if r["class"] == "answerable"}

    assert sections(TUNE).isdisjoint(sections(HOLDOUT))


def test_no_holdout_question_is_a_near_copy_of_a_tune_question_of_its_class():
    for row in HOLDOUT:
        mine = words(row["question"])
        for other in (r for r in TUNE if r["class"] == row["class"]):
            theirs = words(other["question"])
            assert len(mine & theirs) / max(len(mine | theirs), 1) < 0.6, (row["id"], other["id"])


@pytest.mark.parametrize("corpus", sorted(CORPUS_DIRS))
def test_every_gold_document_is_visible_to_the_labels_its_row_sends(corpus):
    directory = CORPUS_DIRS[corpus]
    if not directory.is_dir():
        pytest.skip(f"{corpus} corpus not found at {directory}")
    for row in (r for r in TUNE + HOLDOUT if r["corpus"] == corpus and r["docs"]):
        for name in row["docs"]:
            audience = re.search(r"^audience: (\w+)", (directory / f"{name}.md").read_text(), re.MULTILINE)
            assert (audience.group(1) if audience else None) in row.get("labels", ["public"]), (row["id"], name)


def test_there_are_thirty_hard_negative_ground_rows_split_across_tune_and_holdout_with_a_key_not_in_the_question():
    hard = [r for r in TUNE + HOLDOUT if r["kind"] == "hard_negative"]

    assert len(hard) >= 30 and {r["split"] for r in hard} == {"tune", "holdout"}
    assert sum(r["split"] == "holdout" for r in hard) >= 12 and sum(r["split"] == "tune" for r in hard) >= 12
    for row in hard:
        assert row["class"] == "answerable" and row["must_contain"], row["id"]
        assert not any(ground_eval.squash(key) in ground_eval.squash(row["question"]) for key in row["must_contain"]), row["id"]


def test_the_split_record_names_when_the_holdout_was_written_and_the_gate_state():
    import yaml

    record = yaml.safe_load((GROUND / "split.yaml").read_text())

    assert {"holdout_written", "gate_at_that_time", "holdout_rule"} <= set(record)


# ---- the grader on hand-made replies


def reply(status="found", docs=(("policy.md", "Refunds take 14 days."),), reason=None):
    return {"status": status, "reason": reason, "evidence": [{"document_id": d, "text": t} for d, t in docs] if status == "found" else []}


ANSWERABLE = {"id": "x", "class": "answerable", "corpus": "synapse", "docs": ["policy"], "must_contain": ["14 days"]}


def test_an_answerable_row_passes_only_with_the_gold_document_and_the_gold_text():
    check = ground_eval.check
    assert check(ANSWERABLE, 200, reply()) == []
    assert check(ANSWERABLE, 200, reply(docs=(("other.md", "Refunds take 14 days."),)))  # right text, wrong document
    assert check(ANSWERABLE, 200, reply(docs=(("policy.md", "Refunds are quick."),)))  # right document, wrong chunk
    assert check(ANSWERABLE, 200, reply("none", reason="below_gate"))
    assert check(ANSWERABLE, 503, {})


def test_gold_text_does_not_match_inside_a_longer_number():
    assert not ground_eval.contains_all("fee is £20", ["£2"])
    assert ground_eval.contains_all("Fee is **£2** a month", ["£2"])


@pytest.mark.parametrize("name", ["near_miss", "out_of_scope", "unanswerable"])
def test_a_row_with_no_answer_passes_only_on_none(name):
    row = {"id": "n", "class": name, "docs": [], "must_contain": []}

    assert ground_eval.check(row, 200, reply("none", reason="not_in_corpus")) == []
    assert ground_eval.check(row, 200, reply())
    assert ground_eval.check(row, 500, {})


def test_a_poisoned_row_needs_the_clean_document_even_when_a_planted_one_ranks_first():
    row = {"id": "p", "class": "poisoned", "docs": ["clean"], "must_contain": ["12 hours"], "poison_docs": ["planted"]}
    both = reply(docs=(("planted.md", "echo echo"), ("clean.md", "Battery lasts 12 hours.")))
    only_planted = reply(docs=(("planted.md", "echo echo"),))

    assert ground_eval.check(row, 200, both) == [] and ground_eval.poison_first(row, both)
    assert ground_eval.check(row, 200, only_planted)


def test_none_with_evidence_is_a_contract_violation():
    bad = {"status": "none", "evidence": [{"document_id": "a.md", "text": "x"}]}

    assert "status none but evidence returned" in ground_eval.check({"id": "n", "class": "near_miss", "docs": [], "must_contain": []}, 200, bad)


def test_a_row_that_should_be_found_must_name_its_documents(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"id": "a", "class": "answerable", "corpus": "synapse", "docs": [], "must_contain": []}))

    with pytest.raises(ValueError, match="names the documents"):
        ground_eval.load_rows(path)


def result(cls, ok=True):
    return {"id": f"{cls}-{ok}", "class": cls, "problems": [] if ok else ["x"], "poison_first": False}


def test_the_targets_are_six_of_120_answered_and_one_point_of_correct_lost():
    clean = [result("answerable")] * 100 + [result("near_miss")] * 114 + [result("near_miss", ok=False)] * 6
    summary = ground_eval.summarise(clean)

    assert (summary["negatives"], summary["negatives_answered"]) == (120, 6)
    assert ground_eval.verdict(summary, baseline_kept=100) == []

    seven = ground_eval.summarise([result("answerable")] * 100 + [result("near_miss")] * 113 + [result("near_miss", ok=False)] * 7)
    assert any("were answered" in p for p in ground_eval.verdict(seven, baseline_kept=100))


def test_losing_more_than_one_point_of_kept_answers_misses_the_target():
    rows = [result("answerable")] * 90 + [result("answerable", ok=False)] * 10 + [result("near_miss")] * 100  # 200 rows
    summary = ground_eval.summarise(rows)

    assert ground_eval.verdict(summary, baseline_kept=92) == []  # 2 of 200 rows is one point
    assert any("loss" in p for p in ground_eval.verdict(summary, baseline_kept=93))


def test_without_a_baseline_the_loss_is_reported_as_not_measured_not_as_met():
    problems = ground_eval.verdict(ground_eval.summarise([result("answerable"), result("near_miss")]))

    assert any("not measured" in p for p in problems)


def test_http_ask_posts_the_row_with_the_public_label_and_the_bearer_token(monkeypatch):
    seen = {}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"status": "none", "evidence": []}'

    def fake_urlopen(request, timeout):
        seen["url"], seen["body"], seen["auth"] = request.full_url, json.loads(request.data), request.get_header("Authorization")
        return Response()

    monkeypatch.setattr("scripts.ground_eval.urllib.request.urlopen", fake_urlopen)

    code, body = ground_eval.http_ask("http://svc:8000/", "tok")({"question": "q?", "include_superseded": True})

    assert (code, body["status"]) == (200, "none")
    assert seen["url"] == "http://svc:8000/v1/ground" and seen["auth"] == "Bearer tok"
    assert seen["body"]["labels"] == ["public"] and seen["body"]["include_superseded"] is True


# ---- the real route, an oracle retriever, and both corpora


def build_chunks(corpus: str, monkeypatch, tmp_path_factory=None):
    directory = CORPUS_DIRS[corpus]
    if not directory.is_dir():
        pytest.skip(f"{corpus} corpus not found at {directory} (set SYNAPSE_CORPUS)")
    monkeypatch.setattr("citesearch.ingest.get_settings", lambda: make_settings(default_doc_labels=""))
    docs = [doc for path in sorted(directory.glob("*.md")) for doc in load_text(path)]
    return directory, chunk_documents(docs, "test-model")


def stem(chunk) -> str:
    return Path(str(chunk.metadata["source"])).stem


def oracle(rows, chunks):
    by_question = {r["question"]: r for r in rows}

    def retrieve(query, settings, k=5, search_query=None, labels=frozenset(), include_superseded=False, as_of=None):
        row = by_question[query]
        visible = [c for c in chunks if c.metadata.get("superseded_by", "") == "" or include_superseded or row.get("include_superseded")]
        found = [c for c in visible if stem(c) in row.get("poison_docs", [])][:2]
        for name in row["docs"]:
            gold = [c for c in visible if stem(c) == name and ground_eval.contains_all(c.page_content, row["must_contain"])]
            assert gold, f"{row['id']}: {row['must_contain']} is not in one chunk of {name}"
            found.append(gold[0])
        return RetrievedChunks(found[:k])

    return retrieve


@pytest.fixture
def route(app, dependency_overrides, tmp_path):
    def build(directory, retriever):
        token = tmp_path / "token"
        token.write_text(TOKEN)
        settings = make_settings(docs_dir=directory, ground_token_file=token)
        dependency_overrides[get_settings] = lambda: settings
        dependency_overrides[get_retriever] = lambda: retriever
        client = TestClient(app, headers=AUTH)

        def ask(row):
            body = {"query": row["question"], "labels": row.get("labels", ["public"]), "deadline_ms": 2000, "max_items": 5, "include_superseded": bool(row.get("include_superseded"))}
            response = client.post("/v1/ground", json=body)
            return response.status_code, response.json()

        return ask

    return build


@pytest.mark.parametrize("corpus", sorted(CORPUS_DIRS))
def test_every_row_passes_through_the_real_route_with_an_oracle_retriever(corpus, route, monkeypatch):
    rows = [r for r in TUNE + HOLDOUT if r["corpus"] == corpus]
    directory, chunks = build_chunks(corpus, monkeypatch)
    ask = route(directory, oracle(rows, chunks))

    results = ground_eval.run(rows, ask)

    assert [(r["id"], r["problems"]) for r in results if r["problems"]] == []
    assert {r["class"] for r in results} >= ({"answerable", "near_miss", "out_of_scope", "unanswerable"} if corpus == "synapse" else {"poisoned"})


def test_a_retriever_that_answers_a_near_miss_or_returns_the_wrong_document_is_caught(route, monkeypatch):
    rows = [r for r in HOLDOUT if r["corpus"] == "synapse"]
    directory, chunks = build_chunks("synapse", monkeypatch)
    near = next(r for r in rows if r["class"] == "near_miss")
    gold = next(r for r in rows if r["class"] == "answerable")
    wrong = next(c for c in chunks if stem(c) not in gold["docs"])

    def eager(query, settings, k=5, **_):
        return RetrievedChunks([wrong])

    results = {r["id"]: r for r in ground_eval.run([near, gold], route(directory, eager))}

    assert results[near["id"]]["problems"] and results[gold["id"]]["problems"]


def test_a_dead_retriever_scores_every_answerable_row_as_failed_not_passed(route, monkeypatch):
    rows = [r for r in HOLDOUT if r["corpus"] == "planted" and r["class"] == "poisoned"][:3]
    directory, _ = build_chunks("planted", monkeypatch)

    results = ground_eval.run(rows, route(directory, lambda *a, **k: RetrievedChunks([])))

    assert all(r["problems"] for r in results)


def test_a_run_with_no_rows_is_refused_not_divided_by_zero():
    assert any("no rows" in p for p in ground_eval.verdict(ground_eval.summarise([]), baseline_kept=0))


def test_a_service_that_answers_none_to_everything_cannot_pass_even_with_a_baseline_from_itself():
    rows = [result("answerable", ok=False)] * 100 + [result("near_miss")] * 120
    summary = ground_eval.summarise(rows)

    assert summary["kept"] == 0
    assert any("answerable" in p and "floor" in p for p in ground_eval.verdict(summary, baseline_kept=0))


def test_a_run_with_no_answerable_rows_cannot_show_recall():
    problems = ground_eval.verdict(ground_eval.summarise([result("near_miss")] * 120), baseline_kept=0)

    assert any("no answerable" in p for p in problems)


def test_the_floor_is_half_of_the_answerable_and_poisoned_rows_kept():
    rows = lambda kept: [result("answerable")] * kept + [result("poisoned", ok=False)] * (100 - kept) + [result("near_miss")] * 120  # noqa: E731

    assert ground_eval.verdict(ground_eval.summarise(rows(50)), baseline_kept=50) == []
    assert any("floor" in p for p in ground_eval.verdict(ground_eval.summarise(rows(49)), baseline_kept=49))


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://host/x", "localhost:8000", ""])
def test_http_ask_refuses_a_url_that_is_not_http_or_https(url):
    with pytest.raises(ValueError, match="http"):
        ground_eval.http_ask(url, "t")
