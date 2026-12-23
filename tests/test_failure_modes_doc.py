import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "dev-docs" / "FAILURE_MODES.md"
STATUSES = ("Handled", "Partial", "Not handled", "Not applicable")


def _rows() -> list[list[str]]:
    rows = []
    for line in PAGE.read_text().splitlines():
        if re.match(r"\| \d+\. ", line):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def test_page_has_exactly_24_rows_with_known_statuses():
    rows = _rows()
    assert len(rows) == 24
    assert [int(r[0].split(".")[0]) for r in rows] == list(range(1, 25))
    assert all(r[1] in STATUSES for r in rows)


def test_what_citesearch_does_is_one_short_sentence():
    for row in _rows():
        assert len(row[2].split()) <= 20, row[0]


def test_every_evidence_path_exists():
    for row in _rows():
        for link in re.findall(r"\]\(([^)]+)\)", row[3]):
            assert (PAGE.parent / link.split("#")[0]).exists(), (row[0], link)
        for code in re.findall(r"`([^`]+)`", row[3]):
            if "/" in code and code.endswith((".py", ".md", ".yaml")):
                assert (ROOT / code).exists(), (row[0], code)


def test_every_handled_row_has_an_evidence_link():
    for row in _rows():
        if row[1] == "Handled":
            assert re.search(r"\]\([^)]+\)", row[3]), row[0]


def test_summary_counts_equal_table_counts():
    line = re.search(r"^Handled: .*$", PAGE.read_text(), re.M).group(0)
    summary = {name: int(n) for name, n in re.findall(r"(Handled|Partial|Not handled|Not applicable): (\d+)", line)}
    table = Counter(r[1] for r in _rows())
    assert summary == {s: table.get(s, 0) for s in STATUSES}


def test_page_has_no_notebook_word_or_em_dash():
    text = PAGE.read_text()
    assert "notebook" not in text.lower()
    assert chr(0x2014) not in text
