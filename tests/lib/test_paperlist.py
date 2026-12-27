"""Reference list parsing (.bib, .ris, .txt) and unmatched-PDF override TSVs
(medialib.lib.paperlist)."""

from __future__ import annotations

import pytest

from medialib.lib import paperlist
from medialib.lib.paperlist import Entry

pytestmark = pytest.mark.fs


def test_is_list_file():
    assert paperlist.is_list_file("reading.bib")
    assert paperlist.is_list_file("export.RIS")
    assert paperlist.is_list_file("dois.txt")
    assert not paperlist.is_list_file("paper.pdf")
    assert not paperlist.is_list_file("table.csv")


def test_read_bib(tmp_path):
    bib = tmp_path / "refs.bib"
    bib.write_text(
        "@comment{ignored}\n"
        "@string{jt = {Journal of Tides}}\n"
        "@article{voss2021,\n"
        "  title = {{Slow Tides} and {Moons}},\n"
        "  doi = {https://doi.org/10.1234/TIDE},\n"
        "  pmid = {PMID: 34567890},\n"
        "}\n"
        "@misc{tam2022,\n"
        '  title = "Fast Waves",\n'
        "  eprint = {2201.00002v1},\n"
        "}\n"
        "@inproceedings{url2023,\n"
        "  title = {Harbour Currents},\n"
        "  url = {https://arxiv.org/abs/2305.12345},\n"
        "}\n",
        encoding="utf-8",
    )
    entries = paperlist.read_list(str(bib))
    assert entries == [
        Entry(doi="10.1234/tide", pmid="34567890",
              title="{Slow Tides} and {Moons}", raw="voss2021"),
        Entry(arxiv="2201.00002", title="Fast Waves", raw="tam2022"),
        Entry(arxiv="2305.12345", title="Harbour Currents", raw="url2023"),
    ]


def test_read_ris(tmp_path):
    ris = tmp_path / "refs.ris"
    ris.write_text(
        "TY  - JOUR\n"
        "TI  - Slow Tides\n"
        "  and Moons\n"
        "DO  - 10.1234/TIDE\n"
        "AN  - PMID: 12345678\n"
        "ER  - \n"
        "\n"
        "TY  - ELEC\n"
        "T1  - Fast Waves\n"
        "UR  - https://arxiv.org/abs/2201.00002\n"
        "ER  - \n",
        encoding="utf-8",
    )
    entries = paperlist.read_list(str(ris))
    assert entries == [
        Entry(doi="10.1234/tide", pmid="12345678",
              title="Slow Tides and Moons", raw="Slow Tides and Moons"),
        Entry(arxiv="2201.00002", title="Fast Waves", raw="Fast Waves"),
    ]


def test_read_txt(tmp_path):
    txt = tmp_path / "refs.txt"
    txt.write_text(
        "# Reading list\n"
        "\n"
        "https://doi.org/10.1234/TIDE\n"
        "arXiv:2101.00001v2\n"
        "PMID: 87654321\n"
        "On the Origin of Slow Tides\n",
        encoding="utf-8",
    )
    entries = paperlist.read_list(str(txt))
    assert entries == [
        Entry(doi="10.1234/tide", raw="https://doi.org/10.1234/TIDE"),
        Entry(arxiv="2101.00001", raw="arXiv:2101.00001v2"),
        Entry(pmid="87654321", raw="PMID: 87654321"),
        Entry(title="On the Origin of Slow Tides",
              raw="On the Origin of Slow Tides"),
    ]


def test_unmatched_and_overrides_roundtrip(tmp_path):
    tsv = tmp_path / "unmatched.tsv"
    paperlist.write_unmatched(str(tsv), [
        ("sub/a.pdf", "", "no identifier found"),
        ("b.pdf", "", "scan without text"),
        ("c.pdf", "https://example.org/c", "ambiguous title"),
    ])
    written = tsv.read_text(encoding="utf-8")
    assert written.startswith("# path\tidentifier\treason\n")
    assert "sub/a.pdf\t\tno identifier found\n" in written
    assert "c.pdf\thttps://example.org/c\tambiguous title\n" in written

    # Simulate user filling in two of the three rows.
    tsv.write_text(
        "# path\tidentifier\treason\n"
        "sub/a.pdf\t10.1234/TIDE\tno identifier found\n"
        "b.pdf\t\tscan without text\n"
        "c.pdf\tarXiv:2101.00001\tambiguous title\n"
        "d.pdf\tPMID: 998877\tmanual\n",
        encoding="utf-8",
    )
    overrides = paperlist.read_overrides(str(tsv))
    assert overrides == {
        "sub/a.pdf": Entry(doi="10.1234/tide", raw="10.1234/TIDE"),
        "c.pdf": Entry(arxiv="2101.00001", raw="arXiv:2101.00001"),
        "d.pdf": Entry(pmid="998877", raw="PMID: 998877"),
    }


def test_a_web_address_is_no_title_and_no_arxiv_number(tmp_path):
    tsv = tmp_path / "unmatched.tsv"
    page = "https://example.org/tides/2101.00001/paper"
    tsv.write_text("a.pdf\t%s\t\n"
                   "b.pdf\thttps://arxiv.org/abs/2101.00001\t\n"
                   "c.pdf\thttps://doi.org/10.1234/tide\t\n" % page,
                   encoding="utf-8")
    given = paperlist.read_overrides(str(tsv))
    assert given["a.pdf"] == Entry(raw=page, url=page)
    assert given["b.pdf"].arxiv == "2101.00001"
    assert given["c.pdf"].doi == "10.1234/tide"


def test_what_was_filled_in_is_written_back(tmp_path):
    tsv = tmp_path / "unmatched.tsv"
    given = {"a.pdf": Entry(doi="10.1234/x", raw="10.1234/x"),
             "found.pdf": Entry(url="https://example.org",
                                raw="https://example.org")}
    paperlist.write_unmatched(str(tsv), [
        ("sub/a.pdf", "https://example.org/a", "not found"),
        ("new.pdf", "", "no text")], given)
    assert tsv.read_text(encoding="utf-8").splitlines()[1:] == [
        "a.pdf\t10.1234/x\tnot found",
        "found.pdf\thttps://example.org\t",
        "new.pdf\t\tno text"]
