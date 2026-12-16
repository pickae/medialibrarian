"""Citation-graph discovery and open-access PDF downloads
(medialib.lib.papergraph and ingest-papers -d)."""

from __future__ import annotations

import json
import os

import pytest

from medialib.cli import ingest_papers
from medialib.lib import papergraph, paperpdf, papersources, webqueue, zoterosql
from medialib.lib.paperpdf import Facts
from medialib.lib.papers import Edition, Kind
from medialib.lib.papersources import Answer
from medialib.lib.zotero import Collection, Item, Library
from tests.zoterofixture import Zotero

pytestmark = pytest.mark.fs


def _work(wid: str, title: str, *, doi: str = "", arxiv: str = "",
          year: str = "2023", refs: list[str] = (),
          cited_by_count: int = 10, best_pdf: str = "",
          extra_pdfs: list[str] = (), retracted: bool = False) -> dict:
    ids = {}
    if arxiv:
        ids["arxiv"] = "https://arxiv.org/abs/" + arxiv
    return {
        "id": "https://openalex.org/" + wid,
        "doi": ("https://doi.org/" + doi) if doi else "",
        "ids": ids,
        "title": title,
        "publication_date": year + "-05-01",
        "type": "article",
        "authorships": [{"author": {"display_name": "Ilse Voss"}}],
        "primary_location": {"source": {"display_name": "Journal of Tides",
                                        "type": "journal"}},
        "best_oa_location": {"pdf_url": best_pdf} if best_pdf else None,
        "locations": [{"pdf_url": u} for u in extra_pdfs],
        "referenced_works": ["https://openalex.org/" + r for r in refs],
        "cited_by_count": cited_by_count,
        "is_retracted": retracted,
    }


def _sources(tmp_path, openalex_handler, file_handler=None):
    def fetch(url, _headers):
        if "openalex.org" in url:
            return Answer(200, json.dumps(openalex_handler(url)))
        return Answer(404)

    def fetch_file(url, _headers, dest):
        if file_handler is None:
            return Answer(404)
        return file_handler(url, dest)

    return papersources.Sources(
        str(tmp_path / "kept"), lambda _s: None, fetch,
        webqueue.Pacer(0, sleep=lambda _s: None),
        fetch_file=fetch_file)


class TestSeedItems:
    def test_collection_includes_subcollections(self):
        c1 = Collection("C1", "Physics")
        c2 = Collection("C2", "Tides", parent="C1")
        c3 = Collection("C3", "Cooking")
        i1 = Item("I1", "journalArticle", {"title": "A"}, collections=["C1"])
        i2 = Item("I2", "journalArticle", {"title": "B"}, collections=["C2"])
        i3 = Item("I3", "journalArticle", {"title": "C"}, collections=["C3"])
        lib = Library([i1, i2, i3], collections=[c1, c2, c3])

        seeds, scope = papergraph.seed_items(lib, "Physics")
        assert [i.key for i in seeds] == ["I1", "I2"]
        assert scope == '"Physics"'

        seeds_sub, _ = papergraph.seed_items(lib, "Physics / Tides")
        assert [i.key for i in seeds_sub] == ["I2"]

        seeds_missing, scope_missing = papergraph.seed_items(lib, "New Folder")
        assert len(seeds_missing) == 3
        assert scope_missing == "the library"


class TestDiscoverAndDownload:
    def test_ranks_prerequisites_and_followups_and_excludes_existing(
            self, tmp_path):
        seed1 = Item("S1", "journalArticle",
                     {"title": "Seed One", "DOI": "10.1234/s1"})
        seed2 = Item("S2", "journalArticle",
                     {"title": "Seed Two", "DOI": "10.1234/s2"})
        existing = Item("EX", "journalArticle",
                        {"title": "Already Owned", "DOI": "10.1234/owned"})
        lib = Library([seed1, seed2, existing])

        w_seed1 = _work("W1", "Seed One", doi="10.1234/s1",
                        refs=["W10", "W11", "W99"])
        w_seed2 = _work("W2", "Seed Two", doi="10.1234/s2",
                        refs=["W10", "W99"])
        # W10: cited by both seeds (2 connections)
        w_prereq = _work("W10", "Foundational Tides", doi="10.1234/p10",
                         arxiv="2001.00010", cited_by_count=500,
                         best_pdf="https://example.org/p10.pdf")
        # W11: cited by 1 seed (1 connection), paywalled
        w_paywalled = _work("W11", "Paywalled Note", doi="10.1234/p11",
                            cited_by_count=50)
        # W99: already in library (2 connections, must be excluded)
        w_owned = _work("W99", "Already Owned", doi="10.1234/owned",
                        best_pdf="https://example.org/owned.pdf")
        # W20: cites both seeds AND cited by none (2 connections, higher cites)
        w_followup = _work("W20", "Next-Gen Tides", doi="10.1234/f20",
                           refs=["W1", "W2"], cited_by_count=800,
                           best_pdf="https://example.org/f20.pdf")
        # W21: retracted follow-up (must be excluded)
        w_retracted = _work("W21", "Bad Tides", doi="10.1234/f21",
                            refs=["W1", "W2"], retracted=True,
                            best_pdf="https://example.org/f21.pdf")

        def openalex(url):
            if "filter=doi" in url:
                return {"results": [w_seed1, w_seed2]}
            if "filter=cites" in url:
                return {"results": [w_followup, w_retracted]}
            if "filter=openalex" in url:
                return {"results": [w_prereq, w_paywalled, w_owned]}
            return {"results": []}

        src = _sources(tmp_path, openalex)
        candidates = papergraph.discover(lib, src, limit=5)

        assert [c.work_id for c in candidates] == ["W20", "W10", "W11"]
        assert candidates[0].cites_seeds == 2
        assert candidates[0].cited_by_seeds == 0
        assert candidates[1].cited_by_seeds == 2
        assert candidates[1].pdf_urls == (
            "https://arxiv.org/pdf/2001.00010.pdf",
            "https://example.org/p10.pdf",
        )
        assert candidates[2].pdf_urls == ()

    def test_download_skips_non_pdf_and_falls_back_to_next_url(self, tmp_path):
        w1 = _work("W10", "Foundational Tides", doi="10.1/p10",
                   arxiv="2001.00010", best_pdf="https://example.org/p10.pdf")
        w2 = _work("W20", "Next-Gen Tides", doi="10.1/f20",
                   best_pdf="https://example.org/f20.pdf")
        c1 = papergraph.Candidate(
            "W10", papersources.parse_openalex(w1), cited_by_seeds=2,
            pdf_urls=papergraph.pdf_urls_of(w1, papersources.parse_openalex(w1)))
        c2 = papergraph.Candidate(
            "W20", papersources.parse_openalex(w2), cites_seeds=2,
            pdf_urls=papergraph.pdf_urls_of(w2, papersources.parse_openalex(w2)))

        tried = []

        def fetch_file(url, dest):
            tried.append(url)
            if "arxiv.org" in url:
                # Simulate HTML captcha/error page instead of PDF
                with open(dest, "wb") as out:
                    out.write(b"<html>not a pdf</html>")
                return Answer(200)
            with open(dest, "wb") as out:
                out.write(b"%PDF-1.7\nreal pdf bytes\n")
            return Answer(200)

        src = _sources(tmp_path, lambda _u: {}, fetch_file)
        out_dir = tmp_path / "in"
        out_dir.mkdir()

        # Preview writes nothing
        preview = papergraph.download([c1, c2], str(out_dir), src, limit=1,
                                      writing=False)
        assert len(preview) == 1
        assert list(out_dir.iterdir()) == []

        # Write mode falls back from HTML arXiv URL to example.org PDF
        got = papergraph.download([c1, c2], str(out_dir), src, limit=1,
                                  writing=True)
        assert len(got) == 1
        assert os.path.isfile(got[0][1])
        assert tried == [
            "https://arxiv.org/pdf/2001.00010.pdf",
            "https://example.org/p10.pdf",
        ]

    def test_download_disambiguates_existing_filename(self, tmp_path):
        w1 = _work("W10", "Foundational Tides", doi="10.1/p10",
                   best_pdf="https://example.org/p10.pdf")
        paper = papersources.parse_openalex(w1)
        c1 = papergraph.Candidate("W10", paper, cited_by_seeds=2,
                                  pdf_urls=("https://example.org/p10.pdf",))

        def fetch_file(_url, dest):
            with open(dest, "wb") as out:
                out.write(b"%PDF-1.7\nnew\n")
            return Answer(200)

        src = _sources(tmp_path, lambda _u: {}, fetch_file)
        out_dir = tmp_path / "in"
        out_dir.mkdir()
        existing = out_dir / "Voss - Foundational Tides (2023).pdf"
        existing.write_bytes(b"%PDF-1.7\noriginal\n")

        got = papergraph.download([c1], str(out_dir), src, limit=1,
                                  writing=True)
        assert len(got) == 1
        assert got[0][1] != str(existing)
        assert "W10" in os.path.basename(got[0][1])
        assert existing.read_bytes() == b"%PDF-1.7\noriginal\n"

    def test_download_falls_back_to_unpaywall_and_skips_tried(
            self, tmp_path, monkeypatch):
        monkeypatch.setenv("paperContactEmail", "reader@example.org")
        w1 = _work("W10", "Foundational Tides", doi="10.1234/p10",
                   best_pdf="https://example.org/broken.pdf")
        w2 = _work("W11", "No OpenAlex PDF", doi="10.1234/p11")
        c1 = papergraph.Candidate(
            "W10", papersources.parse_openalex(w1), cited_by_seeds=2,
            pdf_urls=("https://example.org/broken.pdf",))
        c2 = papergraph.Candidate(
            "W11", papersources.parse_openalex(w2), cited_by_seeds=1,
            pdf_urls=())

        tried = []

        def fetch(url, _headers):
            if "unpaywall.org" in url and "p10" in url:
                return Answer(200, json.dumps({
                    "best_oa_location": {
                        "url_for_pdf": "https://example.org/broken.pdf"},
                    "oa_locations": [
                        {"url_for_pdf": "https://unpaywall.example/p10.pdf"}],
                }))
            if "unpaywall.org" in url and "p11" in url:
                return Answer(200, json.dumps({
                    "best_oa_location": {
                        "url_for_pdf": "https://unpaywall.example/p11.pdf"},
                }))
            return Answer(404)

        def fetch_file(url, _headers, dest):
            tried.append(url)
            if "broken.pdf" in url:
                return Answer(404)
            with open(dest, "wb") as out:
                out.write(b"%PDF-1.7\nfrom unpaywall\n")
            return Answer(200)

        src = papersources.Sources(
            str(tmp_path / "kept"), lambda _s: None, fetch,
            webqueue.Pacer(0, sleep=lambda _s: None),
            fetch_file=fetch_file)
        out_dir = tmp_path / "in"
        out_dir.mkdir()

        got = papergraph.download([c1, c2], str(out_dir), src, limit=2,
                                  writing=True)
        assert len(got) == 2
        assert tried == [
            "https://example.org/broken.pdf",
            "https://unpaywall.example/p10.pdf",
            "https://unpaywall.example/p11.pdf",
        ]


class TestDiscoverCli:
    def test_rejects_bad_discover_options(self, capsys):
        assert ingest_papers.main(["-d", "0", "."]) == 1
        assert "-d takes a positive whole number" in capsys.readouterr().err

        assert ingest_papers.main(["-d", "abc", "."]) == 1
        assert "-d takes a positive whole number" in capsys.readouterr().err

        assert ingest_papers.main(["-d", "3", "-O", "dates"]) == 1
        assert "-d goes without -O" in capsys.readouterr().err

    def test_discover_into_empty_dir_then_ingests(self, tmp_path, monkeypatch):
        zotero_dir = Zotero(tmp_path / "Zotero")
        zotero_dir.add("SEED0001", title="Seed One", DOI="10.1234/s1")
        in_dir = tmp_path / "empty_in"
        in_dir.mkdir()

        w_seed = _work("W1", "Seed One", doi="10.1234/s1", refs=["W10"])
        w_new = _work("W10", "Foundational Tides", doi="10.1234/p10",
                      best_pdf="https://example.org/p10.pdf")

        def openalex(url):
            if "filter=doi" in url:
                return {"results": [w_seed]}
            if "filter=cites" in url:
                return {"results": []}
            if "filter=openalex" in url:
                return {"results": [w_new]}
            return {"results": []}

        def fetch(url, _headers):
            if "openalex.org" in url:
                return Answer(200, json.dumps(openalex(url)))
            if "crossref.org" in url and "10.1234" in url:
                return Answer(200, json.dumps({"message": {
                    "DOI": "10.1234/p10",
                    "type": "journal-article",
                    "title": ["Foundational Tides"],
                    "author": [{"given": "Ilse", "family": "Voss"}],
                    "issued": {"date-parts": [[2023, 5, 1]]},
                    "container-title": ["Journal of Tides"],
                }}))
            return Answer(404)

        def fetch_file(_url, _headers, dest):
            with open(dest, "wb") as out:
                out.write(b"%PDF-1.7\nfoundational\n")
            return Answer(200)

        def fake_read(path):
            return Facts(
                path, kind=Kind.DIGITAL, titles=["Foundational Tides"],
                pages=5, paperlike=True,
                text="Foundational Tides\nIlse Voss\nAbstract\n",
                dois=["10.1234/p10"], edition=Edition(0, True, "2023-05-01"))

        store = zoterosql.Database(str(zotero_dir.folder), lambda _s: None)
        monkeypatch.setattr(ingest_papers.tooldeps, "require_tools",
                            lambda *_a, **_k: 0)
        monkeypatch.setattr(ingest_papers.zotero, "connect",
                            lambda _log, _writing: store)
        monkeypatch.setattr(ingest_papers.papersources, "enabled",
                            lambda: True)
        monkeypatch.setattr(paperpdf, "read", fake_read)
        real_sources = papersources.Sources
        monkeypatch.setattr(
            ingest_papers.papersources, "Sources",
            lambda where, log: real_sources(
                where, log, fetch, webqueue.Pacer(0, sleep=lambda _s: None),
                fetch_file=fetch_file))

        rc = ingest_papers.main(["-d", "1", str(in_dir)],
                                script_dir=str(tmp_path))
        assert rc == 0
        pdfs = list(in_dir.glob("*.pdf"))
        assert len(pdfs) == 1
        reloaded = zoterosql.Database(
            str(zotero_dir.folder), lambda _s: None).load()
        titles = {item.title for item in reloaded.items}
        assert "Foundational Tides" in titles
