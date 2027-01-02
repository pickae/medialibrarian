"""What `ingest-papers` does with a PDF once it knows what it is: into a real
database (tests/zoterofixture.py), with the PDFs' contents and the catalogues
stood in for."""

from __future__ import annotations

import os
import shutil

import pytest

from medialib.cli import ingest_papers
from medialib.lib import paperpdf, papers, runcontext, scanprep, zoterosql
from medialib.lib.aipaper import Reading
from medialib.lib.paperpdf import Facts
from medialib.lib.papers import Creator, Edition, Kind, Paper
from tests.zoterofixture import Zotero

pytestmark = pytest.mark.fs

VOSS = ("Ilse", "Voss", "author")
TITLE = "The Slow Turning of the Tides"
PREPRINT = Paper(TITLE, [Creator("Ilse", "Voss")], "2021-07-05", "preprint",
                 arxiv="2101.00001", abstract="We study.",
                 fields={"extra": "arXiv:2101.00001 [cs.LG]",
                         "repository": "arXiv"})
PUBLISHED = Paper(TITLE, [Creator("Ilse", "Voss")], "2022-03",
                  "journalArticle", doi="10.1234/tide",
                  fields={"publicationTitle": "Journal of Tides"})


class Catalogue:
    """Stands in for papersources.Sources."""

    def __init__(self, *known, published=None):
        self.known = known
        self.out = published
        self.kept = None
        self.asked = 0

    def warm(self, _numbers):
        pass

    def arxiv(self, number):
        self.asked += 1
        return next((one for one in self.known if one.arxiv == number), None)

    def doi(self, doi):
        self.asked += 1
        return next((one for one in self.known if one.doi == doi), None)

    def pmid(self, pmid):
        self.asked += 1
        return next((one for one in self.known
                     if one.fields.get("extra", "").endswith(pmid)), None)

    def search(self, _title, _creators, fits):
        self.asked += 1
        return next((one for one in self.known if fits(one)), None)

    def published(self, _paper):
        return self.out

    def oa_pdf_urls(self, paper):
        return ("https://example.org/%s.pdf" % (paper.doi or "paper"),)

    def download_pdf(self, _url, dest):
        with open(dest, "wb") as handle:
            handle.write(b"%PDF-1.7\ncontent\n")
        return True


class World:
    def __init__(self, tmp_path, monkeypatch):
        self.zotero = Zotero(tmp_path / "Zotero")
        self.folder = tmp_path / "in"
        self.folder.mkdir()
        self.scratch = tmp_path / "scratch"
        self.scratch.mkdir()
        self.contents = {}
        self.run = None
        monkeypatch.setattr(paperpdf, "read", self.read)

    def read(self, path):
        with open(path, "rb") as handle:
            said = self.contents.get(handle.read())
        return Facts(path, **(said or {"kind": Kind.UNKNOWN}))

    def holds(self, content, title=TITLE, kind=Kind.DIGITAL, version=0,
              date="", **more):
        """What a PDF of these bytes reads as: a version makes it arXiv's."""
        self.contents[content] = {
            "kind": kind, "titles": [title] if title else [], "pages": 9, "paperlike": True,
            "text": title + "\nIlse Voss\nAbstract\n",
            "arxiv": "2101.00001" if version else "",
            "edition": Edition(version, not version, date), **more}
        return content

    def put(self, name, content):
        (self.folder / name).write_bytes(content)

    def _start(self, catalogue, **how):
        store = zoterosql.Database(str(self.zotero.folder), lambda _line: None)
        self.run = ingest_papers.Run(store, store.load(), catalogue,
                                     str(self.scratch),
                                     **{"writing": True, **how})
        return self.run

    def ingest(self, catalogue, **how):
        run = self._start(catalogue, **how)
        run.ingest(str(self.folder), ingest_papers.pdfs_under(str(self.folder)))
        return run.report

    def phase(self, name, catalogue=None, **how):
        self._start(catalogue, **how).phase(name)
        return self.run.report

    def items(self):
        store = zoterosql.Database(str(self.zotero.folder), lambda _line: None)
        return store.load().items

    def names(self):
        return [pdf.filename for item in self.items() for pdf in item.pdfs]


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def _item_with_pdf(world, content, *, annotated=False, kind="preprint",
                   date="2021-01-05 2021-01-05"):
    item = world.zotero.add("AAAA2222", kind, title=TITLE, date=date,
                            extra="arXiv:2101.00001", creators=[VOSS])
    world.zotero.add_pdf("PDFF2222", "old.pdf", item, content, annotated)


class TestANewPaper:
    def test_it_is_added_whole_and_named(self, world):
        world.put("2101.pdf", world.holds(b"v2", version=2))
        report = world.ingest(Catalogue(PREPRINT), collection="Tides")
        item, = world.items()
        assert (item.item_type, item.date) == ("preprint", "2021-07-05")
        assert world.names() == ["Voss - %s (2021).pdf" % TITLE]
        assert len(report.added) == 1
        assert (world.folder / "2101.pdf").read_bytes() == b"v2"

    def test_one_that_came_out_has_the_published_record(self, world):
        world.put("a.pdf", world.holds(b"v2", version=2))
        world.ingest(Catalogue(PREPRINT, published=PUBLISHED))
        item, = world.items()
        assert (item.item_type, item.doi) == ("journalArticle", "10.1234/tide")
        assert item.arxiv == "2101.00001"
        assert item.fields["abstractNote"] == "We study."

    def test_a_preview_changes_nothing(self, world):
        world.put("a.pdf", world.holds(b"v2", version=2))
        before = world.zotero.path.read_bytes()
        report = world.ingest(Catalogue(PREPRINT), writing=False)
        assert report.added and world.zotero.path.read_bytes() == before

    def test_a_record_the_page_denies_is_not_believed(self, world):
        world.put("a.pdf", world.holds(b"x", "On Wheels and Their Uses",
                                       version=1))
        report = world.ingest(Catalogue(PREPRINT))
        assert not world.items() and "no catalogue" in report.unknown[0]

    def test_a_retraction_is_said(self, world):
        world.put("a.pdf", world.holds(b"v2", version=2))
        gone = Paper(**{**vars(PREPRINT), "retracted": True})
        assert world.ingest(Catalogue(gone)).retracted == [TITLE]


class TestWhatIsNotLookedUp:
    def test_an_invoice(self, world):
        world.put("a.pdf", world.holds(b"x", "Invoice", paperlike=False))
        catalogue = Catalogue(PREPRINT)
        report = world.ingest(catalogue)
        assert not catalogue.asked and "-a takes it" in report.unknown[0]

    def test_a_scan_where_there_is_no_tesseract(self, world, monkeypatch):
        monkeypatch.setattr(ingest_papers.tooldeps, "tool_present",
                            lambda _tool: False)
        world.put("a.pdf", world.holds(b"x", kind=Kind.SCAN, text=""))
        assert "tesseract" in world.ingest(Catalogue()).unknown[0]

    def test_the_same_file_again(self, world):
        _item_with_pdf(world, world.holds(b"v1", version=1))
        world.put("a.pdf", b"v1")
        world.put("b.pdf", b"v1")
        catalogue = Catalogue(PREPRINT)
        report = world.ingest(catalogue)
        assert len(report.unused) == 2 and not catalogue.asked


class TestAPaperTheLibraryHas:
    def test_a_newer_revision_replaces_the_pdf(self, world):
        _item_with_pdf(world, world.holds(b"v1", version=1))
        world.put("a.pdf", world.holds(b"v2", version=2))
        report = world.ingest(Catalogue(PREPRINT))
        item, = world.items()
        assert len(report.improved) == 1 and item.date == "2021-07-05"
        assert world.names() == ["Voss - %s (2021).pdf" % TITLE]
        assert world.zotero.trashed() == {"PDFF2222"}

    def test_notes_on_the_old_pdf_keep_it(self, world):
        _item_with_pdf(world, world.holds(b"v1", version=1), annotated=True)
        world.put("a.pdf", world.holds(b"v2", version=2))
        world.ingest(Catalogue(PREPRINT))
        assert len(world.names()) == 2 and not world.zotero.trashed()

    def test_an_older_or_poorer_one_is_listed_and_left(self, world):
        _item_with_pdf(world, world.holds(b"v2", version=2))
        world.put("old.pdf", world.holds(b"v1", version=1))
        world.put("scan.pdf", world.holds(b"s2", version=2,
                                          kind=Kind.SCAN_OCR))
        report = world.ingest(Catalogue(PREPRINT))
        assert len(report.unused) == 2 and not report.improved
        assert world.names() == ["old.pdf"]

    def test_digital_replaces_a_scan(self, world):
        _item_with_pdf(world, world.holds(b"s", version=2, kind=Kind.SCAN))
        world.put("a.pdf", world.holds(b"v2", version=2))
        assert world.ingest(Catalogue(PREPRINT)).improved
        assert world.zotero.trashed() == {"PDFF2222"}

    def test_of_two_in_the_folder_only_the_better_goes_in(self, world):
        world.put("a.pdf", world.holds(b"v1", version=1))
        world.put("b.pdf", world.holds(b"v2", version=2))
        report = world.ingest(Catalogue(PREPRINT))
        assert report.added[0].startswith("b.pdf")
        assert report.unused[0].startswith("a.pdf")


class TestAFailure:
    def test_a_pdf_that_did_not_store_leaves_no_record(self, world,
                                                      monkeypatch):
        world.put("a.pdf", world.holds(b"v2", version=2))

        def refuse(*_args):
            raise ingest_papers.ZoteroError("the disk is full")
        monkeypatch.setattr(zoterosql.Database, "attach", refuse)
        report = world.ingest(Catalogue(PREPRINT))
        assert "the disk is full" in report.failed[0]
        assert not report.added and not world.items()


class TestThePhases:
    def test_dates(self, world):
        world.zotero.add("AAAA2222", title="One", date="July 2016")
        world.zotero.add("BBBB2222", title="Two", date="2016-07-00 2016-07")
        world.zotero.add("CCCC2222", title="Three", date="03/04/2016")
        world.phase("dates")
        assert sorted(item.date for item in world.items()) == [
            "03/04/2016", "2016-07", "2016-07"]

    def test_a_dry_run_only_says(self, world):
        world.zotero.add("AAAA2222", title="One", date="July 2016")
        world.phase("dates", writing=False)
        assert world.items()[0].date == "July 2016"
        assert not list(world.zotero.folder.glob("*.pre-ingest-papers-*"))

    def test_names_leaves_a_choice_of_pdfs_alone(self, world):
        _item_with_pdf(world, b"v1")
        two = world.zotero.add("BBBB2222", title="Two Files", creators=[VOSS])
        world.zotero.add_pdf("PDFG2222", "x.pdf", two)
        world.zotero.add_pdf("PDFH2222", "y.pdf", two)
        world.phase("names")
        assert sorted(world.names()) == [
            "Voss - %s (2021).pdf" % TITLE, "x.pdf", "y.pdf"]

    def test_metadata_fills_and_never_overwrites(self, world):
        world.zotero.add("AAAA2222", title=TITLE, date="2022",
                         creators=[VOSS])
        world.phase("metadata", Catalogue(PUBLISHED))
        item, = world.items()
        assert (item.date, item.doi) == ("2022", "10.1234/tide")
        assert item.fields["publicationTitle"] == "Journal of Tides"

    def test_metadata_of_another_author_is_not_its(self, world):
        world.zotero.add("AAAA2222", title=TITLE, date="2022",
                         creators=[("Rui", "Tam", "author")])
        world.phase("metadata", Catalogue(PUBLISHED))
        assert world.items()[0].doi == ""

    def test_published(self, world):
        _item_with_pdf(world, b"v1")
        world.phase("published", Catalogue(PREPRINT, published=PUBLISHED))
        item, = world.items()
        assert (item.item_type, item.date) == ("journalArticle", "2022-03")
        assert item.arxiv == "2101.00001" and len(item.pdfs) == 1

    def test_identify_gives_a_loose_pdf_its_record(self, world):
        world.zotero.add_pdf("PDFF2222", "x.pdf", None,
                             world.holds(b"v2", version=2))
        world.phase("identify", Catalogue(PREPRINT))
        item, = world.items()
        assert item.title == TITLE
        assert world.names() == ["Voss - %s (2021).pdf" % TITLE]

    def test_duplicates_keeps_the_fuller_item_and_the_better_pdf(self, world):
        _item_with_pdf(world, world.holds(b"v1", version=1))
        out = world.zotero.add("BBBB2222", title=TITLE, date="2022",
                               DOI="10.1234/tide", creators=[VOSS])
        world.zotero.add_pdf("PDFG2222", "new.pdf", out, world.holds(b"out"))
        world.phase("duplicates")
        item, = world.items()
        assert item.key == "BBBB2222" and world.names() == ["new.pdf"]
        assert world.zotero.trashed() == {"AAAA2222", "PDFF2222"}

    @pytest.mark.parametrize("title,year", [
        (TITLE + ": Further Results", "2021"), (TITLE + ": In Winter", "2022")])
    def test_a_follow_up_is_not_a_duplicate(self, world, title, year):
        world.zotero.add("AAAA2222", title=TITLE, date="2021", creators=[VOSS])
        world.zotero.add("BBBB2222", title=title, date=year, creators=[VOSS])
        world.phase("duplicates")
        assert len(world.items()) == 2

    def test_two_papers_of_one_title_years_apart_stay_two(self, world):
        for key, year in (("AAAA2222", "1998"), ("BBBB2222", "2016")):
            world.zotero.add(key, title=TITLE, date=year, creators=[VOSS])
        world.phase("duplicates")
        assert len(world.items()) == 2


class TestAScan:
    """A bare scan: OCR first, whatever the options, then the models of -A."""

    @pytest.fixture(autouse=True)
    def scan(self, world, monkeypatch):
        world.put("a.pdf", world.holds(b"x", "", kind=Kind.SCAN, text="",
                                       paperlike=False))
        monkeypatch.setattr(ingest_papers.tooldeps, "tool_present",
                            lambda _tool: True)
        monkeypatch.setattr(paperpdf, "pictures", lambda *_: ["1.jpg"])
        self.reads(monkeypatch, "")

    @staticmethod
    def reads(monkeypatch, text):
        monkeypatch.setattr(paperpdf, "ocr", lambda *_: (text, []))

    @staticmethod
    def models(monkeypatch, seen=None, guess=None):
        class Model:
            def lanes(self):
                return 2
        monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
        monkeypatch.setattr(ingest_papers.llmroster, "optional",
                            lambda _task: ([Model()], ""))
        asked = []

        def read_page(*_args, private, kept):
            asked.append(private)
            return seen
        monkeypatch.setattr(ingest_papers.aipaper, "read_page", read_page)
        monkeypatch.setattr(ingest_papers.aipaper, "identify",
                            lambda *_args, **_kw: guess)
        return asked

    def test_ocr_is_enough_without_a_model(self, world, monkeypatch):
        self.reads(monkeypatch, TITLE + "\nIlse Voss\nJournal\nAbstract\n")
        asked = self.models(monkeypatch)
        assert world.ingest(Catalogue(PREPRINT)).added and not asked

    def test_each_step_counts_only_the_pdfs_it_takes(self, world, monkeypatch):
        """The scan alone is read with OCR and shown to the model; without
        text it is not one to search the web for."""
        world.put("b.pdf", world.holds(b"v2", version=2))
        self.models(monkeypatch)
        counted = []
        counting = ingest_papers.Run._counting

        def noted(label, total):
            counted.append((label, total))
            return counting(label, total)
        monkeypatch.setattr(ingest_papers.Run, "_counting",
                            staticmethod(noted))
        world.ingest(Catalogue(PREPRINT))
        steps = dict(counted)
        assert steps["Looking up papers"] == 2
        assert steps["Reading scans"] == 1
        assert steps["Showing pages to the model"] == 1
        assert "Searching the web for papers" not in steps

    def test_without_ai_the_rest_is_listed(self, world):
        assert "OCR found no text" in world.ingest(Catalogue()).unknown[0]

    def test_a_vision_model_reads_what_ocr_could_not(self, world,
                                                     monkeypatch):
        asked = self.models(monkeypatch, Reading(True, TITLE, ("I. Voss",)))
        assert world.ingest(Catalogue(PREPRINT)).added
        # nothing said it was a paper, so only a local model may see it
        assert asked == [True]

    def test_another_authors_paper_of_that_title_is_not_it(self, world,
                                                           monkeypatch):
        self.models(monkeypatch, Reading(True, TITLE, ("Rui Tam",)))
        assert world.ingest(Catalogue(PREPRINT)).unknown

    def test_what_it_calls_no_paper_is_not_looked_up(self, world,
                                                     monkeypatch):
        self.models(monkeypatch, Reading(False, "Invoice 12"),
                    Paper(TITLE, PREPRINT.creators))
        catalogue = Catalogue(PREPRINT)
        assert "no paper" in world.ingest(catalogue).unknown[0]
        assert not catalogue.asked

    def test_the_searching_models_lead_is_looked_up(self, world, monkeypatch):
        self.reads(monkeypatch, "Journal\nAbstract\n%s\nIlse Voss" % TITLE)
        self.models(monkeypatch, guess=Paper(TITLE, PREPRINT.creators,
                                             arxiv="2101.00001"))
        world.ingest(Catalogue(PREPRINT))
        assert world.items()[0].item_type == "preprint"

    def test_a_lead_the_page_denies_is_dropped(self, world, monkeypatch):
        self.reads(monkeypatch, "Journal\nAbstract\nWheels\nTam\n")
        self.models(monkeypatch, guess=Paper(TITLE, PREPRINT.creators,
                                             url="https://example.org"))
        assert world.ingest(Catalogue(PREPRINT)).unknown
        assert not world.items()


class TestFolderMatching:
    """Under -A, new papers are filed into existing Zotero folders they
    naturally fit into."""

    @staticmethod
    def _seed_folders(world):
        ocean = world.zotero.add_collection("COLL1111", "Oceanography")
        tides = world.zotero.add_collection("COLL2222", "Tides", parent=ocean)
        ml = world.zotero.add_collection("COLL3333", "Machine Learning")
        existing = world.zotero.add("EXST1111", title="Tidal Waves in Estuaries",
                                    date="2019", creators=[VOSS])
        world.zotero.file_in(existing, tides)
        return ocean, tides, ml

    @staticmethod
    def _enable_ai(monkeypatch, chosen):
        class Model:
            def lanes(self):
                return 2
        monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
        monkeypatch.setenv(ingest_papers.aipaper.COLLECTION_SWITCH_VARIABLE,
                           "on")
        monkeypatch.setattr(ingest_papers.llmroster, "optional",
                            lambda _task: ([Model()], ""))
        asked = []

        def fake_choose_batch(items, library, **_kw):
            for paper, _excerpt in items:
                asked.append((paper.title, library.collection_paths()))
            return [list(chosen) for _ in items]

        monkeypatch.setattr(ingest_papers.aipaper, "choose_collections_batch",
                            fake_choose_batch)
        return asked

    def test_new_paper_is_filed_into_matching_folder_with_ai(
            self, world, monkeypatch):
        self._seed_folders(world)
        asked = self._enable_ai(monkeypatch, ["COLL2222"])
        world.put("2101.pdf", world.holds(b"v2", version=2))
        report = world.ingest(Catalogue(PREPRINT))
        added = [item for item in world.items() if item.title == TITLE]
        assert len(added) == 1
        assert added[0].collections == ["COLL2222"]
        assert "[Oceanography / Tides]" in report.added[0]
        assert len(asked) == 1

    def test_without_ai_no_folder_model_is_asked(self, world, monkeypatch):
        self._seed_folders(world)
        asked = self._enable_ai(monkeypatch, ["COLL2222"])
        monkeypatch.delenv(runcontext.AI_VARIABLE, raising=False)
        world.put("2101.pdf", world.holds(b"v2", version=2))
        report = world.ingest(Catalogue(PREPRINT))
        added = [item for item in world.items() if item.title == TITLE]
        assert added[0].collections == []
        assert "[Oceanography / Tides]" not in report.added[0]
        assert not asked

    def test_without_folders_no_folder_model_is_asked(self, world, monkeypatch):
        asked = self._enable_ai(monkeypatch, ["COLL2222"])
        world.put("2101.pdf", world.holds(b"v2", version=2))
        world.ingest(Catalogue(PREPRINT))
        assert not asked

    def test_existing_paper_does_not_ask_for_folders(self, world, monkeypatch):
        self._seed_folders(world)
        _item_with_pdf(world, world.holds(b"v1", version=1))
        asked = self._enable_ai(monkeypatch, ["COLL2222"])
        world.put("a.pdf", world.holds(b"v2", version=2))
        world.ingest(Catalogue(PREPRINT))
        assert not asked

    def test_preview_shows_matched_folder_without_writing(
            self, world, monkeypatch):
        self._seed_folders(world)
        self._enable_ai(monkeypatch, ["COLL2222"])
        world.put("2101.pdf", world.holds(b"v2", version=2))
        before = world.zotero.path.read_bytes()
        report = world.ingest(Catalogue(PREPRINT), writing=False)
        assert "[Oceanography / Tides]" in report.added[0]
        assert world.zotero.path.read_bytes() == before

    def test_explicit_collection_and_ai_folder_both_apply(
            self, world, monkeypatch):
        self._seed_folders(world)
        self._enable_ai(monkeypatch, ["COLL2222"])
        world.put("2101.pdf", world.holds(b"v2", version=2))
        world.ingest(Catalogue(PREPRINT), collection="Inbox")
        added = [item for item in world.items() if item.title == TITLE][0]
        names = {world.zotero.ask(
            "SELECT collectionName FROM collections WHERE key = ?", k)[0][0]
            for k in added.collections}
        assert names == {"Inbox", "Tides"}


class TestDateCompletionPhase:
    """`-O dates` reformats dates, then fills missing dates, then fills
    missing months and days on partial dates - via catalogues, or directly via
    AI web search under -A."""

    def test_catalogue_fills_missing_then_partial_dates(self, world):
        world.zotero.add("AAAA2222", title=TITLE, creators=[VOSS],
                         DOI="10.1234/tide")
        world.zotero.add("BBBB2222", title="Tidal Resonance", date="2021",
                         creators=[VOSS], DOI="10.1234/res")
        world.zotero.add("CCCC2222", title="Coastal Drift", date="2022-03",
                         creators=[VOSS], DOI="10.1234/drift")
        world.zotero.add("DDDD2222", title="Wrong Year", date="2019",
                         creators=[VOSS], DOI="10.1234/wrong")
        catalogue = Catalogue(
            Paper(TITLE, [Creator("Ilse", "Voss")], "2022-03-14",
                  "journalArticle", doi="10.1234/tide"),
            Paper("Tidal Resonance", [Creator("Ilse", "Voss")], "2021-07-05",
                  "journalArticle", doi="10.1234/res"),
            Paper("Coastal Drift", [Creator("Ilse", "Voss")], "2022-03-20",
                  "journalArticle", doi="10.1234/drift"),
            Paper("Wrong Year", [Creator("Ilse", "Voss")], "2020-05-01",
                  "journalArticle", doi="10.1234/wrong"),
        )
        world.phase("dates", catalogue)
        dates = {item.key: item.date for item in world.items()}
        assert dates == {
            "AAAA2222": "2022-03-14",
            "BBBB2222": "2021-07-05",
            "CCCC2222": "2022-03-20",
            "DDDD2222": "2019",
        }
        assert catalogue.asked == 4

    def test_with_ai_asks_catalogues_first_then_ai_for_unresolved(
            self, world, monkeypatch):
        world.zotero.add("AAAA2222", title="Partial One", date="2021",
                         creators=[VOSS])
        world.zotero.add("BBBB2222", title="Missing One", creators=[VOSS])
        world.zotero.add("CCCC2222", title=TITLE, date="2022",
                         creators=[VOSS], DOI="10.1234/tide")

        class Model:
            def lanes(self):
                return 1
        monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
        monkeypatch.setenv(ingest_papers.aipaper.DATE_SWITCH_VARIABLE, "on")
        monkeypatch.setattr(ingest_papers.llmroster, "optional",
                            lambda _task: ([Model()], ""))
        order = []

        def fake_find_date(item, *, current="", **_kw):
            order.append((item.title, current))
            return "2020-04-12" if not current else "2021-09-08"

        monkeypatch.setattr(ingest_papers.aipaper, "find_date", fake_find_date)
        catalogue = Catalogue(PUBLISHED)
        world.phase("dates", catalogue)
        assert catalogue.asked >= 1
        # PUBLISHED resolved CCCC2222 (2022 -> 2022-03) via catalogue, so AI
        # was only called for the two unresolved items, missing before partial.
        assert order == [("Missing One", ""), ("Partial One", "2021")]
        dates = {item.key: item.date for item in world.items()}
        assert dates == {"AAAA2222": "2021-09-08", "BBBB2222": "2020-04-12",
                         "CCCC2222": "2022-03"}


class TestFoldersPhase:
    """-O folders files unfiled items into existing collections under -A."""

    @staticmethod
    def _seed(world):
        ocean = world.zotero.add_collection("COLL1111", "Oceanography")
        world.zotero.add_collection("COLL2222", "Tides", ocean)
        filed_id = world.zotero.add("FILED111", title="Already Filed Paper",
                                    date="2020")
        world.zotero.file_in(filed_id, ocean)
        world.zotero.add("UNFIL222", title="Unfiled Tidal Study", date="2021",
                         abstractNote="Slow tides in coastal estuaries.")

    @staticmethod
    def _enable_ai(monkeypatch, picked):
        class Model:
            name = "stub"

            def lanes(self):
                return 1

        monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
        monkeypatch.setenv(ingest_papers.aipaper.COLLECTION_SWITCH_VARIABLE,
                           "on")
        monkeypatch.setattr(
            ingest_papers.llmroster, "optional",
            lambda task: ([Model()], "")
            if task is ingest_papers.llmroster.PAPER_COLLECTION
            else ([], "off"))
        asked = []

        def fake_choose_batch(items, _library, **_kw):
            for paper, _excerpt in items:
                asked.append(paper.title)
            return [list(picked) for _ in items]

        monkeypatch.setattr(ingest_papers.aipaper, "choose_collections_batch",
                            fake_choose_batch)
        return asked

    def test_files_unfiled_items_only_and_skips_already_filed(
            self, world, monkeypatch):
        self._seed(world)
        asked = self._enable_ai(monkeypatch, ["COLL2222"])
        before = world.zotero.path.read_bytes()
        world.phase("folders", writing=False)
        assert world.zotero.path.read_bytes() == before
        assert asked == ["Unfiled Tidal Study"]

        world.phase("folders", writing=True)
        by_key = {item.key: item.collections for item in world.items()}
        assert by_key["FILED111"] == ["COLL1111"]
        assert by_key["UNFIL222"] == ["COLL2222"]

    def test_phase_does_nothing_without_ai(self, world, monkeypatch):
        self._seed(world)
        asked = self._enable_ai(monkeypatch, ["COLL2222"])
        monkeypatch.delenv(runcontext.AI_VARIABLE, raising=False)
        world.phase("folders", writing=True)
        assert not asked
        by_key = {item.key: item.collections for item in world.items()}
        assert by_key["UNFIL222"] == []

    def test_cli_refuses_explicit_folders_without_ai(
            self, monkeypatch, capsys):
        runcontext.reset()
        monkeypatch.delenv(runcontext.AI_VARIABLE, raising=False)
        rc = ingest_papers.main(["-O", "folders"], program="ingest-papers")
        assert rc == 1
        assert "needs -A" in capsys.readouterr().err


def test_hidden_files_and_folders_are_not_input(tmp_path):
    (tmp_path / ".hidden").mkdir()
    for name in ("b.PDF", "a.pdf", ".c.pdf", ".hidden/d.pdf", "e.txt"):
        (tmp_path / name).touch()
    assert [os.path.basename(path) for path in ingest_papers.pdfs_under(
        str(tmp_path))] == ["a.pdf", "b.PDF"]


def test_what_is_stored_by_the_name_rule_needs_no_second_rename(world):
    _item_with_pdf(world, b"v1")
    world.phase("names")
    name, = world.names()
    assert name == papers.file_name(TITLE, [Creator("Ilse", "Voss")], "2021")
    world.phase("names")
    assert world.names() == [name]


class TestMoveUsedAndOverrides:
    def test_move_used_moves_ingested_and_keeps_unmatched(self, world,
                                                          tmp_path):
        done = tmp_path / "done"
        world.put("known.pdf", world.holds(b"v2", version=2))
        world.put("mystery.pdf", b"unreadable")
        report = world.ingest(Catalogue(PREPRINT), move_used=str(done))
        assert len(report.added) == 1 and len(report.unknown) == 1
        assert not (world.folder / "known.pdf").exists()
        assert (done / "known.pdf").read_bytes() == b"v2"
        assert (world.folder / "mystery.pdf").exists()

    def test_overrides_writes_unmatched_and_resolves_on_rerun(self, world,
                                                              tmp_path):
        tsv = tmp_path / "overrides.tsv"
        world.put("scan.pdf", b"unreadable")
        report = world.ingest(Catalogue(PUBLISHED), overrides=str(tsv))
        assert len(report.unknown) == 1
        assert "scan.pdf\t\t" in tsv.read_text(encoding="utf-8")

        tsv.write_text("# path\tidentifier\treason\nscan.pdf\t10.1234/tide\t\n",
                       encoding="utf-8")
        report2 = world.ingest(Catalogue(PUBLISHED), overrides=str(tsv))
        assert len(report2.added) == 1
        assert world.items()[0].doi == "10.1234/tide"

    def test_an_address_leads_the_model_and_outlives_a_preview(
            self, world, tmp_path, monkeypatch):
        page = "https://example.org/tides"
        asked = []

        class Model:
            def lanes(self):
                return 1

        def identify(_name, _text, *, address="", **_kw):
            asked.append(address)
            return Paper(TITLE, PREPRINT.creators) if address else None

        monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
        monkeypatch.setattr(ingest_papers.llmroster, "optional",
                            lambda _task: ([Model()], ""))
        monkeypatch.setattr(ingest_papers.aipaper, "read_page",
                            lambda *_a, **_kw: None)
        monkeypatch.setattr(ingest_papers.paperpdf, "pictures",
                            lambda *_a, **_kw: [])
        monkeypatch.setattr(ingest_papers.aipaper, "identify", identify)
        tsv = tmp_path / "overrides.tsv"
        tsv.write_text("known.pdf\t%s\t\n" % page, encoding="utf-8")
        # Reads like no paper: the address says it is one.
        world.put("known.pdf", world.holds(b"a", paperlike=False))
        world.put("mystery.pdf", world.holds(b"b", title="Wheels"))
        report = world.ingest(Catalogue(), overrides=str(tsv))
        assert sorted(asked) == ["", page]
        assert len(report.added) == 1 and world.items()[0].fields["url"] == page
        assert "mystery.pdf" in report.unknown[0] and report.advice
        assert "known.pdf\t%s\t" % page in tsv.read_text(encoding="utf-8")

    def test_an_address_another_pdf_links_to_is_filled_in(self, world,
                                                          tmp_path):
        page = "https://example.org/The-Slow-Turning-of-the-Tides/paper.pdf"
        tsv = tmp_path / "overrides.tsv"
        world.put("tides.pdf", world.holds(b"a"))
        world.put("wheels.pdf", world.holds(b"b", title="Wheels",
                                            links=[page]))
        report = world.ingest(Catalogue(), overrides=str(tsv))
        written = tsv.read_text(encoding="utf-8")
        assert "tides.pdf\t%s\t" % page in written
        assert "wheels.pdf\t\t" in written
        assert page in "".join(report.unknown)

    def test_a_paper_its_metadata_names_is_not_shown_to_a_model(
            self, world, monkeypatch):
        shown = TestAScan.models(monkeypatch)
        monkeypatch.setattr(ingest_papers.paperpdf, "pictures",
                            lambda *_a, **_kw: [])
        world.put("a.pdf", world.holds(b"a", stated=TITLE, author="Voss"))
        world.ingest(Catalogue())
        assert not shown
        world.put("b.pdf", world.holds(b"b", stated=TITLE))
        world.ingest(Catalogue())
        assert len(shown) == 1


class TestIdentifiedDate:
    def test_a_printed_day_upgrades_a_month_only_answer(self):
        assert ingest_papers._identified_date(
            "2026-12", "Voss\nDecember 30, 2026\nAbstract") == "2026-12-30"

    def test_a_matching_later_printed_day_upgrades_past_an_earlier_header_date(self):
        text = ("Received: October 31, 2025; Accepted: November 20, 2025; "
                "Published: December 30, 2026")
        assert ingest_papers._identified_date("2026-12", text) == "2026-12-30"

    def test_an_empty_answer_takes_a_printed_day(self):
        assert (ingest_papers._identified_date(
            "", "dated June 1, 2016") == "2016-06-01")

    def test_an_empty_answer_ignores_dates_in_body_prose(self):
        text = ("The Slow Turning of the Tides\nIlse Voss\nAbstract\n"
                "On March 11, 2020, measurements began.")
        assert ingest_papers._identified_date("", text) == ""

    def test_a_fuller_reading_stands_against_a_printed_one(self):
        assert (ingest_papers._identified_date(
            "2026-12-31", "dated December 30, 2026") == "2026-12-31")

    def test_nothing_printed_keeps_what_the_model_read(self):
        assert (ingest_papers._identified_date(
            "2026-12", "no dates here") == "2026-12")

    def test_the_day_the_paper_prints_beats_the_models_month(
            self, world, tmp_path, monkeypatch):
        page = "https://example.org/tides"

        class Model:
            def lanes(self):
                return 1

        def identify(_name, _text, *, address="", **_kw):
            return (Paper(TITLE, [Creator("Ilse", "Voss")], "2026-12")
                    if address else None)

        monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
        monkeypatch.setattr(ingest_papers.llmroster, "optional",
                            lambda _task: ([Model()], ""))
        monkeypatch.setattr(ingest_papers.aipaper, "read_page",
                            lambda *_a, **_kw: None)
        monkeypatch.setattr(ingest_papers.paperpdf, "pictures",
                            lambda *_a, **_kw: [])
        monkeypatch.setattr(ingest_papers.aipaper, "identify", identify)
        tsv = tmp_path / "overrides.tsv"
        tsv.write_text("known.pdf\t%s\t\n" % page, encoding="utf-8")
        world.put("known.pdf", world.holds(
            b"a", text=TITLE + "\nIlse Voss\nDecember 30, 2026\nAbstract\n"))
        report = world.ingest(Catalogue(), overrides=str(tsv))
        assert len(report.added) == 1
        assert world.items()[0].date == "2026-12-30"


class TestReferenceListAndNewPhases:
    def test_ingest_list_adds_reference_and_attaches_oa_pdf(self, world,
                                                            tmp_path):
        bib = tmp_path / "refs.bib"
        bib.write_text(
            "@article{voss2022,\n  title={The Slow Turning of the Tides},\n"
            "  doi={10.1234/tide}\n}\n", encoding="utf-8")
        run = world._start(Catalogue(PUBLISHED))
        run.ingest_list(str(bib))
        assert len(run.report.added) == 1
        item, = world.items()
        assert item.doi == "10.1234/tide"
        assert len(item.pdfs) == 1

    def test_pdfs_phase_downloads_missing_oa_pdf(self, world):
        world.zotero.add("AAAA2222", "journalArticle", title=TITLE,
                         date="2022-03", DOI="10.1234/tide", creators=[VOSS])
        world.phase("pdfs", Catalogue(PUBLISHED))
        item, = world.items()
        assert len(item.pdfs) == 1

    def test_ocr_phase_replaces_raw_scan_and_keeps_annotated(self, world,
                                                             monkeypatch):
        titles = []

        def fake_prepare(src, folder, steps, judge):
            assert steps == ("straighten",)
            straight = os.path.join(folder, "straight.pdf")
            shutil.copyfile(src, straight)
            return scanprep.Prepared(straight, scanprep.Report({1: 2.0}, {1: 90}))

        def fake_ocr(src, dest, title, turned, slanted):
            assert os.path.basename(src) == "straight.pdf" and turned == {1: 90}
            assert list(slanted) == [1]
            titles.append(title)
            with open(dest, "wb") as handle:
                handle.write(b"%PDF-1.7\nocr\n")
            return "tesseract"

        monkeypatch.setattr(ingest_papers.scanprep, "prepare", fake_prepare)
        monkeypatch.setattr(ingest_papers.pdfocr, "missing_tools", list)
        monkeypatch.setattr(ingest_papers.pdfocr, "add_text_layer", fake_ocr)
        _item_with_pdf(world, world.holds(b"raw", kind=Kind.SCAN,
                                          version=1))
        world.phase("ocr")
        item, = world.items()
        assert len(item.pdfs) == 1
        assert item.pdfs[0].filename == "old.pdf"
        assert titles == [item.title]

    def test_retracted_phase_tags_and_reports(self, world):
        world.zotero.add("AAAA2222", "journalArticle", title=TITLE,
                         date="2022-03", DOI="10.1234/tide", creators=[VOSS])
        gone = Paper(**{**vars(PUBLISHED), "retracted": True})
        report = world.phase("retracted", Catalogue(gone))
        assert report.retracted == [TITLE]
        item, = world.items()
        assert ("retracted", 1) in item.tags

    def test_tags_phase_adds_catalogue_tags_without_duplicates(self, world):
        world.zotero.add("AAAA2222", "journalArticle", title=TITLE,
                         date="2022-03", DOI="10.1234/tide", creators=[VOSS])
        tagged = Paper(**{**vars(PUBLISHED),
                          "tags": ["Oceanography", "Tides"]})
        world.phase("tags", Catalogue(tagged))
        item, = world.items()
        assert sorted(t for t, _ in item.tags) == ["Oceanography", "Tides"]
        # Second run is a no-op
        world.phase("tags", Catalogue(tagged))
        item, = world.items()
        assert sorted(t for t, _ in item.tags) == ["Oceanography", "Tides"]
