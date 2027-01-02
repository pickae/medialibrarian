"""ocr-documents: which documents a tree holds, and what becomes of each."""

from __future__ import annotations

import os
import subprocess
import zipfile
from pathlib import Path

import pytest

from medialib.cli import ocr_documents
from medialib.lib import (
    aiads,
    aidocumentads,
    ailatex,
    djvu,
    imagepdf,
    latexbuild,
    llmroster,
    pageorder,
    pdfocr,
    pdfpictures,
    resolutionlimit,
    runcontext,
    scanprep,
    tooldeps,
)
from tests import blackbox, pdfs


def _touch(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


def _zip(path, *names):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, name)


@pytest.mark.fs
class TestDocuments:
    def _found(self, root):
        return {one.target: [os.path.basename(name) for name in one.members]
                for one in ocr_documents.documents(str(root))}

    def test_pdfs_and_folders_of_images(self, tmp_path):
        _touch(tmp_path, "a/Report.PDF", "a/letter/page 10.jpg",
               "a/letter/page 2.jpg", "a/letter/notes.txt", "a/.hidden.pdf",
               "__MACOSX/b.pdf")
        assert self._found(tmp_path) == {
            "a/Report": [], "a/letter": ["page 2.jpg", "page 10.jpg"]}

    def test_images_in_the_input_itself_are_named_after_it(self, tmp_path):
        _touch(tmp_path / "scans", "1.tif", "2.tif")
        assert self._found(tmp_path / "scans") == {"scans": ["1.tif", "2.tif"]}

    def test_archives_of_images_and_of_pdfs(self, tmp_path):
        _zip(tmp_path / "book.zip", "p/2.jpg", "p/1.jpg", "__MACOSX/p/._1.jpg")
        _zip(tmp_path / "comic.cbz", "1.png")
        _zip(tmp_path / "one.zip", "some/name.pdf")
        _zip(tmp_path / "box.zip", "a.pdf", "in/b.pdf")
        _zip(tmp_path / "none.zip", "a.txt")
        assert self._found(tmp_path) == {
            "book": ["1.jpg", "2.jpg"], "comic": ["1.png"], "one": ["name.pdf"],
            "box/a": ["a.pdf"], "box/in/b": ["b.pdf"]}

    def test_no_two_go_to_the_same_place(self, tmp_path):
        _touch(tmp_path, "Letter.pdf", "letter/1.jpg")
        _zip(tmp_path / "letter.zip", "1.jpg")
        assert sorted(self._found(tmp_path)) == ["Letter", "letter-2", "letter-3"]


@pytest.fixture
def tools(monkeypatch):
    """Every tool there, with ones that write what they were given."""
    monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_k: 0)
    monkeypatch.setattr(pdfocr, "missing_tools", lambda: [])
    monkeypatch.setattr(pdfocr, "pages_to_read", lambda path: (
        [] if "digital" in path else [1]))
    monkeypatch.setattr(pdfocr, "is_signed", lambda _path: False)

    def bound(images, dest, _folder):
        with open(dest, "w", encoding="utf-8") as handle:
            for image in images:
                with open(image, encoding="utf-8") as held:
                    handle.write(held.read() + ";")
        return len(images)

    def read(src, dest, **_options):
        if "digital" in src or "broken" in src:
            return ""
        with open(src, encoding="utf-8") as held, \
                open(dest, "w", encoding="utf-8") as handle:
            handle.write("read " + held.read())
        return "tesseract"

    def prepare(src, scratch, steps, judge):
        if not steps or "crooked" not in os.path.basename(src):
            return scanprep.Prepared(src, scanprep.Report())
        straight = os.path.join(scratch, "straight.pdf")
        with open(src, encoding="utf-8") as held, \
                open(straight, "w", encoding="utf-8") as handle:
            handle.write("straight " + held.read())
        return scanprep.Prepared(straight, scanprep.Report({1: 1.5, 3: -2.0},
                                                           {1: 90}))

    def from_djvu(src, dest):
        if "broken" in os.path.basename(src):
            raise djvu.DjvuError("%s could not be decoded from DjVu"
                                 % os.path.basename(src))
        with open(src, encoding="utf-8") as held, \
                open(dest, "w", encoding="utf-8") as handle:
            handle.write("djvu:" + held.read())

    def to_djvu(src, dest, *, limit=resolutionlimit.NONE, jobs=None):
        with open(src, encoding="utf-8") as held, \
                open(dest, "w", encoding="utf-8") as handle:
            handle.write("as-djvu(" + held.read() + ")")

    monkeypatch.setattr(scanprep, "prepare", prepare)
    monkeypatch.setattr(imagepdf, "write", bound)
    monkeypatch.setattr(djvu, "to_pdf", from_djvu)
    monkeypatch.setattr(djvu, "from_pdf", to_djvu)
    monkeypatch.setattr(pdfocr, "add_text_layer", read)


@pytest.mark.fs
class TestSearchable:
    def _run(self, tmp_path, *options):
        return ocr_documents.main(
            [*options, str(tmp_path / "in"), str(tmp_path / "out")])

    def _held(self, tmp_path):
        return {name: (tmp_path / "out" / name).read_text(encoding="utf-8")
                for name in blackbox.tree_of(tmp_path / "out")
                if (tmp_path / "out" / name).is_file()}

    def test_every_kind_of_document(self, tmp_path, tools, capsys):
        _touch(tmp_path / "in", "a/report.pdf", "a/digital.pdf", "b/1.jpg", "b/2.jpg")
        _zip(tmp_path / "in" / "book.zip", "2.jpg", "1.jpg")
        _zip(tmp_path / "in" / "box.zip", "x.pdf", "y.pdf")
        assert self._run(tmp_path) == 0
        assert self._held(tmp_path) == {
            "a/report.pdf": "read x", "a/digital.pdf": "x", "b.pdf": "read x;x;",
            "book.pdf": "read 1.jpg;2.jpg;", "box/x.pdf": "read x.pdf",
            "box/y.pdf": "read y.pdf"}
        assert "6 of 6 document(s) made, 1 of them copied" in capsys.readouterr().err

    def test_a_single_pdf_or_archive(self, tmp_path, tools):
        _touch(tmp_path / "in", "report.pdf", "other.pdf")
        _zip(tmp_path / "book.zip", "2.jpg", "1.jpg")
        for name in ("in/report.pdf", "book.zip"):
            assert ocr_documents.main([str(tmp_path / name), str(tmp_path / "out")]) == 0
        assert self._held(tmp_path) == {"report.pdf": "read x",
                                        "book.pdf": "read 1.jpg;2.jpg;"}

    def test_one_that_fails_does_not_stop_the_others(self, tmp_path, tools, capsys):
        _touch(tmp_path / "in", "broken.pdf", "report.pdf")
        assert self._run(tmp_path) == 1
        assert self._held(tmp_path) == {"report.pdf": "read x"}
        assert "failed: broken" in capsys.readouterr().err

    def test_the_crop_is_passed_on_and_told(self, tmp_path, tools, monkeypatch,
                                            capsys):
        _touch(tmp_path / "in", "report.pdf")
        given = []
        read = pdfocr.add_text_layer

        def cropping(src, dest, *, crop=None, **told):
            given.append(crop)
            if crop is not None:
                crop.cropped, crop.larger, crop.empty = 9, [4], [6, 7]
            return read(src, dest, **told)
        monkeypatch.setattr(pdfocr, "add_text_layer", cropping)
        assert self._run(tmp_path) == 0 and given == [None]
        assert self._run(tmp_path, "-c", "-R", "output") == 0
        assert ("9 page(s) cropped, larger than the rest: page 4, empty: "
                "pages 6, 7") in capsys.readouterr().err
        monkeypatch.setenv("documentScanPrep", "crop")
        assert self._run(tmp_path, "-R", "output") == 0 and given[-1] is not None

    def test_what_is_there_is_made_again_only_when_told(self, tmp_path, tools):
        _touch(tmp_path / "in", "report.pdf")
        _touch(tmp_path / "out", "report.pdf")
        assert self._run(tmp_path) == 0
        assert self._held(tmp_path) == {"report.pdf": "x"}
        assert self._run(tmp_path, "-R", "output") == 0
        assert self._held(tmp_path) == {"report.pdf": "read x"}

    @pytest.mark.parametrize("said,limit", [
        ("2960", resolutionlimit.Limit(2960)),
        ("2000w", resolutionlimit.Limit(width=2000)),
        ("", resolutionlimit.Limit(dpi=300))])
    def test_the_limit_is_put_on_every_document(self, tmp_path, tools,
                                                monkeypatch, said, limit):
        _touch(tmp_path / "in", "report.pdf", "digital.pdf", "digital-signed.pdf")
        limits = []
        read = pdfocr.add_text_layer
        monkeypatch.setattr(pdfocr, "add_text_layer", lambda src, dest, **told: (
            limits.append(told["limit"]), read(src, dest, **told))[1])
        monkeypatch.setattr(pdfocr, "is_signed", lambda path: "signed" in path)

        def shrink(src, dest, way, *, limit):
            Path(dest).write_text("%s %s %s" % (
                way, str(limit), Path(src).read_text(encoding="utf-8")),
                encoding="utf-8")
            return True

        monkeypatch.setattr(pdfpictures, "shrink", shrink)
        assert self._run(tmp_path, *(["-m", said] if said else [])) == 0
        assert limits == [limit] * 3
        assert self._held(tmp_path) == {
            "report.pdf": "read x", "digital.pdf": "keep %s x" % str(limit),
            "digital-signed.pdf": "x"}
        assert (tmp_path / "in" / "digital.pdf").read_bytes() == b"x"

    def test_crooked_pages_are_straightened_first(self, tmp_path, tools,
                                                  monkeypatch, capsys):
        _touch(tmp_path / "in", "crooked.pdf", "report.pdf")
        turned = []
        read = pdfocr.add_text_layer
        monkeypatch.setattr(pdfocr, "add_text_layer", lambda src, dest, **told: (
            turned.append((told["turned"], sorted(told["slanted"]))),
            read(src, dest, **told))[1])
        assert self._run(tmp_path) == 0
        assert self._held(tmp_path) == {"crooked.pdf": "read straight x",
                                        "report.pdf": "read x"}
        assert "read by tesseract, 2 page(s) straightened" in \
            capsys.readouterr().err
        # How the pages face is known by then.
        assert sorted(turned, key=str) == [({1: 90}, [1, 3]), ({}, [])]
        assert (tmp_path / "in" / "crooked.pdf").read_bytes() == b"x"

    def test_unless_the_setting_says_none(self, tmp_path, tools, monkeypatch):
        monkeypatch.setenv("documentScanPrep", "none")
        _touch(tmp_path / "in", "crooked.pdf")
        assert self._run(tmp_path) == 0
        assert self._held(tmp_path) == {"crooked.pdf": "read x"}

    def test_ad_pages_go_once_sheets_are_apart(self, tmp_path, tools,
                                               monkeypatch, capsys):
        """The third page of four, which is the first half of the second sheet."""
        _touch(tmp_path / "in", "scans/cover.jpg", "scans/2.jpg", "book.pdf",
               "digital.pdf")
        told = {}

        def prepare(src, _scratch, _steps, judge):
            split = () if "digital" in src else (1, 2)
            return scanprep.Prepared(src, scanprep.Report(
                {1: 1.0, 3: 2.0, 4: 3.0}, {4: 90}, split))

        def check(src, scratch, *, doc_name, page_names, **_told):
            told[doc_name] = page_names(4)
            assert any(map(pageorder.is_cover_name, told[doc_name])) \
                == (doc_name == "scans")
            trimmed = os.path.join(scratch, "trimmed.pdf")
            Path(trimmed).write_text("trimmed", encoding="utf-8")
            return aidocumentads.Checked(trimmed, (3,))

        def read(_src, dest, *, turned, slanted, **_told):
            assert (slanted, turned) == ({1: 1.0, 3: 3.0}, {3: 90})
            Path(dest).write_text("read", encoding="utf-8")
            return "tesseract"

        monkeypatch.setattr(scanprep, "prepare", prepare)
        monkeypatch.setattr(aidocumentads, "filter_pdf_ads", check)
        monkeypatch.setattr(pdfocr, "add_text_layer", read)
        assert self._run(tmp_path) == 0
        assert set(self._held(tmp_path)) == {"scans.pdf", "book.pdf", "digital.pdf"}
        assert told == {
            "scans": ["cover.jpg (1 of 2)", "cover.jpg (2 of 2)", "2.jpg (1 of 2)",
                      "2.jpg (2 of 2)"],
            "book": ["page 1", "page 2", "page 3", "page 4"],
            "digital": ["page 1", "page 2", "page 3", "page 4"]}
        assert "2 sheet(s) split into 4 pages, 3 page(s) straightened, " \
            "1 ad page(s) dropped" in capsys.readouterr().err


def _verdicts(ads):
    """A model that finds an ad on each of the pages ``ads``."""
    def check(paths, **_told):
        return [aiads.Verdict("ad" if at in ads else "book", "high")
                for at in range(1, len(paths) + 1)]
    return check


@pytest.fixture
def looking(monkeypatch):
    """A run under -A with a vision model."""
    class Model:
        @staticmethod
        def lanes():
            return 1

    monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
    monkeypatch.setattr(llmroster, "require", lambda *_a: Model)
    monkeypatch.setattr(aiads, "models_for", lambda _kind: [Model])
    monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_k: 0)


@pytest.mark.fs
class TestOnlyAds:
    def _run(self, tmp_path, *options, given="in"):
        return ocr_documents.main(["-O", "ads", *options, str(tmp_path / given),
                                  str(tmp_path / "out")])

    def _held(self, tmp_path):
        return {name: (tmp_path / "out" / name).read_text(encoding="utf-8")
                for name in blackbox.tree_of(tmp_path / "out")
                if (tmp_path / "out" / name).is_file()}

    @pytest.fixture(autouse=True)
    def answers(self, looking, monkeypatch):
        """What the check finds, by the name of the PDF."""
        found = {
            "ads": aidocumentads.Checked("", (4, 17)),
            "part": aidocumentads.Checked("", (), "", (3,)),
            "locked": aidocumentads.Checked("", (), "it needs a password")}

        def check(src, scratch, *, doc_name, **_told):
            assert "signed" not in src
            one = found.get(os.path.basename(doc_name), aidocumentads.Checked(""))
            if not one.dropped:
                return one._replace(path=src)
            trimmed = os.path.join(scratch, "trimmed.pdf")
            Path(trimmed).write_text("trimmed", encoding="utf-8")
            return one._replace(path=trimmed)

        def never(*_a, **_k):
            raise AssertionError("only the ads were to be taken out")
        monkeypatch.setattr(aidocumentads, "filter_pdf_ads", check)
        monkeypatch.setattr(pdfocr, "is_signed", lambda path: "signed" in path)
        for module, name in ((pdfocr, "add_text_layer"), (pdfpictures, "shrink"),
                             (imagepdf, "write")):
            monkeypatch.setattr(module, name, never)

    def test_every_pdf_is_there_and_only_the_ads_are_gone(self, tmp_path, capsys):
        _touch(tmp_path / "in", "a/ads.pdf", "a/clean.pdf", "signed.pdf", "part.pdf",
               "scans/1.jpg")
        _zip(tmp_path / "in" / "box.zip", "x.pdf", "ads.pdf")
        _zip(tmp_path / "in" / "pages.cbz", "1.jpg", "2.jpg")
        assert self._run(tmp_path) == 0
        assert self._held(tmp_path) == {
            "a/ads.pdf": "trimmed", "a/clean.pdf": "x", "signed.pdf": "x",
            "part.pdf": "x", "box/x.pdf": "x.pdf", "box/ads.pdf": "trimmed"}
        said = capsys.readouterr().err
        assert "Done: a/ads (ad pages 4, 17 dropped)" in said
        assert "signed (signed, so copied" in said
        assert "no verdict on page 3" in said
        assert "2 document(s) of page images are left out" in said
        assert (tmp_path / "in" / "a" / "ads.pdf").read_bytes() == b"x"

    def test_one_that_was_not_checked_fails_and_is_not_written(self, tmp_path,
                                                              capsys):
        _touch(tmp_path / "in", "locked.pdf", "clean.pdf")
        assert self._run(tmp_path) == 1
        assert self._held(tmp_path) == {"clean.pdf": "x"}
        said = capsys.readouterr().err
        assert "needs a password" in said and "failed: locked" in said

    def test_what_is_there_is_made_again_only_when_told(self, tmp_path):
        _touch(tmp_path / "in", "ads.pdf")
        _touch(tmp_path / "out", "ads.pdf")
        assert self._run(tmp_path) == 0
        assert self._held(tmp_path) == {"ads.pdf": "x"}
        assert self._run(tmp_path, "-R", "output") == 0
        assert self._held(tmp_path) == {"ads.pdf": "trimmed"}

    def test_a_single_file_is_taken(self, tmp_path):
        _touch(tmp_path / "in", "ads.pdf", "clean.pdf")
        assert self._run(tmp_path, given="in/ads.pdf") == 0
        assert self._held(tmp_path) == {"ads.pdf": "trimmed"}

    def test_nothing_is_done_where_the_setting_is_off(self, tmp_path, monkeypatch,
                                                      capsys):
        monkeypatch.setenv(aidocumentads.SWITCH_VARIABLE, "off")
        _touch(tmp_path / "in", "ads.pdf")
        assert self._run(tmp_path) == 0
        assert not (tmp_path / "out").exists()
        assert aidocumentads.SWITCH_VARIABLE in capsys.readouterr().err

    @pytest.mark.parametrize("options, message", [
        (["-f", "tex"], "-f does"), (["-t"], "-t does"),
        (["-m", "200dpi"], "-m does")])
    def test_what_changes_more_is_refused(self, tmp_path, capsys, options, message):
        _touch(tmp_path / "in", "ads.pdf")
        assert self._run(tmp_path, *options) == 1
        assert message in capsys.readouterr().err
        assert not (tmp_path / "out").exists()


@pytest.mark.media
@pytest.mark.skipif(not all(map(tooldeps.tool_present, (
    "qpdf", "pdfinfo", "pdftoppm", "pdftotext", "pdfimages", "magick"))),
    reason="needs qpdf, poppler and ImageMagick")
class TestOnlyAdsOfRealFiles:
    def _run(self, monkeypatch, src, out, *ads):
        monkeypatch.setattr(aidocumentads, "verdicts", _verdicts(ads))
        return ocr_documents.main(["-O", "ads", str(src), str(out)])

    def _text(self, path):
        return subprocess.run(["pdftotext", str(path), "-"], check=True,
                              capture_output=True, text=True).stdout.split("\f")[:-1]

    def test_the_text_of_the_other_pages_stays(self, tmp_path, monkeypatch, looking):
        src = tmp_path / "book.pdf"
        pdfs.pointed(str(src))
        before = src.read_bytes()
        assert self._run(monkeypatch, src, tmp_path / "out", 2, 4) == 0
        pages = self._text(src)
        assert self._text(tmp_path / "out" / "book.pdf") == [
            pages[at] for at in (0, 2, 4, 5)]
        assert src.read_bytes() == before
        # Without ads, it is the same file.
        assert self._run(monkeypatch, src, tmp_path / "same") == 0
        assert (tmp_path / "same" / "book.pdf").read_bytes() == before

    def test_the_pictures_of_the_other_pages_stay(self, tmp_path, monkeypatch,
                                                  looking):
        pages = [str(tmp_path / ("%d.jpg" % at)) for at in (1, 2, 3)]
        for page, colour in zip(pages, ("red", "green", "blue"), strict=True):
            subprocess.run(["magick", "-size", "200x300", "xc:" + colour, page],
                           check=True)
        src = tmp_path / "scan.pdf"
        imagepdf.write(pages, str(src), str(tmp_path))
        assert self._run(monkeypatch, src, tmp_path / "out", 2) == 0
        (tmp_path / "held").mkdir()
        subprocess.run(["pdfimages", "-all", str(tmp_path / "out" / "scan.pdf"),
                        str(tmp_path / "held" / "p")], check=True)
        assert [path.read_bytes() for path in sorted((tmp_path / "held").iterdir())] \
            == [Path(pages[at]).read_bytes() for at in (0, 2)]


@pytest.mark.fs
class TestLatex:
    @pytest.fixture(autouse=True)
    def model(self, tools, monkeypatch):
        self.asked = []
        self.formats = ()
        self.web_name = ""

        class Model:
            @staticmethod
            def lanes():
                return 4

        def recreate(src, folder, *, tikz, limit, turned, slanted,
                     formats=("tex",), web_name="", tally):
            self.asked.append((os.path.basename(src), tikz))
            self.formats = tuple(formats)
            self.web_name = web_name
            self.turned = turned, sorted(slanted)
            os.makedirs(os.path.join(folder, "figures"))
            names = ["figures/fig-1.png"]
            if "tex" in formats:
                names += ["main.tex", "main.pdf"]
            if "html" in formats:
                names.append("index.html")
            if "epub" in formats:
                names.append((web_name or "doc") + ".epub")
            for name in names:
                _touch(Path(folder), name)
            return ailatex.Outcome(3, [2], 1, 1, 2, True)

        monkeypatch.setattr(ailatex, "missing_tools", lambda: [])
        monkeypatch.setattr(ailatex, "recreate", recreate)
        monkeypatch.setattr(latexbuild, "engine", lambda *_a: (
            latexbuild.Engine("lualatex", "newcm"), ""))
        monkeypatch.setattr(llmroster, "require", lambda *_a: Model())

    def test_a_folder_for_each(self, tmp_path, capsys):
        _touch(tmp_path / "in", "a/report.pdf")
        _touch(tmp_path / "out", "a/report/figures/old.png", "a/report/notes.txt")
        assert ocr_documents.main(["-At", str(tmp_path / "in"),
                                  str(tmp_path / "out")]) == 0
        assert self.asked == [("report.pdf", True)]
        assert sorted(path.name for path in (tmp_path / "out").rglob("*")
                      if path.is_file()) == [
            "fig-1.png", "main.pdf", "main.tex", "notes.txt"]
        said = capsys.readouterr().err
        for part in ("1 of 2 drawing(s) in TikZ", "page(s) 2 read by tesseract",
                     "1 passage(s) left as source"):
            assert part in said

    def test_it_is_made_from_the_straightened_pages(self, tmp_path, capsys):
        _touch(tmp_path / "in", "crooked.pdf")
        assert ocr_documents.main(["-A", "-f", "tex", str(tmp_path / "in"),
                                  str(tmp_path / "out")]) == 0
        assert self.asked == [("straight.pdf", False)]
        assert self.turned == ({1: 90}, [1, 3])
        assert "2 page(s) straightened" in capsys.readouterr().err

    def test_a_project_that_is_there_is_left(self, tmp_path):
        _touch(tmp_path / "in", "report.pdf")
        _touch(tmp_path / "out", "report/main.tex")
        assert ocr_documents.main(["-A", "-f", "tex", str(tmp_path / "in"),
                                  str(tmp_path / "out")]) == 0
        assert self.asked == []

    def test_html_and_epub_are_written_when_asked(self, tmp_path, capsys):
        _touch(tmp_path / "in", "a/report.pdf")
        assert ocr_documents.main(["-A", "-f", "html,epub",
                                  str(tmp_path / "in"),
                                  str(tmp_path / "out")]) == 0
        assert self.formats == ("html", "epub")
        assert self.web_name == "report"
        made = sorted(path.name for path in (tmp_path / "out").rglob("*")
                      if path.is_file())
        assert made == ["fig-1.png", "index.html", "report.epub"]
        assert not (tmp_path / "out" / "a" / "report" / "main.tex").exists()
        assert "HTML and EPUB written" in capsys.readouterr().err

    def test_a_page_that_is_there_is_left(self, tmp_path):
        _touch(tmp_path / "in", "report.pdf")
        _touch(tmp_path / "out", "report/index.html")
        assert ocr_documents.main(["-A", "-f", "html", str(tmp_path / "in"),
                                  str(tmp_path / "out")]) == 0
        assert self.asked == []

    def test_every_form_asked_for_must_be_there(self, tmp_path):
        _touch(tmp_path / "in", "report.pdf")
        _touch(tmp_path / "out", "report/index.html")
        assert ocr_documents.main(["-A", "-f", "html,epub", str(tmp_path / "in"),
                                  str(tmp_path / "out")]) == 0
        # The epub was missing, so the document is made again - both forms.
        assert len(self.asked) == 1
        assert self.formats == ("html", "epub")

    def test_latex_is_another_name_for_tex(self, tmp_path):
        _touch(tmp_path / "in", "report.pdf")
        assert ocr_documents.main(["-A", "-f", "latex", str(tmp_path / "in"),
                                  str(tmp_path / "out")]) == 0
        assert self.asked == [("report.pdf", False)]
        assert self.formats == ("tex",)
        assert (tmp_path / "out" / "report" / "main.tex").is_file()

    def test_the_two_names_together_are_one_format(self, tmp_path):
        _touch(tmp_path / "in", "report.pdf")
        assert ocr_documents.main(["-A", "-f", "tex,latex", str(tmp_path / "in"),
                                  str(tmp_path / "out")]) == 0
        # One project, not two: the pair settles to a single format.
        assert len(self.asked) == 1
        assert self.formats == ("tex",)

    def test_tikz_needs_the_project_it_draws_into(self, tmp_path, capsys):
        _touch(tmp_path / "in", "report.pdf")
        done = ocr_documents.main(["-A", "-t", "-f", "html",
                                  str(tmp_path / "in"),
                                  str(tmp_path / "out")])
        assert done == 1
        assert "Name tex or latex, or drop -t" in capsys.readouterr().err
        assert not (tmp_path / "out").exists()

    def test_a_word_f_does_not_know_is_named(self, tmp_path, capsys):
        _touch(tmp_path / "in", "report.pdf")
        done = ocr_documents.main(["-A", "-f", "book", str(tmp_path / "in"),
                                  str(tmp_path / "out")])
        assert done == 1
        said = capsys.readouterr().err
        assert "must be among: pdf, djvu, tex/latex, html, epub" in said
        assert '(got "book")' in said
        assert not (tmp_path / "out").exists()


@pytest.mark.fs
@pytest.mark.parametrize("options", [["-f", "tex"], ["-t"]])
def test_latex_is_refused_without_a_model_s_leave(sandbox, options):
    (sandbox.work / "in").mkdir()
    done = sandbox.run("ocr-documents", *options, "in", "out",
                       env={runcontext.AI_VARIABLE: ""})
    assert done.returncode == 1 and "needs -A" in done.stderr
    assert not (sandbox.work / "out").exists()


@pytest.mark.fs
@pytest.mark.parametrize("options,why", [
    (("-A", "-f", "tex"), "Option -c hides"), (("-A", "-O", "ads"), "and -c does")])
def test_the_crop_is_refused_where_there_is_no_margin(sandbox, options, why):
    _touch(sandbox.work, "in/a.pdf")
    done = sandbox.run("ocr-documents", "-c", *options, "in", "out")
    assert done.returncode == 1 and why in done.stderr
    assert not (sandbox.work / "out").exists()


@pytest.mark.fs
def test_only_ads_is_refused_without_a_model_s_leave(sandbox):
    _touch(sandbox.work, "in/a.pdf")
    done = sandbox.run("ocr-documents", "-O", "ads", "in", "out",
                       env={runcontext.AI_VARIABLE: ""})
    assert done.returncode == 1 and "needs -A" in done.stderr
    done = sandbox.run("ocr-documents", "-O", "text", "in", "out")
    assert done.returncode == 1 and "must be one of: ads" in done.stderr
    assert not (sandbox.work / "out").exists()


@pytest.mark.fs
def test_a_file_is_never_written_over(sandbox):
    _touch(sandbox.work, "in/a.pdf")
    done = sandbox.run("ocr-documents", "-R", "output", "in/a.pdf", "in")
    assert done.returncode == 1 and "Refusing" in done.stderr
    assert (sandbox.work / "in" / "a.pdf").read_bytes() == b"x"


@pytest.mark.fs
def test_an_input_without_documents_is_said(sandbox):
    _touch(sandbox.work, "in/notes.txt")
    done = sandbox.run("ocr-documents", "in", "out")
    assert done.returncode == 1 and "PDFs, DjVu files, page images" in (
        done.stdout + done.stderr)


@pytest.mark.fs
def test_an_output_inside_the_input_is_refused(sandbox):
    _touch(sandbox.work, "in/a.pdf")
    assert sandbox.run("ocr-documents", "in", "in/out").returncode == 1
    assert not (sandbox.work / "in" / "out").exists()


@pytest.mark.fs
class TestDjvu:
    def _run(self, tmp_path, *options, given="in"):
        return ocr_documents.main(
            [*options, str(tmp_path / given), str(tmp_path / "out")])

    def _held(self, tmp_path):
        return {name.replace("\\", "/"):
                (tmp_path / "out" / name).read_text(encoding="utf-8")
                for name in blackbox.tree_of(tmp_path / "out")
                if (tmp_path / "out" / name).is_file()}

    def test_discovers_djvu_files_and_archives(self, tmp_path):
        _touch(tmp_path, "manual.djvu", "scan.DJV")
        _zip(tmp_path / "one.zip", "inside/book.djvu")
        _zip(tmp_path / "mix.zip", "a.pdf", "b.djvu")
        found = {one.target.replace("\\", "/"): [
                     os.path.basename(m) for m in one.members]
                 for one in ocr_documents.documents(str(tmp_path))}
        assert found == {
            "manual": [], "scan": [], "one": ["book.djvu"],
            "mix/a": ["a.pdf"], "mix/b": ["b.djvu"]}

    def test_djvu_source_to_pdf_and_single_djvu(self, tmp_path, tools):
        _touch(tmp_path / "in", "manual.djvu", "short.djv")
        assert self._run(tmp_path) == 0
        assert self._held(tmp_path) == {
            "manual.pdf": "read djvu:x", "short.pdf": "read djvu:x"}
        assert ocr_documents.main(
            [str(tmp_path / "in" / "manual.djvu"),
             str(tmp_path / "single")]) == 0
        assert (tmp_path / "single" / "manual.pdf").read_text(
            encoding="utf-8") == "read djvu:x"

    def test_djvu_target_from_pdf_djvu_images_and_digital(
            self, tmp_path, tools, monkeypatch, capsys):
        _touch(tmp_path / "in", "report.pdf", "digital.pdf",
               "manual.djvu", "pages/1.jpg")
        seen_ocr = []
        read = pdfocr.add_text_layer

        def record_ocr(src, dest, **opts):
            seen_ocr.append(opts)
            return read(src, dest, **opts)

        monkeypatch.setattr(pdfocr, "add_text_layer", record_ocr)
        assert self._run(tmp_path, "-f", "djvu") == 0
        assert self._held(tmp_path) == {
            "report.djvu": "as-djvu(read x)",
            "digital.djvu": "as-djvu(x)",
            "manual.djvu": "as-djvu(read djvu:x)",
            "pages.djvu": "as-djvu(read x;)",
        }
        assert all(opts["pictures"] == "keep" for opts in seen_ocr)
        assert all(set(opts["extras"]) == {"bookmarks", "links", "pagenumbers"}
                   for opts in seen_ocr)
        said = capsys.readouterr().err
        assert "has its text already, written as DjVu" in said
        assert "copied" not in said

    def test_pdf_and_djvu_can_be_written_together(self, tmp_path, tools):
        _touch(tmp_path / "in", "report.pdf", "digital.pdf")
        assert self._run(tmp_path, "-f", "pdf,djvu") == 0
        assert self._held(tmp_path) == {
            "report.pdf": "read x",
            "report.djvu": "as-djvu(read x)",
            "digital.pdf": "x",
            "digital.djvu": "as-djvu(x)",
        }

    def test_djvu_and_recreated_form_can_be_written_together(
            self, tmp_path, tools, monkeypatch):
        class Model:
            @staticmethod
            def lanes():
                return 2

        def recreate(_src, folder, *, formats, web_name, **_told):
            assert formats == ("epub",)
            _touch(Path(folder), web_name + ".epub")
            return ailatex.Outcome(1, [], 0, 0, 0, True)

        monkeypatch.setenv(runcontext.AI_VARIABLE, "1")
        monkeypatch.setattr(ailatex, "missing_tools", lambda: [])
        monkeypatch.setattr(ailatex, "recreate", recreate)
        monkeypatch.setattr(latexbuild, "engine", lambda *_a: (
            latexbuild.Engine("lualatex", "newcm"), ""))
        monkeypatch.setattr(llmroster, "require", lambda *_a: Model())
        _touch(tmp_path / "in", "report.pdf")
        assert self._run(tmp_path, "-A", "-f", "djvu,epub") == 0
        assert self._held(tmp_path) == {
            "report.djvu": "as-djvu(read x)",
            "report/report.epub": "x",
        }

    def test_djvu_target_skips_existing_unless_redone(self, tmp_path, tools):
        _touch(tmp_path / "in", "report.pdf")
        _touch(tmp_path / "out", "report.djvu")
        assert self._run(tmp_path, "-f", "djvu") == 0
        assert self._held(tmp_path) == {"report.djvu": "x"}
        assert self._run(tmp_path, "-f", "djvu", "-R", "output") == 0
        assert self._held(tmp_path) == {"report.djvu": "as-djvu(read x)"}

    def test_broken_djvu_fails_alone(self, tmp_path, tools, capsys):
        _touch(tmp_path / "in", "broken.djvu", "good.djvu")
        assert self._run(tmp_path) == 1
        assert self._held(tmp_path) == {"good.pdf": "read djvu:x"}
        assert "failed: broken" in capsys.readouterr().err

    def test_preflight_asks_for_djvu_tools_only_when_needed(
            self, tmp_path, tools, monkeypatch):
        asked = []
        monkeypatch.setattr(
            tooldeps, "require_tools",
            lambda _prog, specs: (asked.append(list(specs)), 0)[1])
        _touch(tmp_path / "in", "report.pdf")
        assert self._run(tmp_path) == 0
        assert "ddjvu" not in asked[-1] and "pdf2djvu" not in asked[-1]

        assert self._run(tmp_path, "-f", "djvu", "-R", "output") == 0
        assert "ddjvu" not in asked[-1] and "pdf2djvu" in asked[-1]

        _touch(tmp_path / "in", "manual.djvu")
        assert self._run(tmp_path, "-R", "output") == 0
        assert "ddjvu" in asked[-1] and "pdf2djvu" not in asked[-1]

    def test_crop_is_allowed_for_djvu(self, tmp_path, tools, monkeypatch):
        _touch(tmp_path / "in", "report.pdf")
        cropped = []
        read = pdfocr.add_text_layer
        monkeypatch.setattr(pdfocr, "add_text_layer", lambda src, dest, **o: (
            cropped.append(o["crop"] is not None), read(src, dest, **o))[1])
        assert self._run(tmp_path, "-c", "-f", "djvu") == 0
        assert cropped == [True]

    @pytest.mark.parametrize("options,why", [
        (["-A", "-t", "-f", "djvu"], "Name tex or latex, or drop -t"),
        (["-A", "-O", "ads", "-f", "djvu"], "and -f does"),
    ])
    def test_invalid_format_combinations_are_refused(
            self, tmp_path, capsys, options, why):
        _touch(tmp_path / "in", "report.pdf")
        assert self._run(tmp_path, *options) == 1
        assert why in capsys.readouterr().err
        assert not (tmp_path / "out").exists()

    def test_only_ads_leaves_out_djvu(self, tmp_path, looking, monkeypatch,
                                      capsys):
        _touch(tmp_path / "in", "clean.pdf", "manual.djvu")
        monkeypatch.setattr(
            aidocumentads, "filter_pdf_ads",
            lambda src, *_a, **_k: aidocumentads.Checked(src))
        monkeypatch.setattr(pdfocr, "is_signed", lambda _p: False)
        assert ocr_documents.main(
            ["-O", "ads", str(tmp_path / "in"), str(tmp_path / "out")]) == 0
        assert self._held(tmp_path) == {"clean.pdf": "x"}
        assert "1 DjVu document(s) are left out" in capsys.readouterr().err

    def test_phases_and_positions_are_announced_on_the_cli(
            self, tmp_path, tools, monkeypatch, capsys):
        from medialib.lib import console

        _touch(tmp_path / "in", "manual.djvu", "scans/1.jpg", "scans/2.jpg")
        read = pdfocr.add_text_layer

        def reading_with_phases(src, dest, **options):
            console.progress().phase("reading (tesseract)", 2, detail="2 page(s)")
            console.progress().advance(2)
            console.progress().phase("writing PDF")
            return read(src, dest, **options)

        monkeypatch.setattr(pdfocr, "add_text_layer", reading_with_phases)
        assert self._run(tmp_path, "-f", "djvu") == 0
        err = capsys.readouterr().err
        assert "[1/2] Reading:" in err and "[2/2] Reading:" in err
        assert "manual: decoding DjVu" in err
        assert "scans: binding images (2 page(s))" in err
        assert "reading (tesseract) (2 page(s))" in err
        assert "writing PDF" in err
        assert "encoding DjVu" in err
        assert "[1/2] Done:" in err and "[2/2] Done:" in err

    def test_quiet_suppresses_phase_announcements(
            self, tmp_path, tools, capsys):
        _touch(tmp_path / "in", "manual.djvu")
        assert self._run(tmp_path, "-q", "-f", "djvu") == 0
        assert capsys.readouterr().err == ""

