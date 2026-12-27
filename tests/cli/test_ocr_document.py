"""ocr-document: which documents a tree holds, and what becomes of each."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pytest

from medialib.cli import ocr_document
from medialib.lib import (
    aidocumentads,
    ailatex,
    imagepdf,
    latexbuild,
    llmroster,
    pdfocr,
    pdfpictures,
    resolutionlimit,
    runcontext,
    tooldeps,
)
from tests import blackbox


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
                for one in ocr_document.documents(str(root))}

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

    monkeypatch.setattr(imagepdf, "write", bound)
    monkeypatch.setattr(pdfocr, "add_text_layer", read)


@pytest.mark.fs
class TestSearchable:
    def _run(self, tmp_path, *options):
        return ocr_document.main(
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

    def test_one_that_fails_does_not_stop_the_others(self, tmp_path, tools, capsys):
        _touch(tmp_path / "in", "broken.pdf", "report.pdf")
        assert self._run(tmp_path) == 1
        assert self._held(tmp_path) == {"report.pdf": "read x"}
        assert "failed: broken" in capsys.readouterr().err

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

    def test_ad_pages_dropped_from_images_and_pdfs(self, tmp_path, tools,
                                                   monkeypatch, capsys):
        _touch(tmp_path / "in", "scans/1.jpg", "scans/2.jpg", "book.pdf",
               "digital.pdf")
        (tmp_path / "in" / "scans" / "1.jpg").write_text("p1", encoding="utf-8")
        (tmp_path / "in" / "scans" / "2.jpg").write_text("ad", encoding="utf-8")

        monkeypatch.setattr(
            aidocumentads, "filter_image_ads",
            lambda members, **_k: ([m for m in members if not m.endswith("2.jpg")], 1),
        )

        def fake_pdf_filter(src, scratch, **_k):
            trimmed = os.path.join(scratch, "trimmed-" + os.path.basename(src))
            Path(trimmed).write_text("trimmed " + os.path.basename(src),
                                     encoding="utf-8")
            return aidocumentads.Checked(trimmed, (3, 4))

        monkeypatch.setattr(aidocumentads, "filter_pdf_ads", fake_pdf_filter)

        assert self._run(tmp_path) == 0
        assert self._held(tmp_path) == {
            "scans.pdf": "read p1;",
            "book.pdf": "read trimmed book.pdf",
            "digital.pdf": "trimmed digital.pdf",
        }
        err = capsys.readouterr().err
        assert "1 ad page(s) dropped" in err
        assert "2 ad page(s) dropped" in err


@pytest.mark.fs
class TestLatex:
    @pytest.fixture(autouse=True)
    def model(self, tools, monkeypatch):
        self.asked = []

        class Model:
            @staticmethod
            def lanes():
                return 4

        def recreate(src, folder, *, tikz, limit, tally):
            self.asked.append((os.path.basename(src), tikz))
            os.makedirs(os.path.join(folder, "figures"))
            for name in ("main.tex", "main.pdf", "figures/fig-1.png"):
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
        assert ocr_document.main(["-At", str(tmp_path / "in"),
                                  str(tmp_path / "out")]) == 0
        assert self.asked == [("report.pdf", True)]
        assert sorted(path.name for path in (tmp_path / "out").rglob("*")
                      if path.is_file()) == [
            "fig-1.png", "main.pdf", "main.tex", "notes.txt"]
        said = capsys.readouterr().err
        for part in ("1 of 2 drawing(s) in TikZ", "page(s) 2 read by tesseract",
                     "1 passage(s) left as source"):
            assert part in said

    def test_a_project_that_is_there_is_left(self, tmp_path):
        _touch(tmp_path / "in", "report.pdf")
        _touch(tmp_path / "out", "report/main.tex")
        assert ocr_document.main(["-Al", str(tmp_path / "in"),
                                  str(tmp_path / "out")]) == 0
        assert self.asked == []


@pytest.mark.fs
@pytest.mark.parametrize("option", ["-l", "-t"])
def test_latex_is_refused_without_a_model_s_leave(sandbox, option):
    (sandbox.work / "in").mkdir()
    done = sandbox.run("ocr-document", option, "in", "out",
                       env={runcontext.AI_VARIABLE: ""})
    assert done.returncode == 1 and "needs -A" in done.stderr
    assert not (sandbox.work / "out").exists()


@pytest.mark.fs
def test_an_input_without_documents_is_said(sandbox):
    _touch(sandbox.work, "in/notes.txt")
    done = sandbox.run("ocr-document", "in", "out")
    assert done.returncode == 1 and "PDFs, page images" in done.stdout + done.stderr


@pytest.mark.fs
def test_an_output_inside_the_input_is_refused(sandbox):
    _touch(sandbox.work, "in/a.pdf")
    assert sandbox.run("ocr-document", "in", "in/out").returncode == 1
    assert not (sandbox.work / "in" / "out").exists()
