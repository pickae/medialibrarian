"""Tests for ``convert-comics -O`` standalone lossless phases."""

from __future__ import annotations

import os
import zipfile
from xml.etree import ElementTree

import pytest

from medialib.cli import convert_comics as cc
from medialib.cli import convert_comics_archive as cca
from medialib.cli import convert_comics_only as cco
from medialib.lib import (
    aiads,
    aicomicads,
    aicomicchapters,
    aicomicpage,
    aicomicscan,
    comicchapters,
    comicpdf,
    llmroster,
    redo,
    settings,
    toolcapture,
    tooldeps,
)

pytestmark = pytest.mark.fs


def _make_cbz(path, members: dict[str, bytes], *,
              compression: int = zipfile.ZIP_STORED,
              comment: bytes = b"") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(path), "w", compression=compression) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
        if comment:
            zf.comment = comment


def _read_cbz(path) -> tuple[dict[str, bytes], dict[str, int], bytes]:
    with zipfile.ZipFile(str(path)) as zf:
        data = {info.filename: zf.read(info.filename)
                for info in zf.infolist() if not info.is_dir()}
        comp = {info.filename: info.compress_type
                for info in zf.infolist() if not info.is_dir()}
        return data, comp, zf.comment


@pytest.fixture(autouse=True)
def _isolated_ram_base(tmp_path, monkeypatch):
    ram = tmp_path / "ram"
    ram.mkdir()
    monkeypatch.setenv("comicsRamBase", str(ram))
    settings.load()


class TestOnlyValidation:
    def test_unknown_phase_refused(self, tmp_path, capsys):
        rc = cc.main(["-O", "bogus", str(tmp_path)], program="convert-comics")
        assert rc == 1
        err = capsys.readouterr().err
        assert 'got "bogus"' in err
        assert "chapters" in err

    @pytest.mark.parametrize("flag", [
        ["-k"], ["-Q", "40"], ["-u", "420"], ["-g", "always"],
        ["-s", "4"], ["-m", "2000"], ["-f", "5"],
    ])
    def test_full_conversion_options_refused_with_only(self, tmp_path, capsys,
                                                       flag):
        rc = cc.main(["-O", "empty", *flag, str(tmp_path)],
                     program="convert-comics")
        assert rc == 1
        assert "belongs to a full conversion" in capsys.readouterr().err

    def test_chapters_requires_ai(self, tmp_path, capsys):
        rc = cc.main(["-O", "chapters", str(tmp_path)],
                     program="convert-comics")
        assert rc == 1
        assert "only under -A" in capsys.readouterr().err

    def test_ads_requires_ai(self, tmp_path, capsys):
        rc = cc.main(["-O", "ads", str(tmp_path)],
                     program="convert-comics")
        assert rc == 1
        assert "only under -A" in capsys.readouterr().err

    def test_missing_path_refused(self, tmp_path, capsys):
        missing = tmp_path / "nope"
        rc = cc.main(["-O", "empty", str(missing), str(tmp_path / "out")],
                     program="convert-comics")
        assert rc == 1
        assert "path not found" in capsys.readouterr().err

    def test_output_folder_required(self, tmp_path, capsys):
        rc = cc.main(["-O", "empty", str(tmp_path)], program="convert-comics")
        assert rc == 1
        assert "Usage:" in capsys.readouterr().out

    def test_output_inside_input_refused(self, tmp_path, capsys):
        lib = tmp_path / "comics"
        _make_cbz(lib / "Book.cbz", {"01.avif": b"A" * 20})
        rc = cc.main(["-O", "repack", str(lib), str(lib / "out")],
                     program="convert-comics")
        assert rc == 1
        assert "inside the input" in capsys.readouterr().err
        assert not (lib / "out").exists()

    def test_no_positionals_prints_usage(self, capsys):
        rc = cc.main(["-O", "empty"], program="convert-comics")
        assert rc == 1
        assert "Usage:" in capsys.readouterr().out

    def test_tasks_for_phases(self):
        assert cco.tasks_for_phases(["names", "repack"]) == ()
        assert cco.tasks_for_phases(["empty"]) == (llmroster.COMIC_PAGE_CHECK,)
        assert cco.tasks_for_phases(["ads"]) == (llmroster.COMIC_ADS,)
        assert cco.tasks_for_phases(["empty", "ads", "chapters"]) == (
            llmroster.COMIC_PAGE_CHECK,
            llmroster.COMIC_ADS,
            llmroster.COMIC_CHAPTERS,
            llmroster.COMIC_CONTENTS,
            llmroster.CHAPTER_TITLES,
        )
        assert cco.tasks_for_phases(["repack"], has_pdfs=True) == (
            llmroster.COMIC_PDF_JUDGE,
        )


class TestOnlyEmpty:
    def test_drops_blank_pages_preserves_comment_and_chapters(self, tmp_path):
        lib = tmp_path / "comics"
        out = tmp_path / "out"
        cbz = lib / "Omnibus.cbz"
        big = b"A" * (12 * 1024)
        tiny = b"x" * 200
        _make_cbz(
            cbz,
            {
                "01 Part One/01.avif": big,
                "01 Part One/02.avif": tiny,
                "02 Part Two/03.avif": big,
                "02 Part Two/04.avif": big,
            },
            comment=b"orig/Omnibus.cbr\n",
        )
        before = cbz.read_bytes()

        rc = cc.main(["-O", "empty", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert cbz.read_bytes() == before

        data, comp, comment = _read_cbz(out / "Omnibus.cbz")
        assert comment == b"orig/Omnibus.cbr\n"
        assert all(c == zipfile.ZIP_STORED for c in comp.values())
        assert "ComicInfo.xml" in data
        pages = sorted(k for k in data if k.endswith(".avif"))
        assert pages == [
            "01 Part One/1.avif",
            "02 Part Two/2.avif",
            "02 Part Two/3.avif",
        ]
        meta, bookmarks = comicchapters.read_comic_info(data["ComicInfo.xml"])
        assert bookmarks == {0: "Part One", 1: "Part Two"}

    def test_clean_book_left_out_of_the_output(self, tmp_path):
        lib = tmp_path / "comics"
        out = tmp_path / "out"
        cbz = lib / "Clean.cbz"
        big = b"B" * (12 * 1024)
        _make_cbz(cbz, {"01.avif": big, "02.avif": big})
        before = cbz.read_bytes()

        rc = cc.main(["-O", "empty", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert cbz.read_bytes() == before
        assert not out.exists()

    def test_clean_book_copied_verbatim_under_c(self, tmp_path):
        lib = tmp_path / "comics"
        out = tmp_path / "out"
        big = b"B" * (12 * 1024)
        _make_cbz(lib / "Clean.cbz", {"01.avif": big, "02.avif": big})
        _make_cbz(lib / "sub" / "Other.cbr", {"01.jpg": big, "02.jpg": big},
                  compression=zipfile.ZIP_DEFLATED)
        _make_cbz(lib / "Blank.cbz", {"01.avif": big, "02.avif": b"x" * 10})

        rc = cc.main(["-O", "empty", "-c", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert (out / "Clean.cbz").read_bytes() == (
            lib / "Clean.cbz").read_bytes()
        assert (out / "sub" / "Other.cbr").read_bytes() == (
            lib / "sub" / "Other.cbr").read_bytes()
        data, _comp, _comment = _read_cbz(out / "Blank.cbz")
        assert len(data) == 1
        assert sorted(os.listdir(out)) == ["Blank.cbz", "Clean.cbz", "sub"]

    def test_a_folder_that_cannot_be_copied_whole_is_not_there_at_all(
            self, tmp_path, monkeypatch):
        source = tmp_path / "Book"
        source.mkdir()
        (source / "01.jpg").write_bytes(b"page")
        out = tmp_path / "out"
        out.mkdir()

        def full(_source, target):
            os.makedirs(target)
            raise OSError("No space left on device")
        monkeypatch.setattr(cco.shutil, "copytree", full)
        assert not cco._copy_book_folder(str(source), str(out / "Book"))
        assert os.listdir(out) == []

    def test_c_refused_without_only(self, tmp_path, capsys):
        rc = cc.main(["-c", str(tmp_path), str(tmp_path / "out")],
                     program="convert-comics")
        assert rc == 1
        assert "Drop -c" in capsys.readouterr().err

    def test_does_not_empty_a_book_when_all_pages_are_empty(self, tmp_path):
        lib = tmp_path / "comics"
        out = tmp_path / "out"
        cbz = lib / "AllTiny.cbz"
        _make_cbz(cbz, {"01.avif": b"x" * 10, "02.avif": b"y" * 10})

        rc = cc.main(["-O", "empty", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 1
        assert not (out / "AllTiny.cbz").exists()


def _judged(*ads: bool) -> list:
    """The verdicts on a book's pages, the ones to go called ads."""
    return [aiads.Verdict("ad" if ad else "book", "high") for ad in ads]


class TestNamedCover:
    def test_it_comes_first_and_is_never_an_ad(self, tmp_path, monkeypatch):
        """A "cover.jpg" beside numbered pages: shown to the check as page 1,
        kept though the model calls it an ad, and numbered first."""
        lib = tmp_path / "in"
        out = tmp_path / "out"
        cover, story, promo = (letter * (12 * 1024) for letter in
                               (b"C", b"S", b"P"))
        _make_cbz(lib / "Salt.cbz", {
            "001.jpg": story, "002.jpg": promo, "cover.jpg": cover})
        shown: list[str] = []
        monkeypatch.setattr(aiads, "models_for", lambda _kind: [object()])
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_kw: 0)

        def fake_verdicts(paths, **_kw):
            shown.extend(os.path.basename(path) for path in paths)
            return _judged(True, False, True)

        monkeypatch.setattr(aicomicads, "verdicts", fake_verdicts)

        rc = cc.main(["-O", "ads", "-A", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert shown == ["cover.jpg", "001.jpg", "002.jpg"]
        data, _comp, _comment = _read_cbz(out / "Salt.cbz")
        assert [data[name] for name in sorted(data)] == [cover, story]


class TestOnlyOutput:
    def test_existing_output_book_is_skipped_and_input_left_alone(
            self, tmp_path, monkeypatch):
        """A tree of .cbr pointed at a folder already holding their .cbz:
        nothing is packed beside the input, the books already in the output
        are not touched, and only the new book is checked."""
        lib = tmp_path / "in"
        out = tmp_path / "out"
        big = b"A" * (12 * 1024)
        _make_cbz(lib / "01 One.cbr", {"01.jpg": big, "02.jpg": big},
                  compression=zipfile.ZIP_DEFLATED)
        _make_cbz(lib / "02 Two.cbr", {"01.jpg": big, "02.jpg": big},
                  compression=zipfile.ZIP_DEFLATED)
        _make_cbz(out / "01 One.cbz", {"01.avif": big, "02.avif": big})
        existing = (out / "01 One.cbz").read_bytes()

        checked: list[int] = []
        monkeypatch.setattr(aiads, "models_for", lambda _kind: [object()])
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_kw: 0)

        def fake_verdicts(paths, **_kw):
            checked.append(len(paths))
            return _judged(False, True)

        monkeypatch.setattr(aicomicads, "verdicts", fake_verdicts)

        rc = cc.main(["-O", "ads", "-A", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert sorted(os.listdir(lib)) == ["01 One.cbr", "02 Two.cbr"]
        assert (out / "01 One.cbz").read_bytes() == existing
        assert checked == [2]
        data, _comp, _comment = _read_cbz(out / "02 Two.cbz")
        assert sorted(data) == ["01.jpg"]

    def test_mirrors_subfolders_and_suffixes_a_second_book_of_one_name(
            self, tmp_path):
        lib = tmp_path / "in"
        out = tmp_path / "out"
        page = b"P" * 64
        _make_cbz(lib / "Series" / "Vol. 2.cbz", {"01.jpg": page})
        _make_cbz(lib / "Series" / "Vol. 2.cbr", {"01.jpg": page})

        rc = cc.main(["-O", "repack", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert sorted(os.listdir(out / "Series")) == [
            "Vol. 2 (2).cbz", "Vol. 2.cbz",
        ]


class TestOnlyAds:
    def test_drops_ad_pages_passes_chapters_and_keeps_alignment(
            self, tmp_path, monkeypatch):
        lib = tmp_path / "comics"
        out = tmp_path / "out"
        cbz = lib / "Series.cbz"
        big = b"A" * (12 * 1024)
        _make_cbz(
            cbz,
            {
                "01 Part One/01.avif": big,
                "01 Part One/02.avif": big,
                "02 Part Two/03.avif": big,
                "02 Part Two/04.avif": big,
            },
            comment=b"orig/Series.cbr\n",
        )

        seen_chapters = []
        monkeypatch.setattr(aiads, "models_for", lambda _kind: [object()])
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_kw: 0)

        def fake_verdicts(paths, *, chapters=(), **_kw):
            seen_chapters.append(list(chapters))
            # Drop last page of Part One (index 1) and last page of book (index 3)
            return _judged(False, True, False, True)

        monkeypatch.setattr(aicomicads, "verdicts", fake_verdicts)

        rc = cc.main(["-O", "ads", "-A", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert seen_chapters == [[
            comicchapters.ComicChapter(0, "Part One"),
            comicchapters.ComicChapter(2, "Part Two"),
        ]]

        data, comp, comment = _read_cbz(out / "Series.cbz")
        assert comment == b"orig/Series.cbr\n"
        assert all(c == zipfile.ZIP_STORED for c in comp.values())
        pages = sorted(k for k in data if k.endswith(".avif"))
        assert pages == ["01 Part One/1.avif", "02 Part Two/2.avif"]
        _meta, bookmarks = comicchapters.read_comic_info(data["ComicInfo.xml"])
        assert bookmarks == {0: "Part One", 1: "Part Two"}


class TestOnlyChapters:
    def test_adds_chapters_skips_short_and_already_chaptered(
            self, tmp_path, monkeypatch):
        lib = tmp_path / "comics"
        out = tmp_path / "out"
        big = b"C" * (12 * 1024)

        short_cbz = lib / "Short.cbz"
        _make_cbz(short_cbz, {f"{i:02d}.avif": big for i in range(1, 5)})

        done_cbz = lib / "Already.cbz"
        _make_cbz(done_cbz, {
            "01 Act One/01.avif": big,
            "01 Act One/02.avif": big,
            "01 Act One/03.avif": big,
            "02 Act Two/04.avif": big,
            "02 Act Two/05.avif": big,
            "02 Act Two/06.avif": big,
        })

        long_cbz = lib / "Long.cbz"
        _make_cbz(
            long_cbz,
            {f"{i:02d}.avif": big for i in range(1, 7)},
            comment=b"src/Long.cbr\n",
        )

        asked: list[str] = []

        def fake_find(pages, *, book_name="", **_kwargs):
            asked.append(book_name)
            return [
                comicchapters.ComicChapter(0, "Beginning"),
                comicchapters.ComicChapter(3, "Ending"),
            ]

        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_k: 0)
        monkeypatch.setattr(aicomicchapters, "find_comic_chapters", fake_find)

        rc = cc.main(
            ["-O", "chapters", "-A", "-x", "comicChapterMinPages=4", str(lib),
             str(out)],
            program="convert-comics",
        )
        assert rc == 0
        assert asked == ["Long.cbz"]
        assert os.listdir(out) == ["Long.cbz"]

        data, comp, comment = _read_cbz(out / "Long.cbz")
        assert comment == b"src/Long.cbr\n"
        assert all(c == zipfile.ZIP_STORED for c in comp.values())
        assert "ComicInfo.xml" in data
        assert sorted(k for k in data if k.endswith(".avif")) == [
            "01 Beginning/1.avif",
            "01 Beginning/2.avif",
            "01 Beginning/3.avif",
            "02 Ending/4.avif",
            "02 Ending/5.avif",
            "02 Ending/6.avif",
        ]


class TestImproveChapters:
    """-O improve-chapters: only the titles of chapters a book brought along."""

    BIG = b"C" * (12 * 1024)

    @pytest.fixture
    def run(self, tmp_path, monkeypatch):
        for name, folders in (("Has.cbz", ("01 Act One", "02 Actt Two")),
                              ("None.cbz", ("",))):
            _make_cbz(tmp_path / "in" / name, {
                os.path.join(folder, "%d%d.avif" % (at, page)): self.BIG
                for at, folder in enumerate(folders) for page in (1, 2, 3)})
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_k: 0)
        self.looked: list = []
        self.searched: list = []

        def improved(titles, about, **_more):
            self.looked.append((about, list(titles)))
            return [title.replace("Actt", "Act") for title in titles]

        def find(_pages, *, book_name="", **_kwargs):
            self.searched.append(book_name)
            return [comicchapters.ComicChapter(0, "Salt"),
                    comicchapters.ComicChapter(2, "Rope")]
        monkeypatch.setattr(cc.chapterimprove, "improved", improved)
        monkeypatch.setattr(aicomicchapters, "find_comic_chapters", find)

        def go(phases):
            assert cc.main(["-O", phases, "-A", "-x", "comicChapterMinPages=2",
                            str(tmp_path / "in"), str(tmp_path / "out")],
                           program="convert-comics",
                           script_dir=str(tmp_path / "home")) == 0
            return {path.name: sorted({name.split("/")[0] for name in _read_cbz(path)[0]
                                       if "/" in name})
                    for path in (tmp_path / "out").glob("*.cbz")}
        return go

    def test_alone_it_leaves_a_book_without_any(self, run):
        assert run("improve-chapters") == {"Has.cbz": ["01 Act One", "02 Act Two"]}
        assert self.looked == [("Has", ["Act One", "Actt Two"])]
        assert self.searched == []

    @pytest.mark.parametrize("phase", ["add-chapters", "chapters"])
    def test_add_chapters_leaves_a_book_with_some(self, run, phase):
        assert run(phase) == {"None.cbz": ["01 Salt", "02 Rope"]}
        assert self.looked == [] and self.searched == ["None.cbz"]

    def test_both_do_both(self, run):
        assert run("add-chapters,improve-chapters") == {
            "Has.cbz": ["01 Act One", "02 Act Two"], "None.cbz": ["01 Salt", "02 Rope"]}


class TestRedoChapters:
    """-R chapters: a book that brought chapters is given new ones."""

    BIG = b"C" * (12 * 1024)
    INFO = (b"<ComicInfo><Title>One</Title><Series>Ember Coast</Series>"
            b"<Writer>A &amp; B</Writer><Summary>Two\nlines</Summary>"
            b"<PageCount>9</PageCount><ScanInformation>300 dpi</ScanInformation>"
            b"<Pages><Page Image='0' Bookmark='Old one' />"
            b"<Page Image='4' Bookmark='Old two' /></Pages>"
            b"<CommunityRating>4</CommunityRating></ComicInfo>")

    @pytest.fixture
    def run(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_k: 0)
        self.asked: list = []
        self.found = [comicchapters.ComicChapter(0, "New one"),
                      comicchapters.ComicChapter(3, "New two")]

        def find(_pages, *, book_name="", **_kwargs):
            self.asked.append(book_name)
            return self.found

        monkeypatch.setattr(aicomicchapters, "find_comic_chapters", find)

        def go(*options):
            return cc.main(["-O", "chapters", "-A", "-x",
                            "comicChapterMinPages=4", *options,
                            str(tmp_path / "in"), str(tmp_path / "out")],
                           program="convert-comics",
                           script_dir=str(tmp_path / "home"))
        return go

    def _replaced(self, tmp_path):
        return [path.read_text() for path in sorted(
            (tmp_path / "home/logs/convert-comics").glob("replaced/**/*.txt"))]

    def _folders(self, tmp_path, name="Book.cbz"):
        # The page numbers start again in every folder.
        _make_cbz(tmp_path / "in" / name, {
            "%s/%02d.avif" % (folder, page): self.BIG + b"%d%d" % (at, page)
            for at, folder in enumerate(("01 Act One", "02 Act Two"))
            for page in (1, 2, 3)})

    def test_chapter_folders_give_way_and_the_pages_keep_their_order(
            self, tmp_path, run):
        self._folders(tmp_path)
        assert run() == 0
        assert self.asked == [] and not (tmp_path / "out").exists()
        # The run before recorded the book as looked at.
        assert run("-R", "chapters") == 0
        data, _comp, _comment = _read_cbz(tmp_path / "out/Book.cbz")
        pages = sorted(name for name in data if name.endswith(".avif"))
        assert pages == ["01 New one/1.avif", "01 New one/2.avif",
                         "01 New one/3.avif", "02 New two/4.avif",
                         "02 New two/5.avif", "02 New two/6.avif"]
        assert [data[name][-2:] for name in pages] == [
            b"01", b"02", b"03", b"11", b"12", b"13"]
        assert self._replaced(tmp_path) == ["1 Act One\n4 Act Two\n"]

    def test_bookmarks_give_way_and_the_books_own_fields_stay(
            self, tmp_path, run):
        _make_cbz(tmp_path / "in/Book.cbz", {
            "ComicInfo.xml": self.INFO,
            **{"%02d.avif" % page: self.BIG for page in range(1, 7)}})
        assert run("-R", "chapters") == 0
        data, _comp, _comment = _read_cbz(tmp_path / "out/Book.cbz")
        root = ElementTree.fromstring(data["ComicInfo.xml"])
        assert [element.tag for element in root] == [
            "Title", "Series", "Writer", "Summary", "PageCount",
            "ScanInformation", "Pages", "CommunityRating"]
        assert root.findtext("Writer") == "A & B"
        assert root.findtext("Summary") == "Two\nlines"
        assert root.findtext("PageCount") == "6"
        assert [(page.get("Image"), page.get("Bookmark"))
                for page in root.iter("Page")] == [
            ("0", "New one"), ("3", "New two")]
        assert self._replaced(tmp_path) == ["1 Old one\n5 Old two\n"]

    def test_a_book_the_model_finds_none_in_keeps_its_own(self, tmp_path, run):
        self._folders(tmp_path)
        self.found = []
        assert run("-c", "-R", "chapters") == 0
        assert (tmp_path / "out/Book.cbz").read_bytes() == \
            (tmp_path / "in/Book.cbz").read_bytes()
        assert self._replaced(tmp_path) == []

    def test_a_stopped_run_goes_on_where_it_was(self, tmp_path, run,
                                                monkeypatch):
        self._folders(tmp_path, "One.cbz")
        self._folders(tmp_path, "Two.cbz")
        self.found = []
        with monkeypatch.context() as stopped:
            stopped.setattr(redo.Redo, "finish", lambda _self: None)
            assert run("-R", "chapters") == 0
        assert sorted(self.asked) == ["One.cbz", "Two.cbz"]
        self._folders(tmp_path, "Three.cbz")
        self.asked.clear()
        assert run("-R", "chapters") == 0
        assert self.asked == ["Three.cbz"]
        # That one came to its end, so the next starts anew.
        self.asked.clear()
        assert run("-R", "chapters") == 0
        assert len(self.asked) == 3

    def test_refused_where_it_could_do_nothing(self, tmp_path, capsys):
        self._folders(tmp_path)
        for argv, said in (
                (["-R", "chapters"], "-R chapters needs -A"),
                (["-A", "-O", "empty", "-R", "chapters"],
                 "needs add-chapters among the phases"),
                (["-A", "-R", "pages"], "pages"),
                (["-P", "x"], "(your own instructions for the model) needs -A"),
                (["-A", "-O", "empty", "-P", "x"],
                 "needs ads, add-chapters or improve-chapters among the phases"),
                (["-O", "improve-chapters"], "only under -A")):
            assert cc.main([*argv, str(tmp_path / "in"), str(tmp_path / "out")],
                           program="convert-comics",
                           script_dir=str(tmp_path / "home")) == 1
            assert said in capsys.readouterr().err


class TestOnlyRepack:
    def test_strips_junk_flattens_stores_level_0_and_skips_on_rerun(
            self, tmp_path):
        lib = tmp_path / "comics"
        out = tmp_path / "out"
        messy = lib / "Messy.cbz"
        big = b"D" * (12 * 1024)
        _make_cbz(
            messy,
            {
                "__MACOSX/._page1.avif": b"junk",
                "stray/page2.avif": big,
                "stray/page1.avif": big,
                "notes.txt": b"readme",
            },
            compression=zipfile.ZIP_DEFLATED,
            comment=b"orig/Messy.cbz\n",
        )
        before = messy.read_bytes()

        rc = cc.main(["-O", "repack", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert messy.read_bytes() == before

        data, comp, comment = _read_cbz(out / "Messy.cbz")
        assert comment == b"orig/Messy.cbz\n"
        assert sorted(data) == ["1.avif", "2.avif"]
        assert all(c == zipfile.ZIP_STORED for c in comp.values())

        # A second run finds the book already in the output and leaves it.
        mtime_before = os.path.getmtime(out / "Messy.cbz")
        rc2 = cc.main(["-O", "repack", str(lib), str(out)],
                      program="convert-comics")
        assert rc2 == 0
        assert os.path.getmtime(out / "Messy.cbz") == mtime_before


def _fake_clean_names(renames: dict[str, str], seen: list | None = None):
    """A stand-in for clean-folder-structure that renames markers by name
    under the tree it is given (the last word of its command line)."""
    def fake_run(argv, *_args, **_kwargs):
        if seen is not None:
            seen.append(list(argv))
        root = argv[-1]
        for parent, _dirs, names in os.walk(root):
            for name in names:
                if name in renames:
                    os.replace(os.path.join(parent, name),
                               os.path.join(parent, renames[name]))
        return type("Done", (), {"ok": True})()
    return fake_run


class TestOnlyNamesAndChaining:
    def test_names_settled_before_the_books_are_written(
            self, tmp_path, monkeypatch):
        lib = tmp_path / "comics"
        out = tmp_path / "out"
        _make_cbz(lib / "Book_[Scan].cbz", {"01.avif": b"E" * 100})
        seen: list[list[str]] = []
        monkeypatch.setattr(
            toolcapture, "run",
            _fake_clean_names({"Book_[Scan].cbz": "Book.cbz"}, seen))

        rc = cc.main(["-O", "names", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert len(seen) == 1
        assert os.listdir(out) == ["Book.cbz"]
        assert os.listdir(lib) == ["Book_[Scan].cbz"]

    def test_chaining_empty_then_chapters(self, tmp_path, monkeypatch):
        lib = tmp_path / "comics"
        out = tmp_path / "out"
        big = b"F" * (12 * 1024)
        tiny = b"z" * 100
        cbz = lib / "Combo.cbz"
        _make_cbz(cbz, {
            "01.avif": big,
            "02.avif": tiny,
            "03.avif": big,
            "04.avif": big,
            "05.avif": big,
            "06.avif": big,
        })

        seen_counts: list[int] = []

        def fake_find(pages, **_kwargs):
            seen_counts.append(len(pages))
            return [
                comicchapters.ComicChapter(0, "One"),
                comicchapters.ComicChapter(2, "Two"),
            ]

        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_k: 0)
        monkeypatch.setattr(aicomicchapters, "find_comic_chapters", fake_find)

        rc = cc.main(
            ["-O", "empty,chapters", "-A", "-x", "comicChapterMinPages=4",
             str(lib), str(out)],
            program="convert-comics",
        )
        assert rc == 0
        # Empty ran first (6 -> 5 pages), then chapters saw 5 pages.
        assert seen_counts == [5]
        data, _comp, _comment = _read_cbz(out / "Combo.cbz")
        assert "ComicInfo.xml" in data
        assert len([k for k in data if k.endswith(".avif")]) == 5


class TestSharedDiscoveryAndWidenedInputs:
    def test_shared_discover_comic_inputs(self, tmp_path):
        tree = tmp_path / "lib"
        _make_cbz(tree / "A.cbz", {"01.avif": b"A" * 20})
        _make_cbz(tree / "sub" / "B.cbr", {"01.jpg": b"B" * 20})
        (tree / "C.pdf").write_bytes(b"%PDF-1.4\n")
        loose = tree / "Loose Book"
        loose.mkdir(parents=True)
        (loose / "01.jpg").write_bytes(b"J" * 20)
        (loose / "._01.jpg").write_bytes(b"junk")

        chaptered = tree / "Chaptered Book"
        (chaptered / "01 Intro").mkdir(parents=True)
        (chaptered / "ComicInfo.xml").write_text("<ComicInfo/>",
                                                 encoding="utf-8")
        (chaptered / "01 Intro" / "01.png").write_bytes(b"P" * 20)

        # Normal mode (include_folders=False) discovers archives & PDFs only.
        normal = cca.discover_comic_inputs([str(tree)])
        assert [os.path.basename(p) for p in normal.archives] == [
            "A.cbz", "B.cbr",
        ]
        assert [os.path.basename(p) for p in normal.pdfs] == ["C.pdf"]
        assert normal.folders == []

        # -O mode (include_folders=True) also discovers flat & chaptered loose folders.
        wide = cca.discover_comic_inputs([str(tree)], include_folders=True)
        assert [os.path.basename(p) for p in wide.archives] == [
            "A.cbz", "B.cbr",
        ]
        assert [os.path.basename(p) for p in wide.pdfs] == ["C.pdf"]
        assert sorted(os.path.basename(p) for p in wide.folders) == [
            "Chaptered Book", "Loose Book",
        ]

    def test_single_avif_cbz_file(self, tmp_path):
        big = b"A" * (12 * 1024)
        tiny = b"t" * 100
        src = tmp_path / "src"
        out = tmp_path / "out"
        cbz = src / "Solo.cbz"
        _make_cbz(cbz, {"01.avif": big, "02.avif": tiny, "03.avif": big},
                  comment=b"Solo.cbr")
        _make_cbz(src / "Untouched.cbz", {"01.avif": tiny, "02.avif": big})

        rc = cc.main(["-O", "empty", str(cbz), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert os.listdir(out) == ["Solo.cbz"]
        data, comp, comment = _read_cbz(out / "Solo.cbz")
        assert sorted(data) == ["1.avif", "2.avif"]
        assert data["1.avif"] == big
        assert all(c == zipfile.ZIP_STORED for c in comp.values())
        assert comment == b"Solo.cbr"

    def test_loose_page_folder_packed_losslessly_then_phase_runs(self, tmp_path):
        folder = tmp_path / "src" / "My Loose Comic"
        folder.mkdir(parents=True)
        out = tmp_path / "out"
        p1 = b"J" * (12 * 1024)
        p2 = b"x" * 100  # blank
        p3 = b"K" * (12 * 1024)
        (folder / "001.jpg").write_bytes(p1)
        (folder / "002.jpg").write_bytes(p2)
        (folder / "003.jpg").write_bytes(p3)
        (folder / "Thumbs.db").write_bytes(b"junk")

        rc = cc.main(["-O", "empty", str(folder), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert os.listdir(folder.parent) == ["My Loose Comic"]
        target = out / "My Loose Comic.cbz"
        assert target.is_file()
        data, comp, comment = _read_cbz(target)
        # Original JPEG bytes preserved without re-encoding; blank page dropped.
        assert sorted(data) == ["1.jpg", "2.jpg"]
        assert data["1.jpg"] == p1
        assert data["2.jpg"] == p3
        assert all(c == zipfile.ZIP_STORED for c in comp.values())
        assert comment == b"My Loose Comic"

    def test_non_cbz_archive_packed_and_skipped_on_rerun(self, tmp_path):
        # A zip archive wearing a .cbr extension (handled by zip extractor without unrar).
        p1 = b"P" * (12 * 1024)
        p2 = b"Q" * (12 * 1024)
        src = tmp_path / "src"
        out = tmp_path / "out"
        cbr = src / "Issue 01.cbr"
        _make_cbz(cbr, {"a.png": p1, "b.png": p2},
                  compression=zipfile.ZIP_DEFLATED)

        rc = cc.main(["-O", "repack", str(cbr), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert os.listdir(src) == ["Issue 01.cbr"]
        cbz = out / "Issue 01.cbz"
        data, comp, comment = _read_cbz(cbz)
        assert data == {"1.png": p1, "2.png": p2}
        assert all(c == zipfile.ZIP_STORED for c in comp.values())
        assert comment == b"Issue 01.cbr"

        mtime = os.path.getmtime(cbz)
        rc2 = cc.main(["-O", "repack", str(cbr), str(out)],
                      program="convert-comics")
        assert rc2 == 0
        assert os.path.getmtime(cbz) == mtime

    def test_pdf_vetting_skips_non_comic_and_packs_comic(self, tmp_path,
                                                         monkeypatch):
        lib = tmp_path / "pdfs"
        lib.mkdir()
        out = tmp_path / "out"
        comic_pdf = lib / "Scanned.pdf"
        doc_pdf = lib / "Article.pdf"
        comic_pdf.write_bytes(b"%PDF-1.4\n")
        doc_pdf.write_bytes(b"%PDF-1.4\n")

        p1 = b"C" * (12 * 1024)
        p2 = b"D" * (12 * 1024)

        def fake_verdict(path, max_height_px="0"):
            is_comic = os.path.basename(path) == "Scanned.pdf"
            return (is_comic, 20, 20 if is_comic else 2, 150)

        def fake_extract(src, destination, *_args, **_kwargs):
            os.makedirs(destination, exist_ok=True)
            with open(os.path.join(destination, "p1.jpg"), "wb") as fh:
                fh.write(p1)
            with open(os.path.join(destination, "p2.jpg"), "wb") as fh:
                fh.write(p2)
            return None

        monkeypatch.setattr(comicpdf, "comic_pdf_verdict", fake_verdict)
        monkeypatch.setattr(cco, "extract", fake_extract)

        rc = cc.main(["-O", "repack", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert os.listdir(out) == ["Scanned.cbz"]
        data, comp, _ = _read_cbz(out / "Scanned.cbz")
        assert data == {"1.jpg": p1, "2.jpg": p2}
        assert all(c == zipfile.ZIP_STORED for c in comp.values())

    def test_single_file_names_then_empty(self, tmp_path, monkeypatch):
        big = b"N" * (12 * 1024)
        tiny = b"z" * 100
        src = tmp_path / "src"
        out = tmp_path / "out"
        messy = src / "Messy_[Scan].cbz"
        _make_cbz(messy, {"01.avif": big, "02.avif": tiny, "03.avif": big})
        _make_cbz(src / "Sibling_[Keep].cbz", {"01.avif": big})
        monkeypatch.setattr(
            toolcapture, "run",
            _fake_clean_names({"Messy_[Scan].cbz": "Messy.cbz"}))

        rc = cc.main(["-O", "names,empty", str(messy), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert os.listdir(out) == ["Messy.cbz"]
        assert sorted(os.listdir(src)) == [
            "Messy_[Scan].cbz", "Sibling_[Keep].cbz",
        ]
        data, _, _ = _read_cbz(out / "Messy.cbz")
        assert sorted(data) == ["1.avif", "2.avif"]


def _not_asked(*_args, **_kwargs):
    raise AssertionError("the pages were looked at apart")


class TestOnlyParallelPhasesAndResumability:
    """Per-book dependency waves, immediate output, and skipped-book log."""

    def _scanning(self, monkeypatch, ads, seen):
        """A stubbed scan that calls the pages at ``ads`` ads, and a chapter
        search handed what it read; either separate look fails the test."""
        monkeypatch.setattr(aicomicpage, "resolve_models", lambda: [])
        monkeypatch.setattr(aiads, "models_for", lambda _kind: [object()])
        monkeypatch.setattr(aicomicchapters, "enabled", lambda: True)
        monkeypatch.setattr(aicomicchapters, "min_pages", lambda: 3)
        monkeypatch.setattr(comicchapters, "styles", lambda: ("comicinfo",))
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_kw: 0)

        def fake_scan(paths, **_kw):
            seen.append(len(paths))
            return aicomicscan.Scan(
                _judged(*(i in ads for i in range(len(paths)))),
                [aicomicchapters.PageRead()] * len(paths))

        def fake_find_chapters(paths, *, reads=None, **_kw):
            assert reads is not None and len(reads) == len(paths)
            return [
                comicchapters.ComicChapter(0, "Opening"),
                comicchapters.ComicChapter(3, "Act 2"),
            ]

        monkeypatch.setattr(aicomicscan, "scan_pages", fake_scan)
        monkeypatch.setattr(aicomicads, "verdicts", _not_asked)
        monkeypatch.setattr(aicomicchapters, "find_comic_chapters",
                            fake_find_chapters)

    def test_ads_and_chapters_share_one_look_and_remap_chapters(
            self, tmp_path, monkeypatch):
        """When ads and chapters are both selected on an unchaptered long
        book, its pages are looked at once for both, and chapter indices are
        remapped after ad drops."""
        lib = tmp_path / "in"
        out = tmp_path / "out"
        big = b"B" * (12 * 1024)
        # 6 pages: page 0 and page 3 are ads; chapters start at original
        # pages 0 ("Opening") and 3 ("Act 2"), which must remap onto surviving
        # indices 0 (orig 1) and 2 (orig 4).
        _make_cbz(lib / "Long.cbz",
                  {"%02d.avif" % i: big + bytes([i]) for i in range(6)})
        seen: list[int] = []
        self._scanning(monkeypatch, (0, 3), seen)

        rc = cc.main(["-O", "ads,chapters", "-A", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert seen == [6]
        data, _, _ = _read_cbz(out / "Long.cbz")
        assert sorted(k for k in data if k.endswith(".avif")) == [
            "1.avif", "2.avif", "3.avif", "4.avif",
        ]
        _meta, bookmarks = comicchapters.read_comic_info(data["ComicInfo.xml"])
        assert bookmarks == {0: "Opening", 2: "Act 2"}

    def test_empty_finishes_before_the_shared_look(
            self, tmp_path, monkeypatch):
        """empty runs first; ads and chapters look at the pages it left."""
        lib = tmp_path / "in"
        out = tmp_path / "out"
        big = b"B" * (12 * 1024)
        tiny = b"z" * 100
        _make_cbz(lib / "Combo.cbz", {
            "01.avif": big, "02.avif": tiny, "03.avif": big,
            "04.avif": big, "05.avif": big,
        })
        seen: list[int] = []
        self._scanning(monkeypatch, (), seen)

        rc = cc.main(["-O", "empty,ads,chapters", "-A", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 0
        assert seen == [4]

    def test_a_short_book_is_checked_for_ads_alone(
            self, tmp_path, monkeypatch):
        """A book too short for chapters has the ad check's own look."""
        lib = tmp_path / "in"
        big = b"B" * (12 * 1024)
        _make_cbz(lib / "Short.cbz", {"1.avif": big, "2.avif": big})
        seen: list[int] = []
        self._scanning(monkeypatch, (), seen)
        checked: list[int] = []

        def fake_verdicts(paths, **_kw):
            checked.append(len(paths))
            return _judged(*[False] * len(paths))

        monkeypatch.setattr(aicomicads, "verdicts", fake_verdicts)
        assert cc.main(["-O", "ads,chapters", "-A", str(lib),
                        str(tmp_path / "out")], program="convert-comics") == 0
        assert (seen, checked) == ([], [2])

    def test_a_scan_that_fails_leaves_the_book_as_it_was(
            self, tmp_path, monkeypatch):
        """No page is dropped and no chapter looked for again."""
        lib = tmp_path / "in"
        out = tmp_path / "out"
        big = b"B" * (12 * 1024)
        _make_cbz(lib / "Long.cbz",
                  {"%d.avif" % i: big for i in range(1, 6)})
        self._scanning(monkeypatch, (), [])

        def broken(_paths, **_kw):
            raise RuntimeError("the scan broke")

        monkeypatch.setattr(aicomicscan, "scan_pages", broken)
        monkeypatch.setattr(aicomicchapters, "find_comic_chapters", _not_asked)
        assert cc.main(["-O", "ads,chapters", "-A", str(lib), str(out)],
                       program="convert-comics") == 0
        assert not out.exists()

    def test_completed_book_written_immediately_even_if_another_fails(
            self, tmp_path, monkeypatch):
        """A book that finishes is written to <outputDir> right away rather
        than waiting for all books to finish, aiding resumability."""
        lib = tmp_path / "in"
        out = tmp_path / "out"
        big = b"G" * (12 * 1024)
        tiny = b"z" * 100
        _make_cbz(lib / "01 Good.cbz", {"01.avif": big, "02.avif": tiny})
        _make_cbz(lib / "02 AllEmpty.cbz", {"01.avif": tiny, "02.avif": tiny})
        monkeypatch.setattr(aicomicpage, "resolve_models", lambda: [])

        rc = cc.main(["-O", "empty", str(lib), str(out)],
                     program="convert-comics")
        assert rc == 1
        assert (out / "01 Good.cbz").exists()
        assert not (out / "02 AllEmpty.cbz").exists()

    def test_unchanged_books_skipped_on_rerun_and_rechecked_when_widened(
            self, tmp_path, monkeypatch):
        """An unchanged book is recorded in convert-comics-only-skipped.txt
        so a rerun with the same phases skips it without calling the model;
        widening phases, modifying the input, or passing -c processes it."""
        lib = tmp_path / "in"
        out = tmp_path / "out"
        big = b"C" * (12 * 1024)
        book = lib / "Clean.cbz"
        _make_cbz(book, {"1.avif": big, "2.avif": big, "3.avif": big,
                         "4.avif": big})

        ads_calls = 0
        chapter_calls = 0
        monkeypatch.setattr(aiads, "models_for", lambda _kind: [object()])
        monkeypatch.setattr(aicomicchapters, "enabled", lambda: True)
        monkeypatch.setattr(aicomicchapters, "min_pages", lambda: 2)
        monkeypatch.setattr(comicchapters, "styles", lambda: ("comicinfo",))
        monkeypatch.setattr(tooldeps, "require_tools", lambda *_a, **_kw: 0)

        def fake_verdicts(paths, **_kw):
            nonlocal ads_calls
            ads_calls += 1
            return _judged(*[False] * len(paths))

        def fake_scan(paths, **_kw):
            return aicomicscan.Scan(
                fake_verdicts(paths),
                [aicomicchapters.PageRead()] * len(paths))

        def fake_find_chapters(paths, **_kw):
            nonlocal chapter_calls
            chapter_calls += 1
            return []

        monkeypatch.setattr(aicomicscan, "scan_pages", fake_scan)
        monkeypatch.setattr(aicomicads, "verdicts", fake_verdicts)
        monkeypatch.setattr(aicomicchapters, "find_comic_chapters",
                            fake_find_chapters)

        # 1st run: -O ads -A checks Clean.cbz, finds no ads, records skip.
        assert cc.main(["-O", "ads", "-A", str(lib), str(out)],
                       program="convert-comics") == 0
        assert ads_calls == 1
        assert not out.exists()

        # 2nd run with same phases: skipped from log, model not called again.
        assert cc.main(["-O", "ads", "-A", str(lib), str(out)],
                       program="convert-comics") == 0
        assert ads_calls == 1

        # 3rd run widening phases to ads,chapters: re-checked!
        assert cc.main(["-O", "ads,chapters", "-A", str(lib), str(out)],
                       program="convert-comics") == 0
        assert ads_calls == 2
        assert chapter_calls == 1

        # 4th run with same widened phases: skipped again.
        assert cc.main(["-O", "ads,chapters", "-A", str(lib), str(out)],
                       program="convert-comics") == 0
        assert ads_calls == 2
        assert chapter_calls == 1

        # 5th run after modifying the input file: key changed -> re-checked.
        _make_cbz(book, {"1.avif": big + b"X", "2.avif": big, "3.avif": big,
                         "4.avif": big})
        assert cc.main(["-O", "ads", "-A", str(lib), str(out)],
                       program="convert-comics") == 0
        assert ads_calls == 3

        # 6th run with -c copies the unchanged book even though it was logged.
        assert cc.main(["-O", "ads", "-A", "-c", str(lib), str(out)],
                       program="convert-comics") == 0
        assert (out / "Clean.cbz").exists()

    def test_failed_book_not_recorded_in_skipped_log(
            self, tmp_path, monkeypatch):
        """A book that failed (all pages empty) must not be added to the
        skipped log, so a subsequent run retries it."""
        lib = tmp_path / "in"
        out = tmp_path / "out"
        tiny = b"z" * 100
        _make_cbz(lib / "Bad.cbz", {"01.avif": tiny, "02.avif": tiny})
        monkeypatch.setattr(aicomicpage, "resolve_models", lambda: [])

        assert cc.main(["-O", "empty", str(lib), str(out)],
                       program="convert-comics") == 1
        assert cc.main(["-O", "empty", str(lib), str(out)],
                       program="convert-comics") == 1

