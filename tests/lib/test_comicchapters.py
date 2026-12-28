"""Tests for writing a comic's chapters into its .cbz - medialib.lib.comicchapters
- and for convert-comics packing a book whose pages sit in chapter folders.

What is pinned: comicChapterStyle picks the ways (both by default, off for
none); ComicInfo.xml bookmarks the chapters' first pages, escaped; the
chapter folders are numbered, made safe, and hold the pages between their
starts; the pages keep their book-wide names; a book of fewer than two
chapters is left as it was; and the archive holds the folders and the
ComicInfo.xml, in reading order.
"""

from __future__ import annotations

import os
import shutil
import zipfile
from xml.etree import ElementTree

import pytest

from medialib.cli import convert_comics as cc
from medialib.cli.convert_comics_archive import package_book
from medialib.lib import comicchapters
from medialib.lib.comicchapters import COMIC_INFO, ComicChapter

pytestmark = pytest.mark.pure


def _book(tmp_path, count: int):
    book = tmp_path / "book"
    book.mkdir()
    for number in range(1, count + 1):
        (book / ("%03d.avif" % number)).write_bytes(b"page %d" % number)
    return book


def _tree(book) -> list[str]:
    return sorted(os.path.relpath(os.path.join(parent, name), book)
                  .replace(os.sep, "/")
                  for parent, _dirs, names in os.walk(book) for name in names)


class TestStyles:
    def test_both_by_default(self, monkeypatch):
        monkeypatch.delenv(comicchapters.STYLE_VARIABLE, raising=False)
        assert comicchapters.styles() == ("comicinfo", "folders")

    @pytest.mark.parametrize("given, ways", [
        ("off", ()),
        ("folders", ("folders",)),
        (" Folders , comicinfo ", ("comicinfo", "folders")),
        ("comicinfo,pdfoutline", ("comicinfo",)),
    ])
    def test_as_the_setting_says(self, monkeypatch, given, ways):
        monkeypatch.setenv(comicchapters.STYLE_VARIABLE, given)
        assert comicchapters.styles() == ways


class TestComicInfo:
    def test_bookmarks_the_first_pages(self):
        text = comicchapters.comic_info_xml(
            [ComicChapter(0, 'The "Glass" Harbour & Co'), ComicChapter(24, "")],
            48)
        root = ElementTree.fromstring(text.encode("utf-8"))
        assert root.findtext("PageCount") == "48"
        pages = root.find("Pages")
        assert pages is not None
        assert [(page.get("Image"), page.get("Bookmark")) for page in pages] == [
            ("0", 'The "Glass" Harbour & Co'), ("24", "Chapter 2")]


class TestFolderName:
    def test_padded_and_made_safe(self):
        assert comicchapters.folder_name(3, 'Night: Part 1/2 "Ash"?', 2) == \
            "03 Night Part 1 2 Ash"

    def test_untitled_is_its_number(self):
        assert comicchapters.folder_name(7, "", 3) == "007"

    def test_long_title_cut(self):
        name = comicchapters.folder_name(1, "word " * 40, 2)
        assert len(name) <= 3 + 60 and not name.endswith(" ")


class TestWrite:
    def test_folders_and_comicinfo(self, tmp_path):
        book = _book(tmp_path, 10)
        assert comicchapters.write_comic_chapters(
            str(book), [ComicChapter(0, "Tidewater #1"),
                        ComicChapter(4, "Tidewater #2"),
                        ComicChapter(7, "")],
            ("comicinfo", "folders"))
        assert _tree(book) == [
            "01 Tidewater #1/001.avif", "01 Tidewater #1/002.avif",
            "01 Tidewater #1/003.avif", "01 Tidewater #1/004.avif",
            "02 Tidewater #2/005.avif", "02 Tidewater #2/006.avif",
            "02 Tidewater #2/007.avif",
            "03/008.avif", "03/009.avif", "03/010.avif",
            COMIC_INFO]
        root = ElementTree.parse(str(book / COMIC_INFO)).getroot()
        assert [page.get("Image") for page in root.iter("Page")] == \
            ["0", "4", "7"]

    def test_pages_before_a_late_first_chapter_are_their_own(self):
        late = [ComicChapter(4, "A"), ComicChapter(9, "B")]
        assert comicchapters.cover_first_page(late) == [
            ComicChapter(0, comicchapters.OPENING_TITLE), *late]
        assert comicchapters.cover_first_page([ComicChapter(3, "A"), late[1]]) == [
            ComicChapter(0, "A"), late[1]]

    def test_the_first_chapter_starts_on_the_first_page(self, tmp_path):
        book = _book(tmp_path, 8)
        comicchapters.write_comic_chapters(
            str(book), [ComicChapter(2, "A"), ComicChapter(5, "B")],
            ("folders",))
        assert _tree(book)[0] == "01 A/001.avif"
        assert COMIC_INFO not in _tree(book)

    def test_comicinfo_alone_leaves_the_pages(self, tmp_path):
        book = _book(tmp_path, 6)
        comicchapters.write_comic_chapters(
            str(book), [ComicChapter(0, "A"), ComicChapter(3, "B")],
            ("comicinfo",))
        assert _tree(book) == ["%03d.avif" % n for n in range(1, 7)] + \
            [COMIC_INFO]

    @pytest.mark.parametrize("chapters", [
        [ComicChapter(0, "Only")],
        [ComicChapter(0, "A"), ComicChapter(40, "past the end")],
    ])
    def test_fewer_than_two_chapters_change_nothing(self, tmp_path, chapters):
        book = _book(tmp_path, 6)
        before = _tree(book)
        assert not comicchapters.write_comic_chapters(
            str(book), chapters, ("comicinfo", "folders"))
        assert _tree(book) == before


@pytest.mark.skipif(shutil.which("zip") is None, reason="needs zip")
def test_package_book_packs_chapter_folders_in_order(tmp_path):
    book = _book(tmp_path, 6)
    comicchapters.write_comic_chapters(
        str(book), [ComicChapter(0, "First"), ComicChapter(3, "Second")],
        ("comicinfo", "folders"))

    class Counters:
        def note(self, *_args, **_kwargs):
            pass

        def bump(self, *_args):
            pass

    out = tmp_path / "out"
    stage = tmp_path / "stage"
    stage.mkdir()
    assert package_book(str(book), str(out), "Omnibus.cbz", "Omnibus.cbr",
                        str(stage), Counters())  # type: ignore[arg-type]
    with zipfile.ZipFile(str(out / "Omnibus.cbz")) as packed:
        names = packed.namelist()
    assert sorted(names) == _tree(book)
    pages = sorted(name for name in names if name.endswith(".avif"))
    assert [name.rsplit("/", 1)[1] for name in pages] == \
        ["%03d.avif" % n for n in range(1, 7)]


class _Counters:
    def __init__(self):
        self.bumped: list[str] = []

    def note(self, line, failed=False):
        pass

    def bump(self, name, *_args):
        self.bumped.append(name)


_COMIC_INFO = b"""<?xml version="1.0" encoding="utf-8"?>
<ComicInfo xmlns="urn:example">
  <Series>Ember Coast</Series>
  <Number>1</Number>
  <Summary>  Two   issues  </Summary>
  <Writer></Writer>
  <PageWidth>1200</PageWidth>
  <Pages>
    <Page Image="0" Bookmark="Salt" />
    <Page Image="2" Type="Story" />
    <Page Image="3" Bookmark="Rope" />
    <Page Image="x" Bookmark="bad index" />
  </Pages>
</ComicInfo>
"""


class TestReadComicInfo:
    def test_fields_and_bookmarks(self):
        metadata, bookmarks = comicchapters.read_comic_info(_COMIC_INFO)
        assert metadata == {"Series": "Ember Coast", "Number": "1",
                            "Summary": "Two issues"}
        assert bookmarks == {0: "Salt", 3: "Rope"}

    def test_not_xml_is_nothing(self):
        assert comicchapters.read_comic_info(b"<ComicInfo><Series>") == ({}, {})


def _unpacked(tmp_path, files: dict[str, bytes]):
    root = tmp_path / "unpacked"
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


class TestInputChapters:
    def test_bookmarks_follow_the_pages_through_flattening(self, tmp_path):
        root = _unpacked(tmp_path, {
            "ComicInfo.xml": _COMIC_INFO,
            "a/p1.jpg": b"1", "a/p2.jpg": b"2", "b/p1.jpg": b"3",
            "b/p2.jpg": b"4"})
        metadata, marked, fields = comicchapters.read_unpacked(str(root))
        assert ("Series", "Ember Coast") in fields
        assert marked == {"a/p1.jpg": "Salt", "b/p2.jpg": "Rope"}
        # As _flatten names them: the clashing names of b/ get a suffix.
        record = comicchapters.source_record(metadata, marked, {
            "p1.jpg": "a/p1.jpg", "p2.jpg": "a/p2.jpg",
            "p1 (1).jpg": "b/p1.jpg", "p2 (1).jpg": "b/p2.jpg",
            "ComicInfo.xml": "ComicInfo.xml"})
        assert record["metadata"]["Series"] == "Ember Coast"
        assert comicchapters.input_chapters(
            record, ["p1.avif", "p1 (1).avif", "p2.avif", "p2 (1).avif"]) == [
            ComicChapter(0, "Salt"), ComicChapter(3, "Rope")]

    def _folders(self, *pairs):
        return {"metadata": {}, "pages": {
            name: {"folder": folder} for name, folder in pairs}}

    def test_folders_that_run_together_are_chapters(self):
        record = self._folders(("001", "01 Salt"), ("002", "01 Salt"),
                               ("003", "02 Rope/scans"), ("004", "03"))
        assert comicchapters.input_chapters(
            record, ["001.avif", "002.avif", "003.avif", "004.avif"]) == [
            ComicChapter(0, "Salt"), ComicChapter(2, "Rope"),
            ComicChapter(3, "")]

    def test_a_folder_the_whole_book_was_packed_in_is_not_a_chapter(self):
        record = self._folders(("001", "Omnibus/01 Salt"),
                               ("002", "Omnibus/02 Rope"))
        assert comicchapters.input_chapters(record, ["001.avif", "002.avif"]) \
            == [ComicChapter(0, "Salt"), ComicChapter(1, "Rope")]

    @pytest.mark.parametrize("pairs", [
        # Two pages loose at the root and one in a folder a scanner left.
        (("a", ""), ("b", ""), ("c", "nested")),
        # A cover loose beside the chapter folders.
        (("001", ""), ("002", "01 Salt"), ("003", "02 Rope")),
        # The same, inside the folder the book was packed in.
        (("001", "Omni"), ("002", "Omni/01 Salt"), ("003", "Omni/02 Rope")),
    ])
    def test_a_page_beside_the_folders_means_they_are_not_chapters(self,
                                                                    pairs):
        record = self._folders(*pairs)
        assert comicchapters.input_chapters(
            record, [name + ".avif" for name, _folder in pairs]) == []

    def test_interleaved_folders_are_not(self):
        record = self._folders(("001", "a"), ("002", "b"), ("003", "a"))
        assert comicchapters.input_chapters(
            record, ["001.avif", "002.avif", "003.avif"]) == []

    def test_one_folder_is_not(self):
        record = self._folders(("001", "Book"), ("002", "Book"))
        assert comicchapters.input_chapters(record, ["001.avif",
                                                     "002.avif"]) == []

    def test_no_record_is_nothing(self):
        assert comicchapters.input_chapters({}, ["001.avif"]) == []

    def test_take_source_reads_once(self, tmp_path):
        path = str(tmp_path / "deep" / "book.source.json")
        comicchapters.write_source(path, {"pages": {}})
        assert comicchapters.take_source(path) == {"pages": {}}
        assert comicchapters.take_source(path) == {}


def test_a_chaptered_book_keeps_its_chapters_through_a_second_unpacking(
        tmp_path, monkeypatch):
    """What this command writes, unpacked again by it, gives the same
    chapters back - the folders and the bookmarks both."""
    from medialib.cli import convert_comics_archive as cca

    monkeypatch.setattr(cca.archives, "unsafe_members", lambda *_a: [])
    book = _book(tmp_path, 9)
    chapters = [ComicChapter(0, "Salt"), ComicChapter(3, "Rope"),
                ComicChapter(6, "Tar")]
    comicchapters.write_comic_chapters(str(book), chapters,
                                       ("comicinfo", "folders"))
    archive = tmp_path / "Omnibus.cbz"
    with zipfile.ZipFile(str(archive), "w") as packed:
        for name in _tree(book):
            packed.write(str(book / name), name)

    for ways in (("comicinfo",), ("folders",)):
        unpacked = tmp_path / ("again-" + ways[0])
        record = str(tmp_path / ("record-" + ways[0]))
        if ways == ("folders",):
            with zipfile.ZipFile(str(archive)) as packed, \
                    zipfile.ZipFile(str(tmp_path / "folders.cbz"), "w") as out:
                for name in packed.namelist():
                    if name != COMIC_INFO:
                        out.writestr(name, packed.read(name))
            source = tmp_path / "folders.cbz"
        else:
            source = archive
        cca.extract(str(source), str(unpacked), 2960, threads=2,
                    record=record)
        pages = sorted(os.listdir(unpacked))
        assert pages == ["%03d.avif" % n for n in range(1, 10)]
        found = comicchapters.input_chapters(
            comicchapters.take_source(record), pages)
        assert [chapter.first_page for chapter in found] == [0, 3, 6]
        assert [chapter.title for chapter in found] == ["Salt", "Rope", "Tar"]


class TestConvertComicsWritesChapters:
    @pytest.fixture(autouse=True)
    def _model(self, monkeypatch):
        monkeypatch.setattr(cc.aicomicchapters, "enabled", lambda: True)
        monkeypatch.setattr(cc.aiads, "models_for", lambda _kind: [])

    def _chapters(self, book, name, **settings):
        result = cc.apply_book_phases(str(book), name, ("chapters",),
                                      **settings)
        return result.chapter_outcome, result.chapter_count

    def _never_asked(self, monkeypatch):
        monkeypatch.setattr(cc.aicomicchapters, "find_comic_chapters",
                            lambda *_a, **_k: pytest.fail("asked"))

    def test_its_own_chapters_are_kept_without_asking(self, tmp_path,
                                                      monkeypatch):
        monkeypatch.setenv("comicChapterMinPages", "1")
        book = _book(tmp_path, 6)
        self._never_asked(monkeypatch)
        monkeypatch.setattr(
            cc, "_input_chapters",
            lambda *_a: [ComicChapter(0, "A"), ComicChapter(2, "B")])
        assert self._chapters(book, "Issue.cbz",
                              source={"metadata": {}},
                              finalize=True) == ("kept", 2)
        assert "02 B/3.avif" in _tree(book)

    def test_the_research_is_given_the_account(self, tmp_path, monkeypatch):
        monkeypatch.setenv("comicChapterMinPages", "5")
        book = _book(tmp_path, 6)
        told = []

        def found(_pages, **kwargs):
            told.append("\n\n".join(kwargs["account"]))
            return []

        monkeypatch.setattr(cc.aicomicchapters, "find_comic_chapters", found)
        self._chapters(book, "Omnibus.cbr",
                       source={"metadata": {"Series": "Ember"}},
                       source_path="Harbour/Omnibus.cbr",
                       out_name="Omnibus.cbz")
        assert "Its name: Omnibus.cbr" in told[0]
        assert "- Series: Ember" in told[0]
        assert "It is written out as: Omnibus.cbz" in told[0]

    def test_a_long_book_is_given_its_chapters(self, tmp_path, monkeypatch):
        monkeypatch.setenv("comicChapterMinPages", "5")
        book = _book(tmp_path, 6)
        asked = []

        def found(pages, **kwargs):
            asked.append((len(pages), kwargs["book_name"]))
            return [ComicChapter(0, "A"), ComicChapter(3, "B")]

        monkeypatch.setattr(cc.aicomicchapters, "find_comic_chapters", found)
        assert self._chapters(book, "Omnibus.cbz") == ("written", 2)
        assert asked == [(6, "Omnibus.cbz")]
        assert "01 A/1.avif" in _tree(book)

    def test_a_book_at_the_cutoff_is_not_looked_through(self, tmp_path,
                                                        monkeypatch):
        monkeypatch.setenv("comicChapterMinPages", "6")
        self._never_asked(monkeypatch)
        self._chapters(_book(tmp_path, 6), "Issue.cbz")

    def test_style_off_asks_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("comicChapterMinPages", "1")
        monkeypatch.setenv(comicchapters.STYLE_VARIABLE, "off")
        self._never_asked(monkeypatch)
        assert self._chapters(_book(tmp_path, 6), "Omnibus.cbz") == ("off", 0)


@pytest.mark.parametrize("info,folders,wanted", [
    (True, False, [(0, "One"), (2, "Two")]),
    (False, True, [(0, "One"), (2, "Two")]), (False, False, [])])
def test_the_chapters_of_a_packed_book_are_read_from_it(tmp_path, info, folders,
                                                        wanted):
    book = tmp_path / "book.cbz"
    with zipfile.ZipFile(book, "w") as packed:
        for at in range(3):
            folder = ("01 One/", "02 Two/")[at // 2] if folders else ""
            packed.writestr("%s%d.avif" % (folder, at + 1), "page")
        if info:
            packed.writestr("ComicInfo.xml", '<ComicInfo><Pages>'
                            '<Page Image="0" Bookmark="One"/>'
                            '<Page Image="2" Bookmark="Two"/>'
                            '</Pages></ComicInfo>')
    assert [tuple(one) for one in comicchapters.packaged_chapters(str(book))
            ] == wanted


def test_a_packed_book_that_cannot_be_read_has_none(tmp_path):
    (tmp_path / "book.cbz").write_bytes(b"PK no zip")
    assert comicchapters.packaged_chapters(str(tmp_path / "book.cbz")) == []
