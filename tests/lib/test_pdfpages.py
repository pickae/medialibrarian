"""Taking pages out of a PDF - medialib.lib.pdfpages."""

from __future__ import annotations

import os
import re
import subprocess

import pytest

from medialib.lib import pdfarchive, pdfobjects, pdfpages, tooldeps
from tests import pdfs

pytestmark = [
    pytest.mark.media,
    pytest.mark.skipif(not all(map(tooldeps.tool_present, (
        "qpdf", "pdfinfo", "pdftoppm", "pdftotext"))),
        reason="needs qpdf and poppler"),
]


def _text(path, number: int) -> str:
    return subprocess.run(
        ["pdftotext", "-f", str(number), "-l", str(number), str(path), "-"],
        check=True, capture_output=True, text=True).stdout.strip()


def _references(value) -> list[str]:
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [ref for one in value for ref in _references(one)]
    return [value] if isinstance(value, str) \
        and re.fullmatch(r"\d+ \d+ R", value) else []


def _lost(document: pdfobjects.Document) -> list[str]:
    """What is left of pages that are not there, and what points at nothing."""
    pages = {page.ref for page in document.pages}
    found = []
    for ref, held in document._objects.items():
        value = held["stream"].get("dict") if "stream" in held else held["value"]
        if isinstance(value, dict) and value.get("/Type") == "/Page" \
                and ref not in pages:
            found.append("the page " + ref)
        found += ["%s to %s" % (ref, to) for to in _references(value)
                  if document.resolved(to) is None]
    return found


def _bookmarks(document: pdfobjects.Document, above=None) -> list:
    """Each bookmark's title, page and those under it."""
    pages = {page.ref: number for number, page in enumerate(document.pages, 1)}
    named = pdfpages._Mending(document, ())
    named._name_places(document.catalogue())
    held = document.resolved(above or document.catalogue()["/Outlines"])
    found, ref, before = [], held.get("/First"), None
    while ref:
        one = document.resolved(ref)
        assert one.get("/Prev") == before
        place = one.get("/Dest")
        if place is None and one.get("/A"):
            place = document.resolved(one["/A"])["/D"]
        found.append((one["/Title"][2:], pages.get(named._page_of(place)),
                      _bookmarks(document, ref)))
        before, ref = ref, one.get("/Next")
    assert held.get("/Last") == before
    return found


@pytest.fixture
def book(tmp_path):
    path = str(tmp_path / "book.pdf")
    pdfs.pointed(path)
    return path


@pytest.fixture
def trimmed(book, tmp_path):
    """The PDF without its page 4."""
    dest = str(tmp_path / "trimmed.pdf")
    assert pdfpages.keep(book, dest, [1, 2, 3, 5, 6]) == []
    return dest


class TestDraw:
    def test_a_page_is_drawn_as_a_reader_shows_it(self, book, tmp_path):
        assert pdfpages.count(book) == 6
        drawn = pdfpages.draw(book, str(tmp_path), 200)
        assert [os.path.basename(path) for path in drawn] == [
            "page-%d.jpg" % number for number in range(1, 7)]
        assert self._size(drawn[0]) == (155, 200)
        assert self._size(drawn[4]) == (200, 100)

    @staticmethod
    def _size(path) -> tuple[int, int]:
        with open(path, "rb") as handle:
            data = handle.read()
        at = re.search(rb"\xff[\xc0-\xc2]", data).start()
        return (int.from_bytes(data[at + 7:at + 9], "big"),
                int.from_bytes(data[at + 5:at + 7], "big"))

    def test_what_cannot_be_opened_has_no_pages(self, book, tmp_path):
        locked = str(tmp_path / "locked.pdf")
        subprocess.run(["qpdf", "--encrypt", "open", "own", "256", "--", book,
                        locked], check=True)
        folder = tmp_path / "drawn"
        folder.mkdir()
        assert pdfpages.count(locked) == 0
        assert pdfpages.draw(locked, str(folder), 200) == []
        with pytest.raises(pdfobjects.PdfError):
            pdfpages.keep(locked, str(tmp_path / "out.pdf"), [1])


class TestKeep:
    def test_the_other_pages_stay(self, trimmed):
        assert [_text(trimmed, number) for number in range(1, 6)] == [
            "Page 1", "Page 2", "Page 3", "Page 5", "Page 6"]
        subprocess.run(["qpdf", "--check", trimmed], check=True,
                       capture_output=True)

    def test_nothing_points_at_the_page(self, book, trimmed):
        assert _lost(pdfobjects.Document(book)) == []
        document = pdfobjects.Document(trimmed)
        assert _lost(document) == []
        catalogue = document.catalogue()
        assert "/OpenAction" not in catalogue and "/Threads" not in catalogue
        assert list(document.resolved(catalogue["/Dests"])) == ["/kept"]
        names = document.resolved(document.resolved(
            catalogue["/Names"])["/Dests"])["/Names"]
        assert names[::2] == ["u:five"]
        fields = document.resolved(document.resolved(
            catalogue["/AcroForm"])["/Fields"])
        assert [document.resolved(field)["/T"] for field in fields] == ["u:stays"]

    def test_bookmarks(self, book, trimmed):
        assert _bookmarks(pdfobjects.Document(book)) == [
            ("First", 1, []), ("Fourth", 4, []),
            ("Over others", 4, [("Fourth inside", 4, []), ("Fifth", 5, [])]),
            ("Heading", None, [("Fourth alone", 4, [])])]
        document = pdfobjects.Document(trimmed)
        # Page 5 is the fourth now.
        assert _bookmarks(document) == [
            ("First", 1, []), ("Over others", 4, [("Fifth", 4, [])])]
        assert document.resolved(document.catalogue()["/Outlines"])["/Count"] == 3

    def test_links(self, trimmed):
        document = pdfobjects.Document(trimmed)
        links = [document.resolved(note) for note in document.resolved(
            document.page_values(document.pages[0])["/Annots"])]
        assert len(links) == 3
        # One said the sixth page, by its number.
        assert links[0]["/Dest"][0] == document.pages[4].ref
        assert links[1]["/A"]["/S"] == "/URI"
        assert links[2]["/Dest"] == "u:five"

    def test_tags(self, trimmed):
        document = pdfobjects.Document(trimmed)
        root = document.resolved(document.catalogue()["/StructTreeRoot"])
        whole = document.resolved(root["/K"])
        kids = [document.resolved(kid) for kid in whole["/K"]]
        pages = {page.ref: number for number, page in enumerate(document.pages, 1)}
        assert [(kid["/S"], pages.get(kid.get("/Pg"))) for kid in kids] == [
            ("/P", 1), ("/P", 2), ("/P", None), ("/P", 5), ("/Link", 1)]
        # What ran over from page 4 still has its part on the next page.
        assert pages[kids[2]["/K"][0]["/Pg"]] == 4
        assert kids[4]["/K"] == [1]
        assert root["/IDTree"]["/Names"][::2] == ["u:p1"]
        parents = root["/ParentTree"]["/Nums"]
        assert parents[::2] == [0, 1, 3, 4, 5, 7]
        assert parents[5] == [None, whole["/K"][2]]

    def test_where_the_catalogue_holds_the_trees_itself(self, book, tmp_path):
        document = pdfobjects.Document(book)
        document.update(document.root, {
            name: document.resolved(document.catalogue()[name])
            for name in ("/StructTreeRoot", "/Outlines")})
        source, dest = str(tmp_path / "held.pdf"), str(tmp_path / "out.pdf")
        document.write(source)
        pdfpages.keep(source, dest, [1, 2, 3, 5, 6])
        trimmed = pdfobjects.Document(dest)
        # What is above the first element and bookmark is their old root.
        assert not [one for one in _lost(trimmed) if "the page" in one]
        root = trimmed.resolved(trimmed.catalogue()["/StructTreeRoot"])
        assert len(trimmed.resolved(root["/K"])["/K"]) == 5
        assert len(_bookmarks(trimmed)) == 2

    @pytest.mark.parametrize("packed", ["generate", "disable"])
    def test_a_pdf_that_packs_its_objects(self, book, tmp_path, packed):
        source, dest = str(tmp_path / "packed.pdf"), str(tmp_path / "out.pdf")
        subprocess.run(["qpdf", "--object-streams=" + packed, book, source],
                       check=True)
        pdfpages.keep(source, dest, [1, 2, 3, 5, 6])
        document = pdfobjects.Document(dest)
        assert _lost(document) == []
        assert [title for title, _page, _under in _bookmarks(document)] == [
            "First", "Over others"]

    def test_an_owner_password_stays(self, book, tmp_path):
        closed, dest = str(tmp_path / "closed.pdf"), str(tmp_path / "out.pdf")
        subprocess.run(["qpdf", "--encrypt", "", "own", "256", "--modify=none",
                        "--", book, closed], check=True)
        pdfpages.keep(closed, dest, [1, 5])
        said = subprocess.run(["pdfinfo", dest], check=True, capture_output=True,
                              text=True).stdout
        assert re.search(r"Encrypted: +yes .*change:no", said)
        assert _text(dest, 2) == "Page 5"
        assert _bookmarks(pdfobjects.Document(dest))[0] == ("First", 1, [])

    @pytest.mark.parametrize("kept", [[], [1, 7]])
    def test_pages_it_does_not_have(self, book, tmp_path, kept):
        dest = str(tmp_path / "out.pdf")
        with pytest.raises(pdfobjects.PdfError):
            pdfpages.keep(book, dest, kept)
        assert not os.path.exists(dest)

    def test_a_page_lost_on_the_way(self, book, tmp_path, monkeypatch):
        dest = str(tmp_path / "out.pdf")
        monkeypatch.setattr(pdfpages, "count", lambda _path: 1)
        with pytest.raises(pdfobjects.PdfError):
            pdfpages.keep(book, dest, [1, 2])
        assert not os.path.exists(dest)


_CLAIMS = """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF
 xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description
 rdf:about="" xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/" %s>%s</rdf:Description>
<rdf:Description rdf:about="" xmlns:pdfuaid="http://www.aiim.org/pdfua/ns/id/">
<pdfuaid:part>1</pdfuaid:part></rdf:Description></rdf:RDF></x:xmpmeta>"""


class TestClaims:
    @pytest.mark.parametrize("claim", [
        ('pdfaid:part="2" pdfaid:conformance="B"', ""),
        ("", "<pdfaid:part>2</pdfaid:part>"
             "<pdfaid:conformance>B</pdfaid:conformance>")])
    def test_one_it_does_not_keep_to_goes(self, book, tmp_path, monkeypatch,
                                          claim):
        document = pdfobjects.Document(book)
        pdfarchive._describe_as(document, _CLAIMS % claim)
        claiming, dest = str(tmp_path / "claims.pdf"), str(tmp_path / "out.pdf")
        document.write(claiming)
        assert pdfarchive.claims(pdfobjects.Document(claiming)) == ["2b", "ua1"]
        asked = []
        monkeypatch.setattr(pdfarchive, "keeps_to", lambda _path, form: (
            asked.append(form) or form == "ua1"))
        assert pdfpages.keep(claiming, dest, [1, 2]) == ["PDF/A-2b"]
        assert asked == ["2b", "ua1"]
        assert pdfarchive.claims(pdfobjects.Document(dest)) == ["ua1"]
        assert _text(dest, 2) == "Page 2"

    def test_without_verapdf_none_is_kept_to(self, monkeypatch, book):
        monkeypatch.setattr(tooldeps, "tool_present", lambda _tool: False)
        assert not pdfarchive.keeps_to(book, "2b")


class TestSplit:
    """A sheet that becomes two pages, and what points at it."""

    @pytest.fixture
    def halves(self, book, tmp_path):
        """The book with page 4 cut in two, and with places on either half."""
        document = pdfobjects.Document(str(book))
        fourth = document.pages[3].ref
        document.update(fourth, {"/Annots": [], "/StructParents": None, "/B": []})
        document.update("35 0 R", {"/P": document.pages[0].ref})
        document.update("27 0 R", {"/Dest": [3, "/XYZ", 400, 700, None]})
        document.update("30 0 R", {
            "/Names": ["u:five", [document.pages[4].ref, "/Fit"], "u:four",
                       {"/D": [fourth, "/FitR", 306, 0, 612, 700]}]})
        document.update("31 0 R", {"/A": {"/S": "/GoTo", "/D": [
            fourth, "/XYZ", 30, 700, None]}})
        assert pdfpages.can_split(document, 4)
        assert not pdfpages.can_split(document, 1)
        pdfpages.split(document, {4: pdfpages.Cut(0.5)})
        dest = tmp_path / "halves.pdf"
        document.write(str(dest))
        return dest

    def test_the_halves_stand_in_its_place(self, halves):
        document = pdfobjects.Document(str(halves))
        assert [page.crop for page in document.pages[3:5]] == [
            (0, 0, 306, 792), (306, 0, 612, 792)]
        assert len(document.pages) == 7 and not _lost(document)
        assert document.resolved("2 0 R") is not None
        assert subprocess.run(["qpdf", "--check", str(halves)],
                              capture_output=True).returncode == 0

    def test_one_half_can_go_without_the_other(self, halves, tmp_path):
        dest = str(tmp_path / "out.pdf")
        pdfpages.keep(str(halves), dest, [1, 2, 3, 5, 6, 7])
        document = pdfobjects.Document(dest)
        assert len(document.pages) == 6 and not _lost(document)
        assert document.pages[3].crop == (306, 0, 612, 792)

    def test_what_points_at_it_leads_to_the_right_one(self, halves):
        def flat(marks):
            for title, page, under in marks:
                yield title, page
                yield from flat(under)
        assert dict(flat(_bookmarks(pdfobjects.Document(str(halves))))) == {
            "First": 1, "Fourth": 5, "Over others": 4, "Fourth inside": 4,
            "Fifth": 6, "Heading": None, "Fourth alone": 5}
        document = pdfobjects.Document(str(halves))
        links = [document.resolved(note) for note in document.resolved(
            document.page_values(document.pages[0])["/Annots"])]
        pages = [page.ref for page in document.pages]
        assert pages.index(links[0]["/A"]["/D"][0]) == 3
        # One that gives the number of a page behind it.
        assert pages.index(links[1]["/Dest"][0]) == 6

    def test_the_other_pages_keep_their_labels(self, halves):
        document = pdfobjects.Document(str(halves))
        labels = document.resolved(document.catalogue()["/PageLabels"])["/Nums"]
        assert dict(zip(labels[::2], labels[1::2], strict=True)) == {
            0: {"/S": "/r", "/St": 1}, 2: {"/S": "/D", "/St": 1},
            4: {"/S": "/D", "/St": 2}, 5: {"/S": "/D", "/St": 3}}

    @pytest.mark.parametrize("rotated,turned,first", [
        (0, 0, (0, 0, 200, 792)), (0, 180, (412, 0, 612, 792)),
        (90, 0, (0, 0, 612, 258.824)), (0, 270, (0, 533.176, 612, 792)),
        (90, 270, (0, 0, 200, 792))])
    def test_however_the_page_lies(self, tmp_path, rotated, turned, first):
        path = str(tmp_path / "in.pdf")
        pdfs.printed(path, b"BT ET", b"BT ET", more=b"/Rotate %d" % rotated)
        document = pdfobjects.Document(path)
        pdfpages.split(document, {2: pdfpages.Cut(200 / 612, turned)})
        dest = str(tmp_path / "out.pdf")
        document.write(dest)
        made = pdfobjects.Document(dest).pages
        assert len(made) == 3 and made[1].crop == pytest.approx(first, abs=0.01)
        assert [page.turned for page in made] == [rotated] * 3

    def test_pages_in_branches_are_counted_in_each(self, tmp_path):
        path = tmp_path / "in.pdf"
        path.write_bytes(pdfobjects.file_of([
            b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences "
            b"<< /Direction /R2L >> >>",
            b"<< /Type /Pages /Count 2 /Kids [3 0 R 5 0 R] "
            b"/MediaBox [0 0 200 100] >>",
            b"<< /Type /Pages /Parent 2 0 R /Count 1 /Kids [4 0 R] >>",
            b"<< /Type /Page /Parent 3 0 R >>",
            b"<< /Type /Page /Parent 2 0 R >>"]))
        document = pdfobjects.Document(str(path))
        pdfpages.split(document, {1: pdfpages.Cut(0.5), 2: pdfpages.Cut(0.4)})
        assert document.resolved("2 0 R")["/Count"] == 4
        assert document.resolved("3 0 R")["/Count"] == 2
        # Read from right to left.
        assert [page.crop[0] for page in document.pages] == [100, 0, 80, 0]
