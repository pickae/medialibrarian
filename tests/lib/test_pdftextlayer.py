"""The invisible text layer of a scanned PDF - medialib.lib.pdftextlayer."""

from __future__ import annotations

import base64
import re

import pytest

from medialib.lib import pdfobjects, pdftextlayer
from medialib.lib.pdftextlayer import Box, Line, Page, Tagged, Word


class _Document:
    """A document of one page that keeps what is put into it."""

    def __init__(self, turned: int = 0, held: dict | None = None):
        self.pages = [pdfobjects.Page("3 0 R", (0, 0, 144, 216), turned)]
        self.held = held or {}
        self.streams: list[bytes] = []
        self.values: list[dict] = []
        self.updated: dict = {}

    def resolved(self, value):
        return value

    def page_values(self, _page):
        return self.held

    def add(self, value=None):
        self.values.append(value)
        return "v%d" % len(self.values)

    def add_stream(self, data, entries=None):
        self.streams.append(data)
        return "s%d" % len(self.streams)

    def update(self, _ref, entries):
        self.updated |= entries

    enclose = pdfobjects.Document.enclose


def _page(*texts: str) -> Page:
    return Page(600, 900, 300, [
        Line(Box(60, 100 * at, 540, 100 * at + 50),
             [Word(text, Box(60, 100 * at, 160, 100 * at + 50))])
        for at, text in enumerate(texts, 1)])


def _laid(page: Page, tagged: Tagged | None = None, **document) -> _Document:
    it = _Document(**document)
    pdftextlayer.lay(it, {1: page}, {1: tagged} if tagged else None)
    return it


@pytest.mark.pure
class TestLay:
    def test_a_word_is_unseen_at_its_place_and_width(self):
        content = _laid(_page("tide")).streams[-1].decode()
        # 300 dpi: the line is 12 points high, the word 24 wide - as four
        # letters half as wide as they are high are - and the page 216 high.
        assert "3 Tr\nBT /MedialibGlyphLess 12.00 Tf\n" \
            "100.00 Tz 1 0 0 1 14.40 182.40 Tm" in content

    def test_what_the_page_shows_and_uses_is_kept(self):
        it = _laid(_page("tide"), held={
            "/Contents": "9 0 R", "/Resources": {"/Font": {"/F": "8 0 R"}}})
        assert it.updated["/Contents"][1:-1] == ["9 0 R"]
        assert it.updated["/Resources"]["/Font"]["/F"] == "8 0 R"

    def test_every_character_can_be_read_back(self):
        text = "Größe日𝔸"
        streams = [data.decode("latin-1") for data in _laid(_page(text)).streams]
        table = dict(re.findall(r"<(\w{4})> <(\w+)>", next(
            data for data in streams if "beginbfchar" in data)))
        codes = re.search(r"<(\w+)> Tj", streams[-1])[1]
        assert "".join(
            bytes.fromhex(table[codes[at:at + 4]]).decode("utf-16-be")
            for at in range(0, len(codes), 4)) == text + " "

    def test_more_than_a_hundred_characters_are_listed_in_sections(self):
        text = "".join(map(chr, range(0x4E00, 0x4E00 + 150)))
        table = next(data for data in _laid(_page(text)).streams
                     if b"beginbfchar" in data)
        assert re.findall(rb"(\d+) beginbfchar", table) == [b"100", b"51"]

    def test_a_tagged_line_is_marked_and_the_rest_is_decoration(self):
        it = _laid(_page("Tides", "12"), Tagged({0: ("H1", 0)}, [("Figure", 1)]))
        marks = re.findall(r"^/.*(?:BMC|BDC)", it.streams[-1].decode(), re.M)
        assert marks == ["/H1 << /MCID 0 >> BDC", "/Artifact BMC",
                         "/Figure << /MCID 1 >> BDC"]
        assert it.streams[-2].startswith(b"/Artifact BMC")


@pytest.mark.pure
class TestPage:
    """Places on a page as it is shown, in the page's own coordinates."""

    @pytest.mark.parametrize("turned,place", [
        (0, [60, 80, 80, 110]), (90, [500, 70, 530, 90]),
        (180, [520, 710, 540, 740]), (270, [70, 730, 100, 750])])
    def test_however_it_is_turned(self, turned, place):
        page = pdfobjects.Page("1 0 R", (50, 60, 550, 760), turned)
        assert page.placed(10, 20, 30, 50) == place


@pytest.mark.pure
def test_a_stream_is_handed_over_as_it_is():
    document = object.__new__(pdfobjects.Document)
    document._objects, document._changed, document._last = {}, set(), 4
    ref = document.add_stream(b"\x00tide", {"/N": 1})
    assert ref == "5 0 R" and document.resolved(ref) == {"/N": 1}
    held = document._objects[ref]["stream"]["data"]
    assert base64.b64decode(held) == b"\x00tide"
