"""An invisible text layer put over the pages of a PDF, so that a scan can be
searched, selected and copied from.

The text is added to each page's own, set so that it draws nothing. What the
page shows is carried over as it is: no picture is decoded or compressed again,
and a page without a reading is not touched.

Each word is set at the place it is printed, stretched to the width it is
printed at, so selecting it on the screen highlights the word in the scan.

A line may be given a tag (:class:`Tagged`), by which a screen reader knows a
heading from a paragraph; the scan under it is then marked as decoration.
"""

from __future__ import annotations

import struct
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from medialib.lib import pdfobjects

__all__ = ["Box", "Line", "Page", "Tagged", "Word", "lay"]


class Box(NamedTuple):
    """A rectangle on a page's picture, in pixels from its top left."""

    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top


class Word(NamedTuple):
    text: str
    box: Box


class Line(NamedTuple):
    """A printed line: its place, and its words in reading order."""

    box: Box
    words: Sequence[Word]


class Page(NamedTuple):
    """A page as its picture was read: the picture's size in pixels and
    resolution, and its lines in reading order."""

    width: int
    height: int
    dpi: float
    lines: Sequence[Line]


# The font's proportions, in thousandths of its size: every character is half
# as wide as the font is tall, and a fifth of it hangs below the line it
# stands on. A line set at its own height is highlighted at exactly that
# height.
_ADVANCE = 500
_DESCENT = 200
_ASCENT = 1000 - _DESCENT


class Tagged(NamedTuple):
    """What a page's lines are in the document's structure: the content each
    stands for as (tag, number on the page), by the line's place in
    :attr:`Page.lines` - a line left out is decoration, like a running head -
    and the tags of content the text does not hold, such as a picture."""

    lines: Mapping[int, tuple[str, int]]
    others: Sequence[tuple[str, int]] = ()


# The layer's font among a page's own.
_FONT = "/MedialibGlyphLess"


def lay(document: pdfobjects.Document, pages: Mapping[int, Page],
        tagged: Mapping[int, Tagged] | None = None) -> None:
    """Put the text of ``pages``, by page number from 1, over those of
    ``document``, read as the pages are shown."""
    codes: dict[str, int] = {" ": 1}
    contents = {}
    for number, page in sorted(pages.items()):
        contents[number] = _content(page, document.pages[number - 1], codes,
                                    (tagged or {}).get(number))
    font = _font(document, codes)
    for number, content in contents.items():
        sheet = document.pages[number - 1]
        held = document.page_values(sheet)
        fonts = dict(document.resolved(held.get("/Resources")) or {})
        fonts["/Font"] = {**(document.resolved(fonts.get("/Font")) or {}),
                          _FONT: font}
        shown = document.resolved(held.get("/Contents"))
        before = shown if isinstance(shown, list) else [
            held["/Contents"]] if held.get("/Contents") else []
        marked = number in (tagged or {})
        document.update(sheet.ref, {
            "/Resources": fonts,
            "/Contents": [
                document.add_stream(b"/Artifact BMC q\n" if marked else b"q\n"),
                *before,
                document.add_stream((b"\nQ EMC\n" if marked else b"\nQ\n")
                                    + content)]})


def _content(page: Page, sheet: pdfobjects.Page, codes: dict[str, int],
             tagged: Tagged | None) -> bytes:
    """The page's text in PDF operators, its characters numbered into
    ``codes`` as they are met."""
    scale = 72 / page.dpi
    out = ["q %.5f %.5f %.5f %.5f %.3f %.3f cm 3 Tr" % sheet.matrix()]
    for at, line in enumerate(page.lines):
        size = line.box.height * scale
        if size <= 0:
            continue
        base = (page.height - line.box.bottom) * scale + size * _DESCENT / 1000
        words = []
        for word in line.words:
            text = "".join(c for c in word.text if c.isprintable())
            if not text or word.box.width <= 0:
                continue
            natural = len(text) * size * _ADVANCE / 1000
            # The space after a word is what a viewer copies between two.
            words.append("%.2f Tz 1 0 0 1 %.2f %.2f Tm <%s> Tj" % (
                100 * word.box.width * scale / natural,
                word.box.left * scale, base,
                "".join("%04x" % codes.setdefault(c, len(codes) + 1)
                        for c in text + " ")))
        if tagged:
            tag = tagged.lines.get(at)
            out.append("/%s << /MCID %d >> BDC" % tag if tag else "/Artifact BMC")
        out += ["BT %s %.2f Tf" % (_FONT, size), *words, "ET"]
        if tagged:
            out.append("EMC")
    for other in tagged.others if tagged else ():
        # A mark to hang the picture's description on: an empty outline.
        out.append("/%s << /MCID %d >> BDC 0 0 m n EMC" % other)
    out.append("Q")
    return "\n".join(out).encode("ascii")


def _font(document: pdfobjects.Document, codes: Mapping[str, int]) -> str:
    """The font's reference: one blank glyph that stands for every character,
    and the table saying which character each code is."""
    rows = ["<%04x> <%s>" % (code, char.encode("utf-16-be").hex())
            for char, code in codes.items()]
    # At most a hundred rows a section.
    sections = "\n".join(
        "%d beginbfchar\n%s\nendbfchar" % (len(some), "\n".join(some))
        for some in (rows[at:at + 100] for at in range(0, len(rows), 100)))
    to_unicode = (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<0000> <ffff>\nendcodespacerange\n"
        "%s\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend"
        % sections)
    program = _blank_truetype()
    descriptor = document.add({
        "/Type": "/FontDescriptor", "/FontName": "/GlyphLess", "/Flags": 5,
        "/FontBBox": [0, -_DESCENT, _ADVANCE, _ASCENT], "/ItalicAngle": 0,
        "/Ascent": _ASCENT, "/Descent": -_DESCENT, "/CapHeight": _ASCENT,
        "/StemV": 80,
        "/FontFile2": document.add_stream(program, {"/Length1": len(program)})})
    below = document.add({
        "/Type": "/Font", "/Subtype": "/CIDFontType2", "/BaseFont": "/GlyphLess",
        "/CIDSystemInfo": {"/Registry": pdfobjects.text("Adobe"),
                           "/Ordering": pdfobjects.text("Identity"),
                           "/Supplement": 0},
        "/FontDescriptor": descriptor, "/DW": _ADVANCE,
        "/CIDToGIDMap": document.add_stream(b"\0\0" + b"\0\1" * len(codes))})
    return document.add({
        "/Type": "/Font", "/Subtype": "/Type0", "/BaseFont": "/GlyphLess",
        "/Encoding": "/Identity-H", "/DescendantFonts": [below],
        "/ToUnicode": document.add_stream(to_unicode.encode("ascii"))})


def _blank_truetype() -> bytes:
    """A TrueType font of two glyphs that both draw nothing. A font that is
    not embedded is one a viewer may go looking for, or complain about."""
    box = (0, -_DESCENT, _ADVANCE, _ASCENT)
    name = "GlyphLess".encode("utf-16-be")
    tables = {
        b"cmap": struct.pack(">HHHHL", 0, 1, 3, 1, 12)
        + struct.pack(">12H", 4, 24, 0, 2, 2, 0, 0, 0xFFFF, 0, 0xFFFF, 1, 0),
        b"glyf": b"\0\0\0\0",
        b"head": struct.pack(">LLLLHHqqhhhhHHhhh", 0x00010000, 0x00010000, 0,
                             0x5F0F3CF5, 0, 1000, 0, 0, *box, 0, 8, 2, 0, 0),
        b"hhea": struct.pack(">LhhhHhhhhhhhhhhhH", 0x00010000, _ASCENT,
                             -_DESCENT, 0, _ADVANCE, 0, 0, _ADVANCE, 1, 0, 0,
                             0, 0, 0, 0, 0, 2),
        b"hmtx": struct.pack(">HhHh", _ADVANCE, 0, _ADVANCE, 0),
        b"loca": struct.pack(">HHH", 0, 0, 0),
        b"maxp": struct.pack(">LHHHHHHHHHHHHHH", 0x00010000, 2, 0, 0, 0, 0, 1,
                             0, 0, 0, 0, 0, 0, 0, 0),
        b"name": struct.pack(">HHH", 0, 1, 18)
        + struct.pack(">HHHHHH", 3, 1, 0x409, 6, len(name), 0) + name,
        b"post": struct.pack(">LLhhLLLLL", 0x00030000, 0, 0, 0, 1, 0, 0, 0, 0),
    }

    def total(data: bytes) -> int:
        padded = data + b"\0" * (-len(data) % 4)
        return sum(struct.unpack(">%dL" % (len(padded) // 4), padded)) & 0xFFFFFFFF

    def assembled() -> bytes:
        # 128 is the largest power of two the nine tables hold, times 16.
        directory = struct.pack(">LHHHH", 0x00010000, len(tables), 128, 3,
                                16 * len(tables) - 128)
        at, body = len(directory) + 16 * len(tables), b""
        for tag, data in sorted(tables.items()):
            directory += tag + struct.pack(">LLL", total(data), at + len(body),
                                           len(data))
            body += data + b"\0" * (-len(data) % 4)
        return directory + body

    whole = (0xB1B0AFBA - total(assembled())) & 0xFFFFFFFF
    font = assembled()
    head = font.index(b"\x5f\x0f\x3c\xf5")
    return font[:head - 4] + struct.pack(">L", whole) + font[head:]
