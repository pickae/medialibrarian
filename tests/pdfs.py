"""Small PDFs written by hand, for the tests of what reads and changes them."""

from __future__ import annotations

import zlib

from medialib.lib import pdfobjects


def stream(data: bytes, entries: bytes = b"", packed: bool = True) -> bytes:
    if not packed:
        return b"<< %s /Length %d >>\nstream\n%s\nendstream" % (
            entries, len(data), data)
    data = zlib.compress(data)
    return (b"<< %s /Filter /FlateDecode /Length %d >>\nstream\n%s\nendstream"
            % (entries, len(data), data))


def printed(path: str, *pages: bytes, more: bytes = b"") -> None:
    """A PDF of letter-sized pages, each of these PDF operators, with the font
    /F; ``more`` goes into each page's entries."""
    count = len(pages)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count %d /MediaBox [0 0 612 792] /Resources << /Font "
        b"<< /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> "
        b"/Kids [%s] >>" % (count, b" ".join(
            b"%d 0 R" % (3 + 2 * at) for at in range(count)))]
    for at, content in enumerate(pages):
        objects += [b"<< /Type /Page /Parent 2 0 R /Contents %d 0 R %s >>"
                    % (4 + 2 * at, more), stream(content)]
    _write(path, objects)


def scanned(path: str, pixels: bytes, width: int, height: int, dpi: int,
            bits: int = 8, kind: bytes = b"/ColorSpace /DeviceGray",
            packed: bool = True) -> None:
    """A PDF of one page that is nothing but a picture, in greys or of another
    ``kind``."""
    wide, high = width * 72 / dpi, height * 72 / dpi
    _write(path, [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %f %f] /Resources "
        b"<< /XObject << /I 5 0 R >> >> /Contents 4 0 R >>" % (wide, high),
        stream(b"q %f 0 0 %f 0 0 cm /I Do Q" % (wide, high)),
        stream(pixels, b"/Type /XObject /Subtype /Image /Width %d /Height %d "
               b"%s /BitsPerComponent %d" % (width, height, kind, bits),
               packed)])


def pointed(path: str) -> None:
    """A tagged PDF of six pages, "Page 1" to "Page 6", that is pointed at from
    all over: bookmarks, links, named places and tags, a form and an order of
    reading. Page 5 shows only its middle."""
    pages = b" ".join(b"%d 0 R" % (10 + at) for at in range(6))

    def bookmark(title: bytes, parent: int, rest: bytes) -> bytes:
        return b"<< /Title (%s) /Parent %d 0 R %s >>" % (title, parent, rest)

    def element(kind: bytes, above: int, rest: bytes) -> bytes:
        return b"<< /Type /StructElem /S /%s /P %d 0 R %s >>" % (kind, above, rest)

    notes = {0: b"/Annots [31 0 R 32 0 R 33 0 R 34 0 R]",
             1: b"/Annots [36 0 R] /B [38 0 R]",
             3: b"/Annots [35 0 R] /B [39 0 R]", 4: b"/CropBox [200 300 400 400]"}
    held = {
        1: b"<< /Type /Catalog /Pages 2 0 R /Outlines 20 0 R /MarkInfo "
           b"<< /Marked true >> /StructTreeRoot 40 0 R /OpenAction [13 0 R /Fit] "
           b"/Names << /Dests << /Kids [30 0 R] >> >> /Dests << /old [13 0 R /Fit] "
           b"/kept [14 0 R /Fit] >> /AcroForm << /Fields [35 0 R 36 0 R] >> "
           b"/Threads [37 0 R] /PageLabels << /Nums [0 << /S /r >> 2 << /S /D >>] "
           b">> >>",
        2: b"<< /Type /Pages /Count 6 /MediaBox [0 0 612 792] /Resources << /Font "
           b"<< /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> "
           b"/Kids [%s] >>" % pages,
        # Page 4 is bookmarked in each way there is.
        20: b"<< /Type /Outlines /First 21 0 R /Last 24 0 R /Count 6 >>",
        21: bookmark(b"First", 20, b"/Dest [10 0 R /Fit] /Next 22 0 R"),
        22: bookmark(b"Fourth", 20, b"/A << /S /GoTo /D (four) >> /Prev 21 0 R "
                     b"/Next 23 0 R /SE 44 0 R"),
        23: bookmark(b"Over others", 20, b"/Dest [13 0 R /Fit] /Prev 22 0 R /Next "
                     b"24 0 R /First 25 0 R /Last 26 0 R /Count 2"),
        24: bookmark(b"Heading", 20, b"/Prev 23 0 R /First 27 0 R /Last 27 0 R "
                     b"/Count -1"),
        25: bookmark(b"Fourth inside", 23, b"/Dest /old /Next 26 0 R"),
        26: bookmark(b"Fifth", 23, b"/Dest (five) /Prev 25 0 R"),
        27: bookmark(b"Fourth alone", 24, b"/Dest [3 /Fit]"),
        30: b"<< /Limits [(five) (four)] /Names [(five) [14 0 R /Fit] (four) "
            b"<< /D [13 0 R /Fit] >>] >>",
        31: b"<< /Type /Annot /Subtype /Link /Rect [0 0 9 9] /StructParent 7 "
            b"/A << /S /GoTo /D [13 0 R /Fit] >> >>",
        32: b"<< /Type /Annot /Subtype /Link /Rect [9 0 18 9] /Dest [5 /Fit] >>",
        33: b"<< /Type /Annot /Subtype /Link /Rect [18 0 27 9] "
            b"/A << /S /URI /URI (https://example.org) >> >>",
        34: b"<< /Type /Annot /Subtype /Link /Rect [27 0 36 9] /Dest (five) >>",
        35: b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (gone) /P 13 0 R "
            b"/Rect [0 0 9 9] >>",
        36: b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (stays) /P 11 0 R "
            b"/Rect [0 0 9 9] >>",
        37: b"<< /Type /Thread /F 38 0 R >>",
        38: b"<< /Type /Bead /T 37 0 R /N 39 0 R /V 39 0 R /P 11 0 R /R [0 0 9 9] >>",
        39: b"<< /Type /Bead /T 37 0 R /N 38 0 R /V 38 0 R /P 13 0 R /R [0 0 9 9] >>",
        # A paragraph on each page, one that runs over from page 4 to page 5,
        # and a link.
        40: b"<< /Type /StructTreeRoot /K 41 0 R /ParentTree 48 0 R "
            b"/IDTree << /Names [(p1) 42 0 R (p4) 44 0 R] >> >>",
        41: element(b"Document", 40, b"/K [42 0 R 43 0 R 44 0 R 45 0 R 46 0 R 47 0 R]"),
        42: element(b"P", 41, b"/Pg 10 0 R /K 0 /ID (p1)"),
        43: element(b"P", 41, b"/Pg 11 0 R /K 0"),
        44: element(b"P", 41, b"/Pg 13 0 R /K 0 /ID (p4)"),
        45: element(b"P", 41, b"/Pg 13 0 R /K [1 << /Type /MCR /Pg 14 0 R "
                    b"/MCID 0 >>]"),
        46: element(b"P", 41, b"/Pg 15 0 R /K 0"),
        47: element(b"Link", 41, b"/Pg 10 0 R /K [1 << /Type /OBJR /Obj 31 0 R >>]"),
        48: b"<< /Nums [0 [42 0 R 47 0 R] 1 [43 0 R] 3 [44 0 R 45 0 R] 4 [45 0 R] "
            b"5 [46 0 R] 7 47 0 R] >>",
    }
    for at in range(6):
        held[10 + at] = (b"<< /Type /Page /Parent 2 0 R /Contents %d 0 R "
                         b"/StructParents %d %s >>" % (50 + at, at, notes.get(at, b"")))
        held[50 + at] = stream(b"/P << /MCID 0 >> BDC BT /F 24 Tf 250 350 Td "
                               b"(Page %d) Tj ET EMC" % (at + 1))
    _write(path, [held.get(number, b"null") for number in range(1, 56)])


def _write(path: str, objects: list[bytes]) -> None:
    with open(path, "wb") as handle:
        handle.write(pdfobjects.file_of(objects))
