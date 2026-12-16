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


def _write(path: str, objects: list[bytes]) -> None:
    with open(path, "wb") as handle:
        handle.write(pdfobjects.file_of(objects))
