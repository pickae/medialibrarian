"""Page images - a scanner's JPEGs, PNGs and TIFFs - as the pages of a PDF.

:func:`write` puts each image on a page of its own size, with no pixel changed:
a JPEG goes in as the file it is, anything else unpacked by ImageMagick and
packed losslessly. A TIFF of several pages gives as many, and a page its camera
or scanner marked as lying on its side is stood up.

A page is as large as its resolution says. Where the image names none, or one
no sheet of paper has (the 72 dpi many programs write for want of a better),
its longer side is taken for an A4 sheet's.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import zlib
from collections.abc import Sequence
from typing import NamedTuple

from medialib.lib import (
    imagecodecs,
    imagemagick,
    llmclient,
    pdfobjects,
    pdfpictures,
    runcontext,
    runlog,
    toolcapture,
)

__all__ = ["ImageError", "write"]

# The longer side of a sheet, in inches: what is believed, and what is taken
# where the image says nothing that is.
_SHEETS = (3.0, 50.0)
_A4 = 11.69

_PER_INCH = {"PixelsPerInch": 1.0, "PixelsPerCentimeter": 2.54}
_UPRIGHT = ("Undefined", "TopLeft", "")
_PNM = re.compile(rb"P([456])\s+(\d+)\s+(\d+)\s+(?:255\s)?")


class ImageError(Exception):
    """A page image could not be read; the message says which."""


class _Sheet(NamedTuple):
    """One page's picture as the PDF stores it, and the page's resolution."""

    width: int
    height: int
    dpi: float
    entries: bytes
    data: bytes


def write(images: Sequence[str], dest: str, folder: str) -> int:
    """Write the ``images``, in their order, to ``dest`` as a PDF, with scratch
    files in ``folder``; how many pages it has. ImageError where one of them
    cannot be read: a document with a page missing is not that document."""
    sheets = [sheet for some in llmclient.at_once(
                  images, lambda path: _sheets(path, folder),
                  runlog.jobs_per_core(2))
              for sheet in some]
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Count %d /Kids [%s] >>" % (
                   len(sheets), b" ".join(b"%d 0 R" % (3 + 3 * at)
                                          for at in range(len(sheets))))]
    for at, sheet in enumerate(sheets):
        wide, high = (side * 72 / sheet.dpi for side in (sheet.width, sheet.height))
        drawn = b"q %.3f 0 0 %.3f 0 0 cm /I Do Q" % (wide, high)
        objects += [
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.3f %.3f] "
            b"/Resources << /XObject << /I %d 0 R >> >> /Contents %d 0 R >>"
            % (wide, high, 5 + 3 * at, 4 + 3 * at),
            _stream(b"", drawn),
            _stream(b"/Type /XObject /Subtype /Image /Width %d /Height %d %s "
                    % (sheet.width, sheet.height, sheet.entries), sheet.data)]
    with open(dest, "wb") as handle:
        handle.write(pdfobjects.file_of(objects))
    return len(sheets)


def _stream(entries: bytes, data: bytes) -> bytes:
    return b"<< %s/Length %d >>\nstream\n%s\nendstream" % (entries, len(data), data)


def _sheets(path: str, folder: str) -> list[_Sheet]:
    """The pages an image file holds."""
    if runcontext.interrupted():
        raise llmclient.RunInterruptedError("the run was interrupted")
    operand = imagecodecs.coder_prefixed(path)
    told = _made(imagemagick.identify_argv(
        ["-quiet", "-format", "%m|%w|%h|%x|%y|%U|%[orientation]|%[colorspace]\n",
         operand]))
    frames = [line.split("|") for line in
              told.decode("utf-8", "replace").splitlines() if line.count("|") == 7]
    if not frames:
        raise ImageError("%s is no picture that can be read" % os.path.basename(path))
    if (len(frames) == 1 and frames[0][0] == "JPEG" and frames[0][6] in _UPRIGHT
            and frames[0][7] in ("sRGB", "Gray")):
        with open(path, "rb") as handle:
            data = handle.read()
        try:
            width, height, channels = pdfpictures.jpeg_size(data)
        except ValueError as error:
            raise ImageError("%s is damaged" % os.path.basename(path)) from error
        return [_Sheet(width, height, _dpi(frames[0]),
                       b"/ColorSpace /Device%s /BitsPerComponent 8 "
                       b"/Filter /DCTDecode " % (b"Gray" if channels == 1 else b"RGB"),
                       data)]
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        _made(imagemagick.convert_argv(
            ["-quiet", operand, "-auto-orient", "-background", "white",
             "-alpha", "remove", "-alpha", "off", "-colorspace", "sRGB",
             "-depth", "8", "+adjoin", os.path.join(scratch, "%06d.pnm")]))
        pages = [_unpacked(os.path.join(scratch, name), _dpi(frame))
                 for name, frame in zip(sorted(os.listdir(scratch)), frames,
                                        strict=False)]
    if len(pages) != len(frames):
        raise ImageError("%s could not be read whole" % os.path.basename(path))
    return pages


def _dpi(frame: list[str]) -> float:
    """The resolution an image's page is believed to have."""
    longer = max(int(frame[1]), int(frame[2]))
    try:
        dpi = max(float(re.sub(r"[^\d.]", "", side) or 0) for side in frame[3:5])
    except ValueError:
        dpi = 0.0
    dpi *= _PER_INCH.get(frame[5], 0.0)
    if dpi == 72 or not dpi or not _SHEETS[0] <= longer / dpi <= _SHEETS[1]:
        return longer / _A4
    return dpi


def _unpacked(path: str, dpi: float) -> _Sheet:
    """A page as ImageMagick unpacked it: in black and white, grey or colour,
    whichever its pixels are."""
    with open(path, "rb") as handle:
        data = handle.read()
    header = _PNM.match(data)
    if header is None:
        raise ImageError("%s could not be unpacked" % os.path.basename(path))
    kind, pixels = header[1], data[header.end():]
    if kind == b"4":
        # A bitmap's 1 is black, a PDF's is white.
        pixels = pixels.translate(bytes(255 - value for value in range(256)))
    return _Sheet(int(header[2]), int(header[3]), dpi,
                  b"/ColorSpace /Device%s /BitsPerComponent %d /Filter /FlateDecode "
                  % (b"RGB" if kind == b"6" else b"Gray", 1 if kind == b"4" else 8),
                  zlib.compress(pixels, 6))


def _made(argv: list[str]) -> bytes:
    done = toolcapture.watched(argv, announce=False, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE)
    if done.returncode != 0:
        raise ImageError("%s could not read %s" % (
            os.path.basename(argv[0]),
            next((os.path.basename(word) for word in argv[1:]
                  if os.sep in word), "an image")))
    return done.stdout or b""
