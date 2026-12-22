"""The pictures in a PDF of scans, stored in less space.

:func:`shrink` works on any PDF, in one of :data:`WAYS`:

- ``lossless``: every picture keeps each of its pixels. One in black and white
  is coded with JBIG2, which takes a fraction of what fax coding does, and a
  JPEG is packed again without being decoded (``jpegtran``).
- ``jpeg2000``: as ``lossless``, with the pictures in colour or grey coded
  again in JPEG 2000 at a quality that looks the same at reading size.
- ``layers``: as ``lossless``, with each page-sized picture in colour or grey
  split up: the print as a sharp JBIG2 stencil, over the paper and the photos
  at a third of the resolution. The smallest by far, at the cost of the
  photos' detail.

JBIG2's way of storing like shapes once is never used: it can put one figure
in the place of another that looks like it.

A picture is replaced only where that saves space, and only where the new one
was checked: the same pixels for ``lossless``, near ones for ``jpeg2000``. What a tool that is not
installed would have done is left out.

With a ``max_height``, a picture finer than a page of that many pixels in
height would be is scaled down to it first, and is then replaced whatever its
size. None is ever scaled up.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import zlib
from collections.abc import Callable
from typing import NamedTuple

from medialib.lib import (
    imagemagick,
    llmclient,
    pdfobjects,
    pdfprobe,
    runcontext,
    runlog,
    toolcapture,
    tooldeps,
)

__all__ = ["WAYS", "jpeg_size", "shrink", "shrink_pictures"]

WAYS = ("keep", "lossless", "jpeg2000", "layers")

# A picture is not worth replacing for less than this share of its size.
_WORTH = 0.97
# The likeness to the original that a JPEG 2000 picture is coded at, in dB, and
# what is tried where that does not look the same: white paper with little on
# it comes out grey.
_LIKENESS = ("33", "37", "41", "45")
# How far its pixels may be from the original's on average, of 255, how much
# lighter or darker any part of it may be, how large a part is, and which
# pixels are looked at.
_UNLIKE = 12
_SHIFTED = 1.5
_PART = 256
_EVERY = 101
# The least side of a picture that is taken for a page, in pixels: what it is
# split up for is its print.
_PAGE_SIDE = 1000

# How much darker than the paper around it print is, the least light the paper
# it stands on, of the page's own (a photo's dark parts are not print), and the
# share of the resolution the paper and the ink's colour
# are kept at.
_DARKER = "12%"
_LIGHT = 0.9
_GROUND = "33.3%"
_INK = "12.5%"

_JPEG = "/DCTDecode"
# The codings that lose detail, and the quality of the JPEG that a picture in
# one of them becomes when it is scaled down.
_LOSSY = (_JPEG, "/JPXDecode")
_SCALED_QUALITY = "90"
_PNM = re.compile(rb"P([456])\s+(\d+)\s+(\d+)\s+(?:255\s)?")


class _Where(NamedTuple):
    """A picture as poppler counts them: its page, and its place among that
    page's."""

    page: int
    place: int


class _Drawn(NamedTuple):
    """A picture's use on a page: the page, and the resolution across and down
    that it is drawn at there, in whole dpi as poppler tells it."""

    page: int
    across: float
    down: float


class _Picture(NamedTuple):
    """A picture in the PDF: its object, its entries and its stored size."""

    ref: str
    entries: dict
    size: int

    @property
    def filters(self) -> list:
        held = self.entries.get("/Filter") or []
        return held if isinstance(held, list) else [held]


class _Coded(NamedTuple):
    """What a picture is replaced with."""

    data: bytes
    entries: dict


def shrink(src: str, dest: str, way: str = "lossless",
           log: Callable[[str], None] = runlog.log, *,
           max_height: int = 0) -> bool:
    """Write ``src`` to ``dest`` with its pictures in less space, and none
    finer than ``max_height`` allows. False, and nothing at ``dest``, where
    there is nothing to be gained or it fails."""
    try:
        document = pdfobjects.Document(src)
        shrink_pictures(document, way, os.path.dirname(dest) or ".", max_height)
        if not document.changed:
            return False
        document.write(dest)
    except pdfobjects.PdfError as error:
        log("  %s: %s" % (os.path.basename(src), error))
        return False
    return True


def shrink_pictures(document: pdfobjects.Document, way: str,
                    folder: str, max_height: int = 0) -> int:
    """Put the pictures of ``document`` in less space, with scratch files in
    ``folder``: how many bytes that saves. With a ``max_height``, those finer
    than a page of that many pixels in height are scaled down to it."""
    way = way if way in WAYS else "keep"
    if way == "keep" and not max_height:
        return 0
    pictures = [picture for ref, entries in document.streams()
                if entries.get("/Subtype") == "/Image"
                and (picture := _picture(document, ref, entries))]

    where, drawn = _listed(document.path)
    pictures = [picture for picture in pictures if picture.ref in where]
    sizes = {picture.ref: size for picture in pictures
             if (size := _limited(document, picture, drawn.get(picture.ref, []),
                                  max_height))} if max_height else {}
    if way == "keep":
        pictures = [picture for picture in pictures if picture.ref in sizes]

    def one(picture: _Picture) -> tuple[_Coded | None, list[_Coded]]:
        if runcontext.interrupted():
            return None, []
        with tempfile.TemporaryDirectory(dir=folder) as scratch:
            try:
                return _coded(document, picture, where[picture.ref], way, scratch,
                              sizes.get(picture.ref))
            except (OSError, subprocess.SubprocessError, ValueError):
                return None, []

    saved = 0
    unscaled = 0
    for picture, (coded, parts) in zip(pictures, llmclient.at_once(
            pictures, one, runlog.jobs_per_core()), strict=True):
        if coded is None:
            unscaled += picture.ref in sizes
            continue
        entries = dict(coded.entries)
        if parts:
            ground, ink, stencil = parts
            entries["/Resources"] = {"/XObject": {
                "/Ground": document.add_stream(ground.data, ground.entries),
                "/Ink": document.add_stream(ink.data, {
                    **ink.entries, "/Mask": document.add_stream(
                        stencil.data, stencil.entries)})}}
        document.add_stream(coded.data, entries, picture.ref)
        saved += picture.size - len(coded.data) - sum(
            len(part.data) for part in parts)
    if unscaled and not runcontext.interrupted():
        runlog.log("  %s: %d picture(s) could not be scaled down and stay as "
                   "they are" % (os.path.basename(document.path), unscaled))
    return saved


def _limited(document: pdfobjects.Document, picture: _Picture,
             uses: list[_Drawn], max_height: int) -> tuple[int, int] | None:
    """The width and height that bring the picture down to the resolution of a
    page ``max_height`` pixels high, None where it is no finer. Drawn more than
    once, it keeps what its largest use needs."""
    mask = document.resolved(picture.entries.get("/SMask"))
    if isinstance(mask, dict) and "/Matte" in mask:
        # Such a mask has to have the picture's very size.
        return None
    width, height = (picture.entries.get(name) for name in ("/Width", "/Height"))
    if not uses or not isinstance(width, int) or not isinstance(height, int) \
            or min(width, height) <= 0:
        return None
    sides = (width, height)
    shares = [0.0, 0.0]
    for use in uses:
        if not 0 < use.page <= len(document.pages):
            return None
        page = document.pages[use.page - 1]
        left, bottom, right, top = page.crop
        wide, high = right - left, top - bottom
        if page.turned % 180:
            wide, high = high, wide
        cap = pdfprobe.dpi_at_height(max_height, high)
        for at, (side, dpi) in enumerate(zip(sides, use[1:], strict=True)):
            if dpi <= 0:
                return None
            # Poppler rounds. A side as long as one of the page's tells it
            # exactly; any other gets the benefit of the doubt.
            dpi = next((exact for exact in (side * 72 / high, side * 72 / wide)
                        if abs(exact - dpi) < 1), dpi - 0.5)
            shares[at] = max(shares[at], min(1.0, cap / dpi))
    size = tuple(max(1, round(side * share))
                 for side, share in zip(sides, shares, strict=True))
    return (size[0], size[1]) if size != sides else None


def _picture(document: pdfobjects.Document, ref: str,
             entries: dict) -> _Picture | None:
    """The picture, unless it is one to leave alone: one with a part of it
    masked out, or a stencil whose black is not what is painted."""
    flat = {name: document.resolved(value) for name, value in entries.items()}
    size = flat.get("/Length")
    if flat.get("/Mask") or not isinstance(size, int):
        return None
    if flat.get("/ImageMask") and (
            flat.get("/Decode") or "/BlackIs1" in str(flat.get("/DecodeParms"))):
        return None
    return _Picture(ref, flat, size)


def _coded(document: pdfobjects.Document, picture: _Picture, where: _Where,
           way: str, folder: str, size: tuple[int, int] | None = None
           ) -> tuple[_Coded | None, list[_Coded]]:
    """The picture in less space, with the pictures it is made up of where it
    is split; None where there is nothing to gain. With a ``size`` it is
    scaled to that first, and None is a failure."""
    if size:
        return _coded_smaller(document, picture, where, way, folder, size)
    entries, limit = picture.entries, int(picture.size * _WORTH)
    channels = _channels(document, entries)
    black_and_white = channels == 1 and (
        entries.get("/BitsPerComponent") == 1 or bool(entries.get("/ImageMask")))
    if black_and_white and picture.filters == ["/JBIG2Decode"]:
        return None, []
    jpeg = picture.filters == [_JPEG]
    coloured = entries.get("/BitsPerComponent") == 8 and channels in (1, 3)
    if not black_and_white and not jpeg and (way == "lossless" or not coloured):
        return None, []
    pixels = _pixels(document.path, where, folder, channels)
    if not pixels:
        return None, []
    if entries.get("/ImageMask"):
        _negate(pixels)
    if black_and_white:
        coded = _in_black_and_white(entries, pixels, folder)
        return (coded, []) if coded and len(coded.data) < limit \
            and _same(coded, pixels, folder) else (None, [])
    if coloured:
        coded, parts = _coded_again(entries, pixels, way, folder, limit)
        if coded:
            return coded, parts
    if jpeg:
        coded = _packed_again(document, picture, folder)
        if coded and len(coded.data) < limit and _same(coded, pixels, folder):
            return coded, []
    return None, []


def _coded_again(entries: dict, pixels: str, way: str, folder: str,
                 limit: int) -> tuple[_Coded | None, list[_Coded]]:
    """A picture in colour or grey as ``layers`` or ``jpeg2000`` has it; None
    where the way is another, or that takes ``limit`` bytes or more."""
    if way == "layers" and not entries.get("/SMask") \
            and min(entries["/Width"], entries["/Height"]) >= _PAGE_SIDE:
        form, parts = _split(entries, pixels, folder)
        if form and sum(len(part.data) for part in parts) < limit:
            return form, parts
    if way == "jpeg2000":
        for likeness in _LIKENESS:
            coded = _in_jpeg2000(entries, pixels, folder, likeness)
            if not coded or len(coded.data) >= limit:
                break
            if _alike(coded, pixels, folder):
                return coded, []
    return None, []


def _coded_smaller(document: pdfobjects.Document, picture: _Picture,
                   where: _Where, way: str, folder: str, size: tuple[int, int]
                   ) -> tuple[_Coded | None, list[_Coded]]:
    """The picture scaled down to ``size``, coded as ``way`` has it where that
    is smaller than its own kind of coding; None where it cannot be."""
    channels = _channels(document, picture.entries)
    pixels = _pixels(document.path, where, folder, channels)
    if not pixels:
        return None, []
    if picture.entries.get("/ImageMask"):
        _negate(pixels)
    kind = _start(pixels)
    pixels = _scaled(pixels, size, folder)
    entries = _kept(picture.entries, Width=size[0], Height=size[1])
    entries.pop("/SMaskInData", None)
    if not entries.get("/ImageMask"):
        entries["/BitsPerComponent"] = 1 if kind == b"P4" else 8
        if channels != (3 if kind == b"P6" else 1):
            # Poppler wrote a palette's colours, or a printer's, as plain ones.
            entries["/ColorSpace"] = "/DeviceRGB" if kind == b"P6" \
                else "/DeviceGray"
    lossy = any(one in _LOSSY for one in picture.filters)
    plain = _in_jpeg(entries, pixels, folder) if lossy and kind != b"P4" \
        else _in_flate(entries, pixels)
    if plain is None:
        return None, []
    limit = int(len(plain.data) * _WORTH)
    if kind == b"P4":
        coded = _in_black_and_white(entries, pixels, folder)
        return (coded if coded and len(coded.data) < limit
                and _same(coded, pixels, folder) else plain), []
    coded, parts = _coded_again(entries, pixels, way, folder, limit)
    return coded or plain, parts


def _channels(document: pdfobjects.Document, entries: dict) -> int:
    """How many colours a pixel of the picture has, 0 where that is not
    plain."""
    if entries.get("/ImageMask"):
        return 1
    space = entries.get("/ColorSpace")
    if isinstance(space, list) and len(space) == 1:
        space = space[0]
    if isinstance(space, list) and space[:1] == ["/ICCBased"]:
        return (document.resolved(space[1]) or {}).get("/N", 0)
    if isinstance(space, list) and space[:1] == ["/CalGray"]:
        return 1
    return {"/DeviceRGB": 3, "/DeviceGray": 1}.get(space, 0) \
        if isinstance(space, str) else 0


# --- the pixels

def _listed(path: str) -> tuple[dict[str, _Where], dict[str, list[_Drawn]]]:
    """Where poppler counts each picture, and every use of it, by its object's
    reference."""
    found: dict[str, _Where] = {}
    drawn: dict[str, list[_Drawn]] = {}
    first: dict[int, int] = {}
    for line in _told(["pdfimages", "-list", "--", path]).splitlines():
        cells = line.split()
        # page num type width height color comp bpc enc interp object ID ...
        if len(cells) < 12 or not cells[0].isdigit() or not cells[10].isdigit():
            continue
        page, number = int(cells[0]), int(cells[1])
        first.setdefault(page, number)
        ref = "%s %s R" % (cells[10], cells[11])
        found.setdefault(ref, _Where(page, number - first[page]))
        if cells[2] != "smask":
            try:
                across, down = map(float, cells[12:14])
            except ValueError:
                across = down = 0.0
            drawn.setdefault(ref, []).append(_Drawn(page, across, down))
    return found, drawn


def _told(argv: list[str]) -> str:
    done = toolcapture.watched(argv, announce=False, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE)
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else ""


def _pixels(path: str, where: _Where, folder: str, channels: int) -> str:
    """A picture of so many colours decoded, as a PNM file of its own; ""
    where poppler cannot."""
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        page = str(where.page)
        _told(["pdfimages", "-f", page, "-l", page, "--", path,
               os.path.join(scratch, "p")])
        for name in os.listdir(scratch):
            if int(re.sub(r"\D", "", name) or -1) == where.place:
                kept = os.path.join(folder, "%d-%s" % (len(os.listdir(folder)), name))
                os.rename(os.path.join(scratch, name), kept)
                if channels == 1:
                    _in_grey(kept)
                return kept
    return ""


def _scaled(pixels: str, size: tuple[int, int], folder: str) -> str:
    """A PNM file's picture scaled to ``size``, as one of the same kind."""
    out = os.path.join(folder, "scaled" + os.path.splitext(pixels)[1])
    kind = _start(pixels)
    if kind == b"P5":
        out = os.path.join(folder, "scaled.pgm")
    if _made(imagemagick.convert_argv([
            pixels, *(["-colorspace", "Gray", "-depth", "8"] if kind == b"P4" else []),
            "-resize", "%dx%d!" % size,
            *(["-threshold", "50%", "-type", "bilevel"] if kind == b"P4"
              else ["-depth", "8"]), out]), out) is None or _start(out) != kind:
        raise ValueError("the picture could not be scaled")
    return out


def _in_grey(path: str) -> None:
    """Make a PNM file of three like colours, as poppler writes a grey
    picture, one of greys."""
    with open(path, "rb") as handle:
        data = handle.read()
    header = re.match(rb"P6(\s+\d+\s+\d+\s+255\s)", data)
    if header:
        with open(path, "wb") as handle:
            handle.write(b"P5" + header[1] + data[header.end()::3])


def _negate(path: str) -> None:
    """Swap the black and white of a PBM file: poppler writes what a stencil
    paints as white."""
    with open(path, "rb") as handle:
        data = handle.read()
    header = re.match(rb"P4\s+\d+\s+\d+\s", data)
    if not header:
        raise ValueError("no black-and-white picture")
    with open(path, "wb") as handle:
        handle.write(header[0] + data[header.end():].translate(
            bytes(255 - value for value in range(256))))


def _same(coded: _Coded, pixels: str, folder: str) -> bool:
    """Whether the new picture holds the very pixels of the old one."""
    again = _read_back(coded, pixels, folder)
    return bool(again) and _bits(pixels) == _bits(again)


def _alike(coded: _Coded, pixels: str, folder: str) -> bool:
    """Whether the new picture looks like the old one, by a sample of its
    pixels."""
    again = _read_back(coded, pixels, folder)
    if not again:
        return False
    old, new = _bits(pixels), _bits(again)
    if len(old) != len(new) or _start(pixels) != _start(again):
        return False
    wide = int(re.split(rb"\s+", old[:32])[1]) * (
        3 if old.startswith(b"P6") else 1)
    part = _PART * (3 if old.startswith(b"P6") else 1)
    off, count = 0, 0
    parts: dict[tuple[int, int], list[int]] = {}
    for at in range(0, len(old), _EVERY):
        apart = new[at] - old[at]
        off, count = off + abs(apart), count + 1
        held = parts.setdefault((at // wide // _PART, at % wide // part), [0, 0])
        held[0] += apart
        held[1] += 1
    return off <= _UNLIKE * count and all(
        abs(total) <= _SHIFTED * many for total, many in parts.values()
        if many > _PART)


def _read_back(coded: _Coded, pixels: str, folder: str) -> str:
    """The new picture decoded out of a PDF, as a PNM file; "" where poppler
    cannot."""
    path = os.path.join(folder, "alone.pdf")
    entries = "".join(
        "%s %s " % (name, value if isinstance(value, (int, str)) else
                    "[%s]" % " ".join(map(str, value)))
        for name, value in coded.entries.items()
        if name in ("/Filter", "/Width", "/Height", "/BitsPerComponent"))
    # Its colours are read as plain ones: an ICC profile changes no pixel.
    space = {b"P6": "/DeviceRGB"}.get(_start(pixels), "/DeviceGray")
    with open(path, "wb") as handle:
        handle.write(pdfobjects.file_of([
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 72 72] "
            b"/Resources << /XObject << /I 4 0 R >> >> /Contents 5 0 R >>",
            b"<< /Type /XObject /Subtype /Image /ColorSpace %s %s/Length %d >>\n"
            b"stream\n%s\nendstream" % (space.encode(), entries.encode(),
                                       len(coded.data), coded.data),
            b"<< /Length 16 >>\nstream\n72 0 0 72 0 0 cm /I Do\nendstream"]))
    return _pixels(path, _Where(1, 0), folder,
                   3 if _start(pixels) == b"P6" else 1)


def _bits(path: str) -> bytes:
    """A PNM file's pixels, without what fills the rows of a black-and-white
    one up to whole bytes."""
    with open(path, "rb") as handle:
        data = handle.read()
    header = re.match(rb"P4\s+(\d+)\s+\d+\s", data)
    if not header or not int(header[1]) % 8:
        return data
    wide, spare = (int(header[1]) + 7) // 8, 8 - int(header[1]) % 8
    last = bytes(value >> spare << spare for value in range(256))
    rows = bytearray(data[header.end():])
    rows[wide - 1::wide] = rows[wide - 1::wide].translate(last)
    return header[0] + bytes(rows)


def _start(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read(2)


# --- the codings

def _made(argv: list[str], path: str = "") -> bytes | None:
    """What a tool wrote, to ``path`` or to its output; None where it
    failed."""
    done = toolcapture.watched(argv, announce=False, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE)
    if done.returncode != 0:
        return None
    if not path:
        return done.stdout or None
    with open(path, "rb") as handle:
        return handle.read() or None


def _kept(entries: dict, **changed) -> dict:
    """A picture's entries without those of its coding."""
    return {**{name: value for name, value in entries.items() if name not in (
                   "/Filter", "/DecodeParms", "/Length", "/Decode")},
            **{"/" + name: value for name, value in changed.items()}}


def _in_black_and_white(entries: dict, pixels: str, folder: str) -> _Coded | None:
    """The picture in JBIG2, each pixel coded for itself."""
    if not tooldeps.tool_present("jbig2"):
        return None
    data = _made(["jbig2", "-p", pixels])
    return _Coded(data, _kept(entries, Filter="/JBIG2Decode")) if data else None


def _packed_again(document: pdfobjects.Document, picture: _Picture,
                  folder: str) -> _Coded | None:
    """The same JPEG, its numbers packed closer."""
    if not tooldeps.tool_present("jpegtran"):
        return None
    stored = os.path.join(folder, "stored.jpg")
    data = document.stored(picture.ref, raw=True)
    if not data:
        return None
    with open(stored, "wb") as handle:
        handle.write(data)
    data = _made(["jpegtran", "-copy", "none", "-optimize", "-progressive", stored])
    entries = dict(picture.entries)
    entries.pop("/Length", None)
    return _Coded(data, entries) if data else None


def _in_flate(entries: dict, pixels: str) -> _Coded:
    """The picture packed as it is."""
    with open(pixels, "rb") as handle:
        data = handle.read()
    header = _PNM.match(data)
    if header is None:
        raise ValueError("no PNM picture")
    held = data[header.end():]
    if header[1] == b"4":
        # A bitmap's 1 is black, a PDF's is white.
        held = held.translate(bytes(255 - value for value in range(256)))
    return _Coded(zlib.compress(held, 9), _kept(entries, Filter="/FlateDecode"))


def _in_jpeg(entries: dict, pixels: str, folder: str) -> _Coded | None:
    out = os.path.join(folder, "scaled.jpg")
    data = _made(imagemagick.convert_argv(
        [pixels, "-strip", "-quality", _SCALED_QUALITY, out]), out)
    if not data:
        return None
    if jpeg_size(data)[2] == 1 and _start(pixels) == b"P6":
        # A colour picture without a colour in it is written in greys.
        entries = {**entries, "/ColorSpace": "/DeviceGray"}
    return _Coded(data, _kept(entries, Filter=_JPEG))


def _in_jpeg2000(entries: dict, pixels: str, folder: str,
                 likeness: str) -> _Coded | None:
    if not tooldeps.tool_present("opj_compress"):
        return None
    out = os.path.join(folder, "picture.jp2")
    # Not in tiles: their seams show on blank paper.
    data = _made(["opj_compress", "-i", pixels, "-o", out, "-q", likeness,
                  "-n", "6"], out)
    return _Coded(data, _kept(entries, Filter="/JPXDecode")) if data else None


def _split(entries: dict, pixels: str, folder: str
           ) -> tuple[_Coded | None, list[_Coded]]:
    """The picture as its print over its ground. Both are drawn where the
    picture was, so the page need not change."""
    if not tooldeps.tool_present("jbig2") \
            or not tooldeps.tool_present(imagemagick.CONVERT_SPEC):
        return None, []
    mask, ground, ink = (os.path.join(folder, name)
                         for name in ("mask.pbm", "ground.jpg", "ink.jpg"))
    # Print is what is darker than the paper around it, where that is light:
    # a dark band is ground, with what is printed on it in white.
    if _made(imagemagick.convert_argv([
            pixels, "-colorspace", "Gray", "-write", "mpr:grey",
            "-scale", "6.25%", "-blur", "0x3", "-resize",
            "%dx%d!" % (entries["/Width"], entries["/Height"]),
            "-write", "mpr:paper", "+delete",
            "(", "mpr:grey", "mpr:paper", "-compose", "MinusDst", "-composite",
            "-threshold", _DARKER, ")",
            # How light the paper is without the print on it.
            "(", "mpr:grey", "-scale", "25%", "-morphology", "Dilate",
            "Square:3", "-scale", "25%", "-blur", "0x2", "-resize",
            "%dx%d!" % (entries["/Width"], entries["/Height"]),
            "-threshold", "%.1f%%" % (100 * _LIGHT * _paper(pixels)), ")",
            "-compose", "Darken", "-composite",
            "-negate", "-type", "bilevel", mask]), mask) is None:
        return None, []
    print_ = _made(["jbig2", "-p", mask])
    for out, shown, share, quality in (
            # The ground without the print's soft edges, and the ink without
            # the paper's.
            (ground, ["-morphology", "Erode", "Square:2"], _GROUND, "55"),
            (ink, ["-negate"], _INK, "40")):
        made = _made(imagemagick.convert_argv([
            pixels, "(", mask, *shown, ")", "-alpha", "off",
            "-compose", "CopyOpacity", "-composite", "-scale", share,
            "(", "+clone", "-blur", "0x12", "-channel", "A", "-evaluate",
            "multiply", "1000", "+channel", ")",
            "-compose", "DstOver", "-composite", "-background", "white",
            "-alpha", "remove", "-alpha", "off", "-strip",
            "-sampling-factor", "4:2:0", "-quality", quality, out]), out)
        if made is None or print_ is None:
            return None, []
    stencil = _Coded(print_ or b"", {
        "/Type": "/XObject", "/Subtype": "/Image", "/ImageMask": True,
        "/Width": entries["/Width"], "/Height": entries["/Height"],
        "/BitsPerComponent": 1, "/Filter": "/JBIG2Decode"})
    layers = [_layer(entries, path) for path in (ground, ink)]
    return (_Coded(b"/Ground Do /Ink Do", {
        "/Type": "/XObject", "/Subtype": "/Form", "/BBox": [0, 0, 1, 1]}),
        [*layers, stencil])


def _paper(pixels: str) -> float:
    """How light the page in a PNM file is where nothing is on it, of 1."""
    sample = sorted(_bits(pixels)[20::_EVERY])
    return sample[len(sample) * 3 // 4] / 255


def _layer(entries: dict, path: str) -> _Coded:
    with open(path, "rb") as handle:
        data = handle.read()
    width, height, channels = jpeg_size(data)
    space = entries["/ColorSpace"]
    if channels == 1 and space == "/DeviceRGB":
        space = "/DeviceGray"
    return _Coded(data, {
        "/Type": "/XObject", "/Subtype": "/Image", "/Width": width,
        "/Height": height, "/BitsPerComponent": 8, "/ColorSpace": space,
        "/Filter": _JPEG})


def jpeg_size(data: bytes) -> tuple[int, int, int]:
    """A JPEG's width, height and number of colours."""
    at = 2
    while at + 9 < len(data):
        kind, size = data[at + 1], int.from_bytes(data[at + 2:at + 4], "big")
        if 0xC0 <= kind <= 0xCF and kind not in (0xC4, 0xC8, 0xCC):
            return (int.from_bytes(data[at + 7:at + 9], "big"),
                    int.from_bytes(data[at + 5:at + 7], "big"), data[at + 9])
        at += 2 + size
    raise ValueError("no JPEG")
