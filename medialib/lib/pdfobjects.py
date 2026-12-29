"""A PDF's objects, read and changed through ``qpdf``.

``qpdf`` writes out a PDF's objects as JSON and takes changed and new ones back
the same way, so a step can add bookmarks, text or tags to a PDF while every
object it does not touch - a page's pictures above all - is carried over as it
is.

A value is what qpdf's JSON (version 2) holds: numbers, booleans, None, lists
and dictionaries as they are, a name as ``"/Name"``, text as ``"u:text"`` and a
reference to another object as ``"12 0 R"``. Takes qpdf 11 or newer.

Where a system confines qpdf to some folders - Ubuntu's AppArmor profile knows
the home and temporary folders, and not the RAM disk scratch files are on - it
is run over copies in the temporary folder.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from typing import Any, NamedTuple

from medialib.lib import safety, toolcapture

__all__ = ["Document", "Page", "PdfError", "file_of", "text"]

_REFERENCE = re.compile(r"\d+ \d+ R")
# What a page takes from the page tree above it where it says nothing itself.
_INHERITED = ("/Resources", "/MediaBox", "/CropBox", "/Rotate")
_LETTER = (0.0, 0.0, 612.0, 792.0)
# The file systems qpdf was found to be kept out of.
_closed: set[int] = set()


class PdfError(Exception):
    """A PDF could not be read or written; the message says why."""


def _device(path: str) -> int:
    """The file system ``path`` is on."""
    try:
        return os.stat(path).st_dev
    except OSError:
        return -1


def text(value: str) -> str:
    """``value`` as a PDF text string."""
    return "u:" + value


def file_of(objects: list[bytes]) -> bytes:
    """The objects, numbered from 1, as a PDF file; the first is
    its catalogue."""
    out, places = bytearray(b"%PDF-1.7\n"), []
    for number, body in enumerate(objects, 1):
        places.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for place in places:
        out += b"%010d 00000 n \n" % place
    return bytes(out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n"
                 b"%%%%EOF\n" % (len(objects) + 1, start))


class Page(NamedTuple):
    """A page: its object's reference, its visible part as (left, bottom,
    right, top) in points, and how far it is turned clockwise to be shown."""

    ref: str
    crop: tuple[float, float, float, float]
    turned: int

    @property
    def shown(self) -> tuple[float, float]:
        """The width and height of the page as it is shown, in points."""
        left, bottom, right, top = self.crop
        size = right - left, top - bottom
        return size[::-1] if self.turned in (90, 270) else size

    def matrix(self, scale: float = 1.0) -> tuple[float, ...]:
        """The PDF matrix from a place on the page as it is shown, measured
        from its bottom left in units of ``scale`` points, to the page's own
        coordinates."""
        left, bottom, right, top = self.crop
        if self.turned == 90:
            return 0.0, scale, -scale, 0.0, right, bottom
        if self.turned == 180:
            return -scale, 0.0, 0.0, -scale, right, top
        if self.turned == 270:
            return 0.0, -scale, scale, 0.0, left, top
        return scale, 0.0, 0.0, scale, left, bottom

    def placed(self, left: float, bottom: float, right: float,
               top: float) -> list[float]:
        """A rectangle on the page as it is shown, in points from its bottom
        left, in the page's own coordinates."""
        a, b, c, d, e, f = self.matrix()
        across = sorted((a * left + c * bottom + e, a * right + c * top + e))
        up = sorted((b * left + d * bottom + f, b * right + d * top + f))
        return [round(v, 3) for v in (across[0], up[0], across[1], up[1])]


class Document:
    """The objects of the PDF at ``path``, and the changes to be written."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._copy: tempfile.TemporaryDirectory | None = None
        objects = None if _device(path) in _closed else self._read()
        if objects is None:
            try:
                self._copy = tempfile.TemporaryDirectory()
                self.path = os.path.join(self._copy.name, "source.pdf")
                shutil.copyfile(path, self.path)
            except OSError as error:
                raise PdfError("it could not be read: %s" % error) from error
            objects = self._read()
            if objects is None:
                raise PdfError("qpdf could not read it (version 11 or newer is "
                               "needed)")
            _closed.add(_device(path))
        if any(_packs(held) for held in objects.values()):
            objects = self._unpacked()
        self._objects: dict[str, Any] = {
            key.removeprefix("obj:"): held for key, held in objects.items()}
        self._changed: set[str] = set()
        self._last = max((int(ref.split()[0]) for ref in self._objects
                          if ref != "trailer"), default=0)
        self.pages = list(self._walk())
        if not self.pages:
            raise PdfError("it has no pages")

    def _unpacked(self) -> dict:
        """The objects of a copy that holds each on its own. Of those packed
        together, qpdf writes some as they were before they were changed."""
        failed = "it could not be unpacked"
        try:
            copy = tempfile.TemporaryDirectory()
            plain = os.path.join(copy.name, "plain.pdf")
            done = toolcapture.watched(
                ["qpdf", "--object-streams=disable", self.path, plain],
                announce=False, ok=(0, 3), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL)
            if done.returncode not in (0, 3):
                raise PdfError(failed)
        except OSError as error:
            raise PdfError("%s: %s" % (failed, error)) from error
        self._copy, self.path = copy, plain
        objects = self._read()
        if objects is None:
            raise PdfError(failed)
        return objects

    def _read(self) -> dict | None:
        """The PDF's objects; None where qpdf does not give them."""
        try:
            done = toolcapture.watched(
                ["qpdf", "--json=2", "--json-key=qpdf",
                 "--json-stream-data=none", self.path],
                announce=False, ok=(0, 3), stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE)
            return json.loads(done.stdout)["qpdf"][1]
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            return None

    def resolved(self, value: Any) -> Any:
        """The value itself, where ``value`` refers to an object; a stream's
        is its dictionary."""
        seen = 0
        while isinstance(value, str) and _REFERENCE.fullmatch(value):
            held = self._objects.get(value, {})
            value = held["stream"].get("dict") if "stream" in held \
                else held.get("value")
            seen += 1
            if seen > 50:
                return None
        return value

    def stored(self, ref: str, raw: bool = False) -> bytes | None:
        """The data of a stream as the file has it, unpacked, or just as it is
        stored with ``raw``; None where it cannot be had."""
        number, generation, _r = ref.split()
        done = toolcapture.watched(
            ["qpdf", "--show-object=%s,%s" % (number, generation),
             "--raw-stream-data" if raw else "--filtered-stream-data", self.path],
            announce=False, ok=(0, 2, 3), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE)
        return done.stdout if done.returncode in (0, 3) and done.stdout else None

    @property
    def changed(self) -> bool:
        """Whether there is anything to write."""
        return bool(self._changed)

    def streams(self) -> Iterator[tuple[str, dict]]:
        """Each stream's reference and dictionary."""
        for ref, held in list(self._objects.items()):
            if "stream" in held:
                yield ref, held["stream"].get("dict") or {}

    @property
    def root(self) -> str:
        """The catalogue's reference."""
        root = self._objects["trailer"]["value"].get("/Root")
        if not isinstance(root, str):
            raise PdfError("it has no catalogue")
        return root

    def catalogue(self) -> dict:
        return dict(self.resolved(self.root) or {})

    def information(self) -> dict:
        """The document information: title, author and so on."""
        return dict(self.resolved(
            self._objects["trailer"]["value"].get("/Info")) or {})

    def tell(self, entries: dict) -> None:
        """Add ``entries`` to the document information."""
        trailer = dict(self._objects["trailer"]["value"])
        held = trailer.get("/Info")
        told = {**self.information(), **entries}
        if isinstance(held, str) and held in self._objects:
            self.put(held, told)
        else:
            trailer["/Info"] = self.add(told)
            self._objects["trailer"] = {"value": trailer}
            self._changed.add("trailer")

    def update(self, ref: str, entries: dict) -> None:
        """Set ``entries`` in the dictionary at ``ref``."""
        self.put(ref, {**(self.resolved(ref) or {}), **entries})

    def put(self, ref: str, value: Any) -> None:
        self._objects[ref] = {"value": value}
        self._changed.add(ref)

    def add(self, value: Any = None) -> str:
        """A new object's reference; its value may be :meth:`put` later."""
        self._last += 1
        ref = "%d 0 R" % self._last
        self.put(ref, value)
        return ref

    def add_stream(self, data: bytes, entries: dict | None = None,
                   ref: str = "") -> str:
        """A stream of ``data``, as its ``/Filter`` in ``entries`` has it
        encoded, or plain without one; in the place of ``ref``'s with one."""
        ref = ref or self.add()
        self._objects[ref] = {"stream": {
            "dict": entries or {}, "data": base64.b64encode(data).decode("ascii")}}
        self._changed.add(ref)
        return ref

    def write(self, dest: str, keep: Sequence[int] = ()) -> None:
        """Write the PDF with its changes to ``dest``, ordered so that a
        reader on the web can show a page before it has the whole file. With
        ``keep``, only those pages of it, numbered from 1."""
        changes = {key if key == "trailer" else "obj:" + key: self._objects[key]
                   for key in self._changed}
        beside = os.path.dirname(dest) or "."
        try:
            if _device(beside) in _closed or not self._written(
                    changes, dest, beside, keep):
                if not self._written(changes, dest, None, keep):
                    raise PdfError("qpdf could not write it")
                _closed.add(_device(beside))
        except (OSError, PdfError) as error:
            _remove(dest)
            raise PdfError(str(error)) from error
        if not os.path.isfile(dest) or not os.path.getsize(dest):
            _remove(dest)
            raise PdfError("qpdf wrote nothing")

    def _written(self, changes: dict, dest: str, where: str | None,
                 keep: Sequence[int]) -> bool:
        """Whether the PDF with its changes is at ``dest``, made in a folder in
        ``where``, or with None in the temporary folder."""
        with tempfile.TemporaryDirectory(dir=where) as folder:
            told = os.path.join(folder, "changes.json")
            with open(told, "w", encoding="utf-8") as handle:
                json.dump({"version": 2, "qpdf": [{"jsonversion": 2}, changes]},
                          handle)
            whole, done = (os.path.join(folder, name)
                           for name in ("whole.pdf", "done.pdf"))
            # Two passes: told to do both at once, qpdf can write hint tables
            # that do not match. Without object streams, and with a line end
            # before each endstream, as PDF/A asks for.
            pages = ["--pages", ".", ",".join(map(str, keep)), "--"] \
                if keep else []
            for argv in ([self.path, "--update-from-json=" + told, whole],
                         ["--linearize", "--newline-before-endstream", whole,
                          *pages, done]):
                ran = toolcapture.watched(
                    ["qpdf", "--object-streams=disable", "--min-version=1.7",
                     *argv],
                    announce=False, ok=(0, 3), stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL)
                if ran.returncode not in (0, 3):
                    return False
            if os.path.isfile(done):
                failure = safety.put_in_place(done, dest)
                if failure:
                    raise OSError("%s could not be written: %s"
                                  % (dest, failure))
        return True

    def turn(self, number: int, degrees: int) -> None:
        """Show the page ``number``, from 1, turned ``degrees`` further
        clockwise."""
        page = self.pages[number - 1]
        page = page._replace(turned=(page.turned + degrees) % 360)
        self.pages[number - 1] = page
        self.update(page.ref, {"/Rotate": page.turned})

    def crop(self, number: int, box: Sequence[float]) -> None:
        """Show only ``box`` of the page ``number``, from 1, given in the
        page's own coordinates (:meth:`Page.placed`)."""
        page = self.pages[number - 1]
        left, bottom, right, top = box
        self.pages[number - 1] = page._replace(crop=(left, bottom, right, top))
        self.update(page.ref, {"/CropBox": [left, bottom, right, top]})

    def lies_within(self, number: int, box: Sequence[float]) -> bool:
        """Whether all that lies over the page ``number`` - its notes, links and
        form fields - lies in ``box``, to a point."""
        page = self.pages[number - 1]
        for held in self.resolved(self.page_values(page).get("/Annots")) or []:
            note = self.resolved(held)
            place = self._box(note.get("/Rect")) if isinstance(note, dict) else None
            if place and (place[0] < box[0] - 1 or place[1] < box[1] - 1
                          or place[2] > box[2] + 1 or place[3] > box[3] + 1):
                return False
        return True

    def straighten(self, number: int, degrees: float,
                   ground: Sequence[float] = ()) -> None:
        """Turn what the page ``number``, from 1, shows by any angle,
        ``degrees`` clockwise about the middle of its visible part. The page
        itself stays as it is, so what comes to lie outside it is not seen, and
        the corners that come free show ``ground``: red, green and blue or one
        grey, from 0 to 1, or without it white."""
        page = self.pages[number - 1]
        left, bottom, right, top = page.crop
        x, y = (left + right) / 2, (bottom + top) / 2
        cos, sin = (turn(math.radians(degrees)) for turn in (math.cos, math.sin))
        behind = b""
        if ground:
            behind = b"q %s %s %.4f %.4f %.4f %.4f re f Q\n" % (
                b" ".join(b"%.3f" % shade for shade in ground),
                b"rg" if len(ground) == 3 else b"g",
                left, bottom, right - left, top - bottom)
        self.enclose(page, behind + b"q %.7f %.7f %.7f %.7f %.4f %.4f cm\n" % (
            cos, -sin, sin, cos, x - x * cos - y * sin, y + x * sin - y * cos),
            b"\nQ\n")

    def split(self, number: int, at: float, turned: int = 0,
              right_first: bool = False) -> tuple[Page, Page]:
        """Make two pages of the page ``number``, from 1, once it is turned
        ``turned`` degrees further clockwise to be looked at: the part left of
        ``at``, a share of its width, and the part right of it. The left one is
        the first and keeps the page's reference, or the other way round with
        ``right_first``. Both draw what the page drew, and differ in what part
        of it they show, so nothing of it is stored twice."""
        page = self.pages[number - 1]
        left, bottom, right, top = page.crop
        looked_at = page._replace(turned=(page.turned + turned) % 360)
        wide, high = right - left, top - bottom
        if looked_at.turned in (90, 270):
            wide, high = high, wide
        boxes = [looked_at.placed(0, 0, wide * at, high),
                 looked_at.placed(wide * at, 0, wide, high)]
        if right_first:
            boxes.reverse()
        # The other boxes are for printing and speak of the whole sheet, and so
        # does its thumbnail.
        held = {name: value for name, value in self.page_values(page).items()
                if name not in ("/TrimBox", "/BleedBox", "/ArtBox", "/Thumb")}
        refs = [page.ref, self.add()]
        halves = []
        for ref, box in zip(refs, boxes, strict=True):
            whole = {**held, "/MediaBox": box, "/CropBox": box}
            self.put(ref, whole)
            self._pages[ref] = whole
            x0, y0, x1, y1 = box
            halves.append(page._replace(ref=ref, crop=(x0, y0, x1, y1)))
        self.pages[number - 1:number] = halves
        above, seen = held.get("/Parent"), set()
        node = self.resolved(above)
        if not isinstance(above, str) or not isinstance(node, dict):
            raise PdfError("its pages are not in order")
        kids = list(self.resolved(node.get("/Kids")) or [])
        if page.ref not in kids:
            raise PdfError("its pages are not in order")
        kids.insert(kids.index(page.ref) + 1, refs[1])
        self.update(above, {"/Kids": kids})
        while isinstance(above, str) and above not in seen:
            seen.add(above)
            node = self.resolved(above) or {}
            self.update(above, {
                "/Count": int(self.resolved(node.get("/Count")) or 0) + 1})
            above = node.get("/Parent")
        return halves[0], halves[1]

    def enclose(self, page: Page, before: bytes, after: bytes) -> None:
        """Put operators before and after those that draw ``page``."""
        held = self.page_values(page).get("/Contents")
        shown = self.resolved(held)
        inside = shown if isinstance(shown, list) else [held] if held else []
        self.update(page.ref, {"/Contents": [
            self.add_stream(before), *inside, self.add_stream(after)]})

    def page_values(self, page: Page) -> dict:
        """The page's dictionary, with what it inherits."""
        return {**self._pages[page.ref], **(self.resolved(page.ref) or {})}

    def _walk(self) -> Iterator[Page]:
        self._pages: dict[str, dict] = {}
        waiting: list[tuple[Any, dict]] = [(self.catalogue().get("/Pages"), {})]
        seen: set[str] = set()
        while waiting:
            ref, above = waiting.pop()
            node = self.resolved(ref)
            if not isinstance(node, dict) or not isinstance(ref, str) \
                    or ref in seen:
                continue
            seen.add(ref)
            whole = {**above, **node}
            if "/Kids" in node:
                passed = {name: whole[name] for name in _INHERITED if name in whole}
                waiting += [(kid, passed) for kid in
                            reversed(self.resolved(node["/Kids"]) or [])]
                continue
            self._pages[ref] = whole
            media = self._box(whole.get("/MediaBox")) or _LETTER
            crop = self._box(whole.get("/CropBox")) or media
            seen_part = (max(media[0], crop[0]), max(media[1], crop[1]),
                         min(media[2], crop[2]), min(media[3], crop[3]))
            if seen_part[0] >= seen_part[2] or seen_part[1] >= seen_part[3]:
                seen_part = media
            turned = self.resolved(whole.get("/Rotate")) or 0
            yield Page(ref, seen_part,
                       int(turned) % 360 if isinstance(turned, (int, float)) else 0)

    def _box(self, value: Any) -> tuple[float, float, float, float] | None:
        corners = [self.resolved(corner) for corner in self.resolved(value) or []]
        if len(corners) != 4 or not all(
                isinstance(corner, (int, float)) for corner in corners):
            return None
        x0, y0, x1, y1 = map(float, corners)
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _packs(held: dict) -> bool:
    """Whether an object is a stream that other objects are packed in."""
    return "stream" in held and \
        (held["stream"].get("dict") or {}).get("/Type") == "/ObjStm"


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
