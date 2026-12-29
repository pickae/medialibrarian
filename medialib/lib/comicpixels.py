"""How many pixels all the pages of a comic archive hold together.

Every page has to be looked at, so what one look costs is the whole design: a
zip and a tar are read here, a page at a time and only as far as its header,
while a rar and a 7z have to be unpacked first - they pack pages together, and
reaching one means unpacking those before it. An ace can only be listed.
"""

from __future__ import annotations

import functools
import io
import os
import subprocess
import tarfile
import tempfile
import zipfile
import zlib
from collections.abc import Callable, Iterator
from typing import IO

from medialib.lib import archives, census, imagemagick, imagesize
from medialib.lib.enums import lower_extension_of

# A page as its name and a way to start reading it, which may be asked twice.
Page = tuple[str, Callable[[], IO[bytes]]]

_UNREADABLE = (OSError, EOFError, RuntimeError, ValueError,
               NotImplementedError, zipfile.BadZipFile, zlib.error,
               tarfile.TarError)


def archive_pixels(file: str, container: str, page_extensions: list[str],
                   pages: int, scratch: str) -> str:
    """Width times height, added up over the archive's <pages> pages, or "".

    Empty as soon as one page does not say its size, or when not every page the
    listing counted was found: a total that leaves pages out looks like any
    other number.
    """
    total = found = 0
    try:
        for name, opened in _members(file, container, scratch):
            if not census.extension_in(lower_extension_of(name),
                                       page_extensions):
                continue
            size = _page_size(opened)
            if size is None:
                return ""
            total += size[0] * size[1]
            found += 1
    except _UNREADABLE:
        return ""
    return str(total) if found and found == pages else ""


def _page_size(opened: Callable[[], IO[bytes]]) -> tuple[int, int] | None:
    """From the header when it is a format read here, else from ImageMagick,
    which is given the whole page."""
    with opened() as stream:
        size = imagesize.pixel_size(stream)
    if size is not None:
        return size
    with opened() as stream:
        payload = stream.read()
    try:
        answer = subprocess.run(
            imagemagick.identify_argv(["-ping", "-format", "%w %h\\n", "-"]),
            input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except (OSError, ValueError):
        return None
    fields = answer.stdout.decode("utf-8", "replace").split("\n")[0].split()
    if len(fields) != 2 or not all(field.isdigit() for field in fields):
        return None
    return int(fields[0]), int(fields[1])


def _members(file: str, container: str, scratch: str) -> Iterator[Page]:
    if container == "zip":
        return _zip_members(file)
    if container == "tar":
        return _tar_members(file)
    return _unpacked_members(file, container, scratch)


def _zip_members(file: str) -> Iterator[Page]:
    with zipfile.ZipFile(file) as archive:
        # In the order they lie on the disk, which a spinning one reads without
        # going back.
        for info in sorted(archive.infolist(),
                           key=lambda info: info.header_offset):
            if not info.is_dir():
                yield info.filename, functools.partial(archive.open, info)


def _tar_members(file: str) -> Iterator[Page]:
    with tarfile.open(file, "r:*") as archive:
        for info in archive:
            if info.isfile():
                yield info.name, functools.partial(_tar_page, archive, info)


def _tar_page(archive: tarfile.TarFile, info: tarfile.TarInfo) -> IO[bytes]:
    return archive.extractfile(info) or io.BytesIO()


def _unpacked_members(file: str, container: str,
                      scratch: str) -> Iterator[Page]:
    with tempfile.TemporaryDirectory(dir=scratch or None) as work:
        # The unpacker goes by the suffix, and a comic's is not an archive's.
        archive = os.path.join(work, "comic." + container)
        os.symlink(os.path.abspath(file), archive)
        unpacked = os.path.join(work, "pages")
        os.mkdir(unpacked)
        if archives.extract_archive(archive, unpacked) != 0:
            return
        for parent, _folders, names in os.walk(unpacked):
            for name in names:
                path = os.path.join(parent, name)
                yield name, functools.partial(_file_page, path)


def _file_page(path: str) -> IO[bytes]:
    return open(path, "rb")
