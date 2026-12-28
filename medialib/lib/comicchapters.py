"""Where a comic book's chapters start, written into its .cbz the two ways a
comic archive can carry them.

Not the chapters of a recording (:mod:`medialib.lib.chapters`): a comic's
chapter is a page it starts on, not a time, and a .cbz has no chapter list of
its own. What readers do understand is one of two things:

* ``comicinfo`` - a ``ComicInfo.xml`` at the root of the archive (the
  ComicRack schema the other readers and servers took over), whose
  ``<Pages>`` list gives a page a ``Bookmark`` - the chapter's title, shown in
  a reader's bookmark or chapter list. The pages themselves are untouched, so
  a reader that does not read it sees the book exactly as before.
* ``folders`` - the pages put into one folder per chapter inside the
  archive, ``01 <title>/``, ``02 <title>/`` and so on, which a reader that
  lists an archive's folders shows as chapters.

Readers differ in which they read, and some read neither, so both are written
by default (:data:`STYLE_VARIABLE`). Neither may cost a reader that ignores it
the page order: the pages keep the numbers they were given across the WHOLE
book, so the order is the same whether a reader sorts the full paths, the
file names alone, or flattens the folders away.

A book that ARRIVES with either is read for them too, before its pages are
flattened into one folder (:func:`source_record`): its ``ComicInfo.xml``
fields - series, issue, writer, publisher - for the model that researches its
chapters, and its own chapters - the bookmarks, or the folders its pages sit
in - which are written into the output as they were (:func:`input_chapters`),
so converting a chaptered book again does not lose them.
"""

from __future__ import annotations

import json
import os
import re
import zipfile
from collections.abc import Sequence
from typing import NamedTuple
from xml.etree import ElementTree
from xml.sax.saxutils import escape, quoteattr

from medialib.lib import enums, settings
from medialib.lib.pageorder import archive_key

__all__ = ["STYLE_VARIABLE", "STYLES", "COMIC_INFO", "SOURCE_SUFFIX",
           "METADATA_FIELDS", "ComicChapter", "styles", "comic_info_xml",
           "SHORTEST_CHAPTER", "OPENING_TITLE", "cover_first_page",
           "folder_name", "write_comic_chapters", "read_comic_info",
           "own_fields", "read_unpacked", "source_record", "write_source",
           "take_source", "input_chapters",
           "packaged_chapters"]

# Beside a book's AVIF folder from its unpacking to its packaging: what the
# archive said of itself before it was flattened (source_record).
SOURCE_SUFFIX = ".source.json"

# The ComicInfo.xml fields kept for the research, in the order it is told
# them. The rest - page sizes, ratings, scan notes - says nothing about what
# the book is.
METADATA_FIELDS = ("Series", "Number", "Count", "Volume", "Title",
                   "AlternateSeries", "SeriesGroup", "StoryArc", "Year",
                   "Writer", "Penciller", "Publisher", "Imprint", "Genre",
                   "LanguageISO", "Web", "Summary", "Notes")

# The longest field value kept; a summary past it is cut.
_FIELD_LIMIT = 500
# The largest ComicInfo.xml read: past it the file is not the small record
# the schema describes.
_COMIC_INFO_LIMIT = 1 << 20

# The names an element of the schema can have.
_FIELD_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")

# The number a chapter folder's name starts with, which is its place rather
# than its title: "03 Night Harbour".
_FOLDER_NUMBER = re.compile(r"^\d+(?:[\s._-]+|$)")

# Which of the two ways a book's chapters are written: a comma-separated list
# of STYLES, or off.
STYLE_VARIABLE = "comicChapterStyle"
STYLES = ("comicinfo", "folders")

# The file name the readers look for, at the root of the archive.
COMIC_INFO = "ComicInfo.xml"

# The fewest pages a chapter has. A start this close behind the one before is
# the same start seen twice: a cover, then an inside title page.
SHORTEST_CHAPTER = 4

# What the pages before the first chapter are called when the book's own title
# is not known.
OPENING_TITLE = "Opening pages"

# How long a chapter folder's title may be: past it a folder name is a
# sentence, and some file systems a .cbz is unpacked onto cap a whole path.
_FOLDER_TITLE_LIMIT = 60

# What no folder name on any file system may hold, and the control characters.
_UNSAFE = re.compile(r'[\x00-\x1f<>:"/\\|?*]+')


class ComicChapter(NamedTuple):
    """One chapter of a comic: the page it starts on, counted from 0 in
    reading order, and its title ("" when none was found)."""

    first_page: int
    title: str = ""


def styles() -> tuple[str, ...]:
    """The ways chapters are written, as :data:`STYLE_VARIABLE` says - none
    when it says off, and the known ones only, in their own order."""
    text = settings.value(STYLE_VARIABLE).lower()
    if text in settings.OFF_VALUES:
        return ()
    asked = {word.strip() for word in text.split(",")}
    return tuple(style for style in STYLES if style in asked)


def cover_first_page(chapters: list[ComicChapter],
                     title: str = "") -> list[ComicChapter]:
    """``chapters``, in page order, with no page left before the first one.
    A cover or so (under :data:`SHORTEST_CHAPTER` pages) joins the first
    chapter; more than that is an entry of its own, called ``title`` or
    :data:`OPENING_TITLE`, so the first chapter's title stays on the page the
    chapter starts on."""
    if not chapters or chapters[0].first_page == 0:
        return chapters
    if chapters[0].first_page < SHORTEST_CHAPTER:
        return [chapters[0]._replace(first_page=0), *chapters[1:]]
    return [ComicChapter(0, title or OPENING_TITLE), *chapters]


def comic_info_xml(chapters: list[ComicChapter], page_count: int,
                   fields: Sequence[Sequence[str]] = ()) -> str:
    """A ``ComicInfo.xml`` that carries the chapters as page bookmarks: the
    page count, and a ``<Page>`` for each chapter's first page. A chapter with
    no title is bookmarked by number. ``fields`` are what the book's own said
    of it (:func:`own_fields`), written back in the order they were in."""
    lines = ['<?xml version="1.0" encoding="utf-8"?>',
             '<ComicInfo xmlns:xsd="http://www.w3.org/2001/XMLSchema" '
             'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">']
    count = "  <PageCount>%d</PageCount>" % page_count
    pages = ["  <Pages>"]
    for number, chapter in enumerate(chapters, 1):
        title = chapter.title or "Chapter %d" % number
        pages.append("    <Page Image=\"%d\" Bookmark=%s />"
                     % (chapter.first_page, quoteattr(title)))
    pages.append("  </Pages>")
    named = {name for name, _text in fields}
    if "PageCount" not in named:
        fields = [*fields, ("PageCount", "")] if "Pages" not in named else [
            entry for one in fields
            for entry in ([("PageCount", "")] if one[0] == "Pages" else []) + [one]]
    if "Pages" not in named:
        fields = [*fields, ("Pages", "")]
    for name, text in fields:
        if name == "PageCount":
            lines.append(count)
        elif name == "Pages":
            lines += pages
        else:
            lines.append("  <%s>%s</%s>" % (name, escape(text), name))
    lines += ["</ComicInfo>", ""]
    return "\n".join(lines)


def folder_name(number: int, title: str, width: int) -> str:
    """The folder of chapter ``number``: the number, padded to ``width`` so
    the folders sort in order, then the title made safe for a file system."""
    safe = " ".join(_UNSAFE.sub(" ", title).split())
    safe = safe[:_FOLDER_TITLE_LIMIT].rstrip(" .")
    padded = str(number).zfill(width)
    return "%s %s" % (padded, safe) if safe else padded


def write_comic_chapters(book_dir: str, chapters: list[ComicChapter],
                         ways: tuple[str, ...],
                         fields: Sequence[Sequence[str]] = ()) -> bool:
    """A book folder of numbered pages given its chapters, in each of
    ``ways``; whether anything was written. The pages are the folder's files
    in name order - the order :func:`numbering` left them in - and a book of
    fewer than two chapters has none worth writing. ``fields`` are
    :func:`comic_info_xml`'s."""
    if len(chapters) < 2 or not ways:
        return False
    pages = sorted(name for name in os.listdir(book_dir)
                   if os.path.isfile(os.path.join(book_dir, name))
                   and name != COMIC_INFO)
    starts = sorted({chapter.first_page: chapter for chapter in chapters
                     if 0 <= chapter.first_page < len(pages)}.values())
    if len(starts) < 2:
        return False
    starts = cover_first_page(starts)

    if "folders" in ways:
        width = max(2, len(str(len(starts))))
        bounds = [chapter.first_page for chapter in starts] + [len(pages)]
        for number, chapter in enumerate(starts, 1):
            folder = os.path.join(book_dir,
                                  folder_name(number, chapter.title, width))
            os.makedirs(folder, exist_ok=True)
            for name in pages[bounds[number - 1]:bounds[number]]:
                os.replace(os.path.join(book_dir, name),
                           os.path.join(folder, name))
    if "comicinfo" in ways:
        with open(os.path.join(book_dir, COMIC_INFO), "w",
                  encoding="utf-8", newline="\n") as handle:
            handle.write(comic_info_xml(starts, len(pages), fields))
    return True


def _stem(name: str) -> str:
    """A page's name without its extension, case folded: what stays the same
    from the archive's member to the encoded page that packaging finds."""
    return os.path.splitext(os.path.basename(name))[0].casefold()


def read_comic_info(text: bytes) -> tuple[dict[str, str], dict[int, str]]:
    """What a ``ComicInfo.xml`` says: its :data:`METADATA_FIELDS` that hold
    something, and its bookmarks - image index to title. Nothing at all for
    a file that is not XML."""
    try:
        root = ElementTree.fromstring(text[:_COMIC_INFO_LIMIT])
    except ElementTree.ParseError:
        return {}, {}
    # The schema's elements carry no namespace, but some writers add one.
    by_name = {element.tag.rpartition("}")[2]: element for element in root}
    metadata = {}
    for field in METADATA_FIELDS:
        element = by_name.get(field)
        value = " ".join((element.text or "").split()) if element is not None \
            else ""
        if value:
            metadata[field] = value[:_FIELD_LIMIT]
    bookmarks = {}
    pages = by_name.get("Pages")
    for page in pages if pages is not None else ():
        title = " ".join((page.get("Bookmark") or "").split())
        try:
            image = int(page.get("Image") or "")
        except ValueError:
            continue
        if title and image >= 0:
            bookmarks[image] = title
    return metadata, bookmarks


def own_fields(text: bytes) -> list[tuple[str, str]]:
    """Every plain field a ``ComicInfo.xml`` holds, name and text, in its own
    order; ``PageCount`` and ``Pages``, which are written anew, by name only,
    for the place they have among them."""
    try:
        root = ElementTree.fromstring(text[:_COMIC_INFO_LIMIT])
    except ElementTree.ParseError:
        return []
    found: dict[str, str] = {}
    for element in root:
        name = element.tag.rpartition("}")[2]
        value = "" if name in ("PageCount", "Pages") else (element.text or "")
        if _FIELD_NAME.match(name) and name not in found and (
                value.strip() or name in ("PageCount", "Pages")):
            found[name] = value
    return list(found.items())


def read_unpacked(unpacked: str) -> tuple[dict[str, str], dict[str, str],
                                          list[tuple[str, str]]]:
    """What an unpacked archive says of itself, read before its folders are
    flattened: its ComicInfo.xml metadata, and its bookmarks - a page's path
    in the archive to the bookmark's title, and all its own fields
    (:func:`own_fields`)."""
    images: list[str] = []
    comic_info = b""
    wanted = tuple("." + extension for extension in enums.IMAGE_EXTENSIONS)
    for parent, _dirs, names in os.walk(unpacked):
        for name in names:
            path = os.path.join(parent, name)
            relative = os.path.relpath(path, unpacked).replace(os.sep, "/")
            if name.lower().endswith(wanted):
                images.append(relative)
            elif name.lower() == COMIC_INFO.lower() and not comic_info:
                try:
                    with open(path, "rb") as handle:
                        comic_info = handle.read(_COMIC_INFO_LIMIT)
                except OSError:
                    pass
    metadata, bookmarks = read_comic_info(comic_info) if comic_info else ({}, {})
    # A reader counts a bookmark's image in the archive's own order, which
    # is its pages' paths in natural order.
    images.sort(key=archive_key)
    marked = {images[index]: title for index, title in bookmarks.items()
              if index < len(images)}
    return metadata, marked, own_fields(comic_info) if comic_info else []


def source_record(metadata: dict[str, str], marked: dict[str, str],
                  flattened: dict[str, str],
                  fields: Sequence[Sequence[str]] = ()) -> dict:
    """The record kept for packaging (:func:`read_unpacked`'s ``metadata``
    and ``marked``): the metadata, and for each page - by the stem of the
    name it was flattened to (``flattened``: that name to the path it had in
    the archive) - the folder it was in and its bookmark."""
    wanted = tuple("." + extension for extension in enums.IMAGE_EXTENSIONS)
    pages = {}
    for target, relative in flattened.items():
        if not target.lower().endswith(wanted):
            continue
        entry = {"folder": relative.rpartition("/")[0]}
        if relative in marked:
            entry["bookmark"] = marked[relative]
        pages[_stem(target)] = entry
    return {"metadata": metadata, "pages": pages, "fields": list(fields)}


def write_source(path: str, record: dict) -> None:
    """The record kept at ``path`` until the book is packaged."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle)


def take_source(path: str) -> dict:
    """The record kept at ``path``, which is removed; empty when there is
    none or it cannot be read."""
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        record = {}
    try:
        os.remove(path)
    except OSError:
        pass
    return record if isinstance(record, dict) else {}


def _chapter_folders(folders: list[str]) -> list[str] | None:
    """Each page's chapter folder: the first folder below the one every page
    shares (an ``Omnibus/`` the whole book was packed in) - or None when a
    page sits in that shared folder itself. A book with a page or two loose
    beside a folder is one book whose scanner left a folder behind, as many
    archives in the wild are; a book whose every page is in a folder of its
    chapter is laid out in chapters."""
    split = [folder.split("/") if folder else [] for folder in folders]
    shared = 0
    while all(len(parts) > shared for parts in split) and \
            len({parts[shared] for parts in split}) == 1:
        shared += 1
    if any(len(parts) <= shared for parts in split):
        return None
    return [parts[shared] for parts in split]


def input_chapters(record: dict, page_names: Sequence[str]) -> list[ComicChapter]:
    """The chapters the book arrived with, on its pages as packaging has them
    (``page_names``, in reading order): its bookmarks, where it has two or
    more; else its folders, where every page sits in a folder of its chapter
    (:func:`_chapter_folders`), there are two or more, and each folder's
    pages run together - interleaved, they are not chapters. Empty for a
    book that came with neither."""
    pages = record.get("pages") if isinstance(record, dict) else None
    if not isinstance(pages, dict) or not page_names:
        return []
    entries = [pages.get(_stem(name)) or {} for name in page_names]
    marked = [ComicChapter(at, entry["bookmark"])
              for at, entry in enumerate(entries)
              if isinstance(entry, dict) and entry.get("bookmark")]
    if len(marked) >= 2:
        return marked
    folders = _chapter_folders([str(entry.get("folder", ""))
                                if isinstance(entry, dict) else ""
                                for entry in entries])
    if folders is None:
        return []
    starts: list[ComicChapter] = []
    seen: set[str] = set()
    for at, folder in enumerate(folders):
        if at and folder == folders[at - 1]:
            continue
        if folder in seen:
            return []
        seen.add(folder)
        title = _FOLDER_NUMBER.sub("", folder.rpartition("/")[2]).strip()
        starts.append(ComicChapter(at, title))
    return starts if len(starts) >= 2 else []


def packaged_chapters(path: str) -> list[ComicChapter]:
    """The chapters of a book packed in the .cbz at ``path``, read without
    unpacking it. None for a file that cannot be read."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist()
                     if not name.endswith("/")]
            info = next((name for name in names if os.path.basename(
                name).lower() == COMIC_INFO.lower()), "")
            text = archive.open(info).read(_COMIC_INFO_LIMIT) if info else b""
    except (OSError, ValueError, RuntimeError, NotImplementedError,
            zipfile.BadZipFile):
        return []
    images = sorted((name for name in names if name.lower().endswith(
        tuple("." + extension for extension in enums.IMAGE_EXTENSIONS))),
        key=archive_key)
    _metadata, bookmarks = read_comic_info(text)
    # By a name of its own each: two chapters' folders can hold pages of one.
    pages = {"%d.jpg" % at: name for at, name in enumerate(images)}
    marked = {images[index]: title for index, title in bookmarks.items()
              if index < len(images)}
    return input_chapters(source_record({}, marked, pages), list(pages))
