"""Finding where the books or chapters of a long comic start, and what they
are called, for :mod:`medialib.cli.convert_comics` to write into the .cbz
(:mod:`medialib.lib.comicchapters`).

Not the chapters of a recording (:mod:`medialib.lib.aichapters`, read off a
transcript): a comic's chapter starts on a page, which is told from the
picture - the front cover of the next issue in an omnibus, a story's title
page in an anthology, a "Chapter 3" splash in a long graphic novel.

Asked only under -A, of a book of more than :data:`MIN_PAGES_VARIABLE` pages
(a single issue has nothing to divide), in two steps:

  read      every page shown, small (:data:`LOOK_GEOMETRY`), to a vision
            model, a batch of them a request (:data:`llmroster.COMIC_CHAPTERS`,
            ``comicChapterBatch`` pages): for each, whether it starts a new
            BOOK, a new CHAPTER, an INTRODUCTION, or nothing, the title printed
            on it, and how sure it is (:data:`SWITCH_VARIABLE`); and what a
            printed table of contents lists. Where the book is checked
            for ads too, one look at each page answers both
            (:mod:`medialib.lib.aicomicscan`).
  settle    the starts it read - sure or not - with their titles and how
            many pages each start runs, the table of contents, and what is
            known of the book
            (:func:`account`: its name and folders, the comics beside it,
            its ComicInfo.xml metadata, its cleaned name), handed to a model
            (:data:`llmroster.COMIC_CONTENTS`), which looks at the list as a
            whole and answers with the starts that are real and their titles
            (:data:`CONTENTS_VARIABLE`). One that can search the web looks up
            what the file collects as well. It
            answers with the page numbers it was given and no others, the way
            the recording's chapters are answered with the transcript's line
            ids: a start can be wrongly kept or left out, never put on a page
            nobody looked at. It has :data:`RESEARCH_ITEMS` items' time. A
            book whose printed table of contents was found in full needs none
            of this (:func:`settled_by_contents`), unless the user gave
            instructions (-P). The read step takes from those only which pages
            start something, and this one the form of the titles too.

Then, and where that has no model, no answer or no usable one, the read step's own
starts are written (:func:`pick_starts`):

* only confident answers count, and none about the last page, which is a back
  cover;
* a book that turned out to hold several books of about one length keeps only
  those starts and its introduction: the anthology's table of contents is its
  books, not every chapter of each;
* several introductions in a row are one, and one behind the first story is
  none;
* what a printed table of contents lists stays, and where all of it was found,
  nothing else does but the introduction, and the titles are those printed
  there;
* two starts close together (:data:`SHORTEST_CHAPTER`) are one where they say
  the same or one has no title, and so are a cover and the title page right
  behind it, which then have both titles;
* what all titles announce, such as "Chapter Three:", is cut off them
  (:mod:`medialib.lib.chapterimprove`);
* the first page always starts the first chapter. Its cover belongs to the
  introduction behind it, or to a first story that follows closely.

Anything else going wrong - no vision model, a page left unanswered, fewer
than two starts - is no chapters, and the book is packaged as it would have
been.
"""

from __future__ import annotations

import os
import statistics
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

from medialib.lib import (
    chapterimprove,
    chapterreview,
    chaptertitles,
    comicchapters,
    comicpdf,
    enums,
    formatting,
    instructions,
    llmclient,
    llmladder,
    llmpages,
    llmroster,
    runlog,
    settings,
)
from medialib.lib.comicchapters import ComicChapter
from medialib.lib.versionsort import version_key

__all__ = ["SWITCH_VARIABLE", "CONTENTS_VARIABLE", "MIN_PAGES_VARIABLE",
           "PURPOSE", "CONTENTS_PURPOSE", "LOOK_GEOMETRY", "SHORTEST_CHAPTER",
           "LONGEST_INTRO",
           "SYSTEM", "AS_PRINTED", "CONTENTS_SYSTEM", "PageRead", "enabled",
           "contents_enabled", "min_pages", "wanted", "group_prompt",
           "page_prompt", "parse_page", "all_answered",
           "read_comic_pages",
           "pick_starts", "settled_by_contents",
           "account", "contents_prompt", "settled_chapters", "research_comic_chapters",
           "find_comic_chapters"]

# Whether a long comic's pages are shown to a vision model at all: on unless
# set to off - and asked only under -A either way.
SWITCH_VARIABLE = "comicChapterLlm"
# Whether what the pages were read for is researched online before it is
# written: on unless set to off.
CONTENTS_VARIABLE = "comicContentsLlm"
# A book of more pages than this is looked through for its chapters.
MIN_PAGES_VARIABLE = "comicChapterMinPages"

# What each step's requests are counted under in modelmeter.
PURPOSE = "comic-chapters"
CONTENTS_PURPOSE = "comic-contents"

# Large enough to tell a cover or a title page from a story page, and to read
# a title's big lettering; small enough that a 300-page omnibus is affordable.
LOOK_GEOMETRY = "640x640"

SHORTEST_CHAPTER = comicchapters.SHORTEST_CHAPTER

# The read step is given one item's time (llmItemSeconds) for every this
# many pages.
PAGES_PER_ITEM = 100

# How many items' time the research is given. A local model behind a harness
# spends some four to five minutes looking up an omnibus's contents - most of
# the default item time, and past it as often as not - so one item would
# leave it cut off about half the time. Three is the default llmRequestSeconds,
# which caps the one request it makes anyway.
RESEARCH_ITEMS = 3

# The most files beside the book named to the research; past it, a count.
MAX_SIBLINGS = 30

# The longest title taken; anything longer is a paragraph, not a title.
MAX_TITLE_CHARS = 200

# The most pages an introduction before the first story runs.
LONGEST_INTRO = 24

# How many times the usual length the longest book of an omnibus can be.
_EVEN = 1.75

# The most lines taken of a printed table of contents.
MAX_ENTRIES = 80

_STARTS = ("book", "chapter", "intro")
_CONTENTS = "contents"
_CONFIDENT = frozenset(("high", "certain", "sure", "medium", "moderate"))
_MIN_NUMERIC_CONFIDENCE = 0.6

# What a page can start beside a book and a chapter, for each prompt that asks.
INTRO_HINT = (
    'Answer "intro" for the first page of a foreword, introduction, preface, '
    "editorial or interview that stands before the story or stories, with its "
    "heading as the title. Not for a page of credits or copyright, and not for "
    "the pages it continues on.")
CONTENTS_HINT = (
    'Answer "contents" for a printed table of contents: a page that lists the '
    "stories or chapters in this file, also where it is part of a title page. "
    'Give its lines in "entries", each with its number where one is printed.')
SHAPE_HINT = (
    "An anthology often runs cover, credits, table of contents, introduction, "
    "then one story after another, each with its own title page or a title over "
    "its first panel. A back cover starts nothing.")

_VERDICT_SHAPE = (
    '{"starts": "book" | "chapter" | "intro" | "contents" | "no", '
    '"title": "<title printed on the page, or empty>", '
    '"confidence": "high" | "medium" | "low"}'
)
ENTRIES_SHAPE = ('For a table of contents, add "entries": ["<line>", ...] to '
                 "its object.")

SYSTEM = (
    "You look through the pages of one long comic book file, which may be "
    "several comic books concatenated (an omnibus or anthology), and find "
    "the pages where something new starts.\n\n"
    'Answer "book" for a page that starts a new book: the front cover of an '
    "issue or volume, or the title page of a separate story by itself.\n"
    'Answer "chapter" for a page that starts a chapter or part inside a '
    'book: a chapter title page or splash ("Chapter 3", "Part Two", a '
    "story's title over its first page).\n"
    + INTRO_HINT + "\n" + CONTENTS_HINT + "\n"
    'Answer "no" for every other page: story pages that continue, back '
    "covers, credits, indexes, letters pages, advertisements, previews, "
    "pin-ups and blank pages.\n"
    + SHAPE_HINT + "\n"
    "Give the title as printed on the page - with the series name, issue or "
    'volume number and story title where they are printed - or "" when there '
    "is none or it cannot be read. Do not invent one.\n\n"
    "Answer with JSON only. For one page:\n" + _VERDICT_SHAPE
    + "\nFor several pages, a JSON array of one such object per page, in order.\n"
    + ENTRIES_SHAPE
)

# Told behind the user's instructions where only some of the pages are seen: a
# title's number can only be given to a list seen as a whole.
AS_PRINTED = (
    "Take from the user's instructions only which pages start something. Give "
    "every title as it is printed on the page, whatever form they ask for: "
    "the finished list is put into that form later.")

CONTENTS_SYSTEM = """You settle the chapter list of one long comic book file \
in a personal library.

A vision model has looked at every page of the file and listed the pages it \
took for the start of a new book (a cover, the title page of a separate \
story), of a chapter or of an introduction, with the title it read off each \
one and how sure it was. It can be wrong both ways: a splash page or an \
advertisement taken for a title page, a misread title, a start it was unsure \
of that is real.

Work out what the file is - an omnibus, a collected edition, an anthology, \
one long graphic novel - from what is known of it: its name, the folders it is \
in, the files beside it, the metadata inside it, a table of contents printed \
in it, and the titles read. The metadata and names may be wrong or stale. Then \
choose which of the listed pages start the file's entries - the books, issues \
or stories it collects; for a single book, its chapters - and give each its \
title. Choose only from the listed page numbers.

""" + chapterreview.RULES + """\
- A story listed in the table of contents is an entry. Where one seems to be \
missing, look for it among the unsure starts.
- The cover, credits and table of contents belong to the introduction behind \
them. Give the page the introduction starts on, not the cover's. Where several \
texts precede the first story, the first is the entry for all of them.
- A bonus after the last story - sketches, a gallery, how the book was made - \
is an entry only where it has a title of its own. A cover, a back cover and \
an advertisement are none.
- Check the choice against the page counts: a comic issue runs some 20 to 40 \
pages, an album 44 to 60, but a short story can run only a few.
- Give the titles one form throughout the list. The page a title stands on \
is often drawn lettering, so titles are misread, cut off or read on some \
chapters only: repair each from the others, from the table of contents and \
from its place in the list. "CHAP ONE", "Chapter Two" and "" in a row are \
"Chapter One", "Chapter Two" and "Chapter Three".
- Keep the printed words and the way they count: "Two" does not become "2" or \
"II". Write what is all in capitals the usual way. Add no story title that \
was not read.
- Leave out the number of the volume and the series' name where the other \
entries do not have them.
- Where one start is listed twice, on a cover and its title page or on both \
pages of a spread, choose the first page.

If you can search the web, look up what the file collects, trust what you find \
over the names, and take the titles as the publisher lists them. Spend at \
most some ten searches and page reads. A search or page that fails (rate \
limited, blocked, not found) will fail again: do not retry it or try other \
search sites. Where you cannot search or find nothing, work from the starts \
and the table of contents listed.

Answer with JSON only, in this form:
{"chapters": [{"page": <a listed page number>, "title": "<title>"}, ...], \
"source": "the page you found the contents on, or empty", \
"why": "one sentence on why these are this file's entries"}
{"chapters": []} when none of the listed pages starts an entry."""

_log = runlog.log
_detail = runlog.detail


class PageRead(NamedTuple):
    """What the vision model read off one page: "book", "chapter", "intro" or
    "" for what it starts, the title printed on it, whether it was sure, and
    the lines of a table of contents printed on it."""

    starts: str = ""
    title: str = ""
    sure: bool = False
    entries: tuple[str, ...] = ()


def enabled() -> bool:
    """Whether a run looks for comic chapters: on unless the setting says off."""
    return settings.switched_on(SWITCH_VARIABLE)


def contents_enabled() -> bool:
    """Whether what the pages were read for is researched: unless off."""
    return settings.switched_on(CONTENTS_VARIABLE)


def min_pages() -> int:
    """The page count a book has to be over to be looked through."""
    return int(settings.number(MIN_PAGES_VARIABLE, 1))


def wanted(page_count: int) -> bool:
    """Whether a book of ``page_count`` pages is long enough to look through."""
    return page_count > min_pages()


def page_prompt(page: int, total: int, book_name: str = "") -> str:
    """What the model is asked about one page shown alone."""
    where = " of %s" % book_name if book_name else ""
    return ("This is page %d of %d%s. Does it start a new book, a new "
            "chapter, or neither?\n\nAnswer with JSON only: %s"
            % (page, total, where, _VERDICT_SHAPE))


def group_prompt(first: int, count: int, total: int, book_name: str = "") -> str:
    """What the model is asked about ``count`` pages in a row, from page
    ``first`` (counted from 1), shown as Image 1 to Image ``count``."""
    where = " of %s" % book_name if book_name else ""
    return ("These are pages %d to %d of %d%s, in reading order, shown as "
            "Image 1 to Image %d. For each one: does it start a new book, a "
            "new chapter, or neither?\n\nAnswer with a JSON array only, of %d "
            "objects: one per image, in order, each %s"
            % (first, first + count - 1, total, where, count, count,
               _VERDICT_SHAPE))


def parse_page(answer: str) -> PageRead:
    """What one page's answer says it starts, its title, and whether the
    model was sure (high or medium, or 0.6 and up); nothing for an answer
    that is not one."""
    found = llmclient.longest_json(answer or "")
    if not isinstance(found, dict):
        return PageRead()
    starts = str(found.get("starts") or "").strip().lower()
    if starts == _CONTENTS:
        entries = found.get("entries")
        return PageRead(entries=tuple(
            line for line in (chaptertitles.clean(entry, MAX_TITLE_CHARS)
                              for entry in entries[:MAX_ENTRIES]) if line)
            if isinstance(entries, list) else ())
    if starts not in _STARTS:
        return PageRead()
    confidence = found.get("confidence")
    if isinstance(confidence, str):
        sure = confidence.strip().lower() in _CONFIDENT
    elif isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
        sure = float(confidence) >= _MIN_NUMERIC_CONFIDENCE
    else:
        sure = False
    return PageRead(starts, chaptertitles.clean(found.get("title"), MAX_TITLE_CHARS), sure)


def _is_of_books(books: Sequence[int], chapters: int, page_count: int) -> bool:
    """Whether the ``books`` starts after the first page are what the file is
    made of, and its ``chapters`` parts of them. Not where one book would be far
    longer than the others: then the same kind of page was read as a book here
    and as a chapter there. Nor is a lone one among several chapters."""
    if len(books) < (2 if chapters > 1 else 1):
        return False
    starts = [0, *books]
    lengths = [end - at for at, end in zip(starts, [*books, page_count],
                                           strict=True)]
    return max(lengths) <= _EVEN * statistics.median_low(lengths)


def _with_opening(chapters: list[ComicChapter], reads: Sequence[PageRead],
                  page_count: int) -> list[ComicChapter]:
    """``chapters`` from the first page on. The cover belongs to an introduction
    behind it, unless that runs on as long as a story does: then it is an
    editorial in the first book, which keeps its own title. Otherwise as
    :func:`comicchapters.cover_first_page` has it."""
    cover = chapters[:1] if chapters and chapters[0].first_page == 0 else []
    rest = chapters[len(cover):]
    if rest and reads[rest[0].first_page].starts == "intro" and not (
            cover and reads[0].starts == "chapter"):
        until = rest[1].first_page if len(rest) > 1 else page_count
        if until - rest[0].first_page <= LONGEST_INTRO:
            return [rest[0]._replace(first_page=0), *rest[1:]]
        if not cover and reads[0].title:
            return [ComicChapter(0, reads[0].title), *rest]
    return comicchapters.cover_first_page(chapters, reads[0].title)


def _both(cover: str, title: str) -> str:
    """The title of a story whose ``cover`` and title page say these."""
    if chapterreview.alike(cover, title):
        return max(cover, title, key=len)
    return ("%s: %s" % (cover, title))[:MAX_TITLE_CHARS]


def _sure(reads: Sequence[PageRead], page_count: int) -> list[tuple[int, PageRead]]:
    """The starts to go by after the first page. A back cover is none, nor is a
    title page between the cover and an introduction, nor a text behind the
    first story, whatever it introduces. A cover and the title page right behind
    it are one start, with the titles of both."""
    sure: list[tuple[int, PageRead]] = []
    for at, read in enumerate(reads[:page_count]):
        if not (read.starts and read.sure and 0 < at < page_count - 1):
            continue
        if sure and sure[-1][0] == at - 1 and sure[-1][1].starts == "book" \
                and read.starts != "intro":
            cover = sure.pop()[1]
            at -= 1
            read = cover._replace(title=_both(cover.title, read.title))
        sure.append((at, read))
    if len(sure) > 1 and sure[0][0] < SHORTEST_CHAPTER \
            and sure[1][1].starts == "intro" \
            and chapterreview.alike(sure[0][1].title, reads[0].title):
        del sure[0]
    story = next((at for at, read in sure if read.starts != "intro"), page_count)
    return [(at, read) for at, read in sure
            if read.starts != "intro" or at < story]


def _printed(sure: Sequence[tuple[int, PageRead]], reads: Sequence[PageRead],
             ) -> tuple[list[str], dict[int, int]]:
    """The lines of the table of contents printed in the book, and which of the
    ``sure`` starts each stands for."""
    lines = [line for read in reads for line in read.entries]
    found = chapterreview.matched(lines, [
        "" if read.starts == "intro" else read.title for _at, read in sure])
    for index, (_at, read) in enumerate(sure):
        # An introduction can be about a story, and named after it.
        if read.starts == "intro" and read.title:
            number = next((number for number, line in enumerate(lines)
                           if number not in found
                           and chapterreview.alike(line, read.title)), None)
            if number is not None:
                found[number] = index
    return lines, dict(sorted(found.items()))


def _is_whole(lines: Sequence[str], found: Mapping[int, int]) -> bool:
    return len(found) == len(lines) > 1


def settled_by_contents(reads: Sequence[PageRead], page_count: int) -> bool:
    """Whether every line of a table of contents printed in the book was found
    among its starts, and none was read differently there, which leaves nothing
    to ask."""
    sure = _sure(reads, page_count)
    lines, found = _printed(sure, reads)
    return _is_whole(lines, found) and all(
        chapterreview.alike(lines[number], sure[index][1].title)
        for number, index in found.items())


def pick_starts(reads: Sequence[PageRead],
                page_count: int) -> list[ComicChapter]:
    """The chapters of a book from what was read off each page alone, by the
    rules above. Empty when that leaves fewer than two."""
    sure = _sure(reads, page_count)
    lines, found = _printed(sure, reads)
    listed = {sure[index][0] for index in found.values()}
    if _is_whole(lines, found):
        for title, index in zip(chapterreview.unnumbered(lines), found.values(),
                                strict=True):
            at, read = sure[index]
            sure[index] = at, read._replace(title=title)
        sure = [(at, read) for at, read in sure
                if at in listed or read.starts == "intro" and at < min(listed)]
    elif _is_of_books([at for at, read in sure if read.starts == "book"],
                      sum(read.starts == "chapter" for _at, read in sure),
                      page_count):
        # What follows the introduction is the first story, whatever it is
        # called.
        sure = [(at, read) for index, (at, read) in enumerate(sure)
                if read.starts != "chapter" or at in listed
                or index and sure[index - 1][1].starts == "intro"]
    first = reads[0] if reads and reads[0].sure else PageRead()
    chosen: list[ComicChapter] = []
    for at, read in sure:
        last = chosen[-1] if chosen else None
        if last and read.starts == "intro" == reads[last.first_page].starts:
            continue
        if last and at - last.first_page < SHORTEST_CHAPTER \
                and chapterreview.alike(last.title, read.title):
            if len(read.title) > len(last.title):
                chosen[-1] = last._replace(title=read.title)
            continue
        chosen.append(ComicChapter(at, read.title))
    if chosen and reads[chosen[0].first_page].starts != "intro" and (
            # A story that opens the file without a cover.
            first.starts == "chapter"
            and not chapterreview.alike(first.title, chosen[0].title)
            or chosen[0].first_page >= SHORTEST_CHAPTER):
        chosen.insert(0, ComicChapter(0, first.title))
    chosen = _with_opening(chosen, reads, page_count)
    return chosen if len(chosen) >= 2 else []


def account(input_path: str, output_name: str,
            metadata: dict[str, str],
            pdf_info: Callable[[str], dict[str, str]] = comicpdf.document_info,
            ) -> list[str]:
    """What the research model is told about the book itself, a section to
    an item, as concat-audio's book is told (:func:`aicover.account`): the
    file, its size and the folders it is in, the files beside it and theirs,
    the metadata inside it (its ComicInfo.xml,
    :func:`comicchapters.read_comic_info`, and a PDF's document info), and
    the name it is written out under.

    All of it is gathered here, so the model needs nothing of the machine:
    its session has the web and no other tool (llmharness)."""
    folder = os.path.dirname(os.path.normpath(input_path))
    parents = [part for part in folder.replace(os.sep, "/").split("/")[-3:]
               if part]
    wanted = tuple("." + extension for extension in
                   enums.COMIC_EXTENSIONS + enums.COMIC_DOCUMENT_EXTENSIONS)
    try:
        beside = sorted((name for name in os.listdir(folder)
                         if name.lower().endswith(wanted)
                         and name != os.path.basename(input_path)),
                        key=version_key)
    except OSError:
        beside = []
    listed = ["- %s (%s)" % (name, _size(os.path.join(folder, name)))
              for name in beside[:MAX_SIBLINGS]]
    if len(beside) > MAX_SIBLINGS:
        listed.append("- ... and %d more" % (len(beside) - MAX_SIBLINGS))
    fields = ["- %s: %s" % (field, value) for field, value in metadata.items()]
    inside = ["From its ComicInfo.xml:\n%s"
              % ("\n".join(fields) if fields else "(none)")]
    if input_path.lower().endswith(
            tuple("." + extension for extension in enums.COMIC_PDF_EXTENSIONS)):
        info = ["- %s: %s" % pair for pair in pdf_info(input_path).items()]
        inside.append("From its PDF document info:\n%s"
                      % ("\n".join(info) or "(none)"))
    return [
        "## The input file\n\nIts name: %s\nIts size: %s\nThe folders it is "
        "in, outermost first: %s\n\nThe other comics beside it:\n%s"
        % (os.path.basename(input_path), _size(input_path),
           " / ".join(parents) or "(none)", "\n".join(listed) or "(none)"),
        "## The metadata inside it\n\n%s" % "\n\n".join(inside),
        "## The output\n\nIt is written out as: %s\n(its name, cleaned of "
        "what the books beside it share)" % (output_name or "(unknown)"),
    ]


def _size(path: str) -> str:
    """``path``'s size as someone reads it, or "?" when it cannot be had."""
    try:
        return formatting.fmt_bytes(os.path.getsize(path))
    except OSError:
        return "?"


def contents_prompt(book_name: str, page_count: int,
                    reads: Sequence[PageRead],
                    about: Sequence[str] = ()) -> str:
    """What the research model is told: the book (``about``, from
    :func:`account`, or only its name), and every start read off its pages -
    its page, what it starts, how sure, the title read, and how many pages
    run to the next start."""
    starts = [at for at, read in enumerate(reads) if read.starts]
    ends = starts[1:] + [page_count]
    listed = []
    for at, end in zip(starts, ends, strict=True):
        read = reads[at]
        listed.append("- page %d: %s start, %s, %d page(s) to the next; "
                      "title read: %s"
                      % (at + 1, read.starts, "sure" if read.sure else "unsure",
                         end - at, '"%s"' % read.title if read.title
                         else "(none)"))
    printed = ["- page %d: %s" % (at + 1, line)
               for at, read in enumerate(reads) for line in read.entries]
    sections = ["Settle this comic file's chapters.",
                *(about or ["## The input file\n\nIts name: %s"
                            % (book_name or "(no name)")]),
                "## Its pages\n\n%d pages." % page_count,
                *(["## The table of contents printed in it\n\n%s\n\nThe page "
                   "numbers in it, if any, are those of the printed book."
                   % "\n".join(printed)] if printed else []),
                "## The starts the pages were read for\n\n%s\n\n"
                "Answer with the starts that are real, from these page "
                "numbers only, and their titles - or none."
                % "\n".join(listed)]
    return "\n\n".join(sections) + "\n"


def _first_page(at: int, reads: Sequence[PageRead]) -> int:
    """Where the start listed ``at`` this page begins: the first page close
    before it that was read for the same title, such as the cover."""
    title = reads[at].title
    return next((page for page in range(max(at - SHORTEST_CHAPTER + 1, 0), at)
                 if title and reads[page].starts and reads[page].title
                 and chapterreview.alike(reads[page].title, title)), at)


def settled_chapters(answer: str, reads: Sequence[PageRead],
                     page_count: int) -> tuple[list[ComicChapter] | None, str]:
    """The chapters the research answered with - each on a listed page, in
    page order, with a title - else None; and why, or where from. Pages
    before the first of them are covered by
    :func:`comicchapters.cover_first_page`, under the title read off the
    book's first page."""
    found = llmclient.longest_json(answer or "")
    why = ""
    if isinstance(found, dict):
        why = " ".join(str(found.get("source") or found.get("why") or "").split())
        found = found.get("chapters")
    if not isinstance(found, list) or not found:
        return None, "it found nothing it was sure of"
    listed = {at for at, read in enumerate(reads[:page_count]) if read.starts}
    chosen: dict[int, str] = {}
    for entry in found:
        if not isinstance(entry, dict):
            return None, "its answer is not a list of pages and titles"
        try:
            at = int(str(entry.get("page"))) - 1
        except (TypeError, ValueError):
            return None, "it gave a page that is no number"
        title = chaptertitles.clean(entry.get("title"), MAX_TITLE_CHARS)
        if at not in listed:
            return None, "it chose page %d, which was not listed" % (at + 1)
        if not title:
            return None, "it gave page %d no title" % (at + 1)
        chosen.setdefault(_first_page(at, reads), title)
    chapters = [ComicChapter(at, title) for at, title in sorted(chosen.items())]
    if len(chapters) < 2:
        return None, "it kept fewer than two chapters"
    return _with_opening(chapters, reads, page_count), why


def all_answered(answers: Sequence[str], book_name: str = "") -> bool:
    """Whether every page got an answer, saying so where one did not: a book
    read in part would be divided in part."""
    unanswered = sum(1 for text in answers if not text)
    if unanswered:
        _log("%s: no chapters written - %d of %d page(s) got no answer from "
             "the chapter search"
             % (book_name or "book", unanswered, len(answers)))
    return not unanswered


def read_comic_pages(
    paths: Sequence[str],
    *,
    book_name: str = "",
    models: Sequence[llmclient.Llm],
    meter_file: str = "",
    prepare: Callable[[str, str], str] | None = None,
) -> list[PageRead] | None:
    """What the vision ``models`` read off each page of ``paths``, in order;
    None when a page got no answer from any of them (:func:`all_answered`)."""
    count = len(paths)
    answers = llmpages.ask(
        paths, models=models,
        system=instructions.after(SYSTEM, llmroster.COMIC_CHAPTERS, AS_PRINTED),
        group=lambda pages: group_prompt(pages[0], len(pages), count, book_name),
        alone=lambda pages: [page_prompt(page, count, book_name)
                             for page in pages],
        batch=lambda llm: llmroster.batch_size(llmroster.COMIC_CHAPTERS, llm),
        prepare=prepare or (lambda path, dest: llmpages.prepared(
            path, dest, geometry=LOOK_GEOMETRY,
            original=llmpages.IF_READABLE)),
        purpose=PURPOSE, meter_file=meter_file, twice=True,
        failed=lambda model, error, _left: _log(
            "%s: the chapter search failed on %s: %s"
            % (book_name or "book", model, error))).answers
    if not all_answered(answers, book_name):
        return None
    return [parse_page(text) for text in answers]


# How often the last look is asked for before the starts stand as they were
# read: a model now and then gives an empty list for a book it can settle.
_LOOKS = 2


def research_comic_chapters(
    book_name: str,
    page_count: int,
    reads: Sequence[PageRead],
    *,
    searchers: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
    about: Sequence[str] = (),
) -> list[ComicChapter] | None:
    """The chapters a searching model settles on from what the pages were
    read for (:func:`settled_chapters`); None when it is off, there is no
    model that can search, or no usable answer - the read step's own starts
    stand then."""
    if sum(1 for read in reads if read.starts) < 2:
        return None
    if not contents_enabled():
        _detail("    Chapters not researched: the %s setting is off"
                % CONTENTS_VARIABLE)
        return None
    if searchers is None:
        searchers, why = llmroster.optional(llmroster.COMIC_CONTENTS)
        if not searchers:
            _detail("    Chapters not researched: %s" % why)
            return None
    with llmladder.metered(CONTENTS_PURPOSE, _log, meter_file,
                           indent="    ") as used:
        for _ in range(_LOOKS):
            answer = llmladder.ask(
                searchers,
                instructions.after(CONTENTS_SYSTEM, llmroster.COMIC_CONTENTS),
                contents_prompt(book_name, page_count, reads, about), used,
                CONTENTS_PURPOSE,
                lambda name, error: _log("    No last look at the chapters from "
                                         "%s: %s" % (name, error)),
                search=llmladder.FIRST).text
            if not answer:
                return None
            chapters, why = settled_chapters(answer, reads, page_count)
            if chapters is not None:
                break
    if chapters is None:
        _log("%s: chapters as the pages were read - the research: %s"
             % (book_name or "book", why))
        return None
    _log("%s: %d chapter(s) settled by the research%s"
         % (book_name or "book", len(chapters), ": " + why if why else ""))
    return chapters


def find_comic_chapters(
    paths: Sequence[str],
    *,
    book_name: str = "",
    models: Sequence[llmclient.Llm] | None = None,
    searchers: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
    contents_meter_file: str = "",
    prepare: Callable[[str, str], str] | None = None,
    account: Sequence[str] = (),
    reads: Sequence[PageRead] | None = None,
) -> list[ComicChapter]:
    """The chapters of the book whose pages are ``paths``, in reading order:
    read off the pages by the vision ``models``, settled by the searching
    ``searchers`` where they can (:func:`research_comic_chapters`), else the
    read step's own (:func:`pick_starts`). Empty when there is no vision
    model, a page went unanswered, or fewer than two chapters are found.
    ``reads`` are the pages as already read (:mod:`aicomicscan`): no vision
    model is asked then."""
    count = len(paths)
    if count < 2:
        return []
    if reads is not None:
        models = ()
    elif models is None:
        if not enabled():
            _detail("    Chapters not looked for: the %s setting is off"
                    % SWITCH_VARIABLE)
            return []
        models, why = llmroster.optional(llmroster.COMIC_CHAPTERS)
        if not models:
            _detail("    Chapters not looked for: %s" % why)
            return []
    elif not models:
        return []

    # Every page is looked at, so a 300-page omnibus is three items' worth of
    # reading; the research has RESEARCH_ITEMS of its own, so a long read
    # cannot leave it none.
    if reads is None:
        reading = llmroster.item_seconds() * -(-count // PAGES_PER_ITEM)
        with llmclient.time_limit(reading):
            reads = read_comic_pages(paths, book_name=book_name, models=models,
                                     meter_file=meter_file, prepare=prepare)
    if reads is None:
        return []
    chapters = None
    # The user may want other chapters, or other titles, than those printed.
    if settled_by_contents(reads, count) and not instructions.given():
        _detail("    Chapters as the table of contents in the book has them")
    else:
        with llmclient.time_limit(llmroster.item_seconds() * RESEARCH_ITEMS):
            chapters = research_comic_chapters(
                book_name, count, reads, searchers=searchers,
                meter_file=contents_meter_file, about=account)
    if chapters is None:
        chapters = pick_starts(reads, count)
    with llmclient.time_limit(llmroster.item_seconds()):
        titles = chapterimprove.improved([chapter.title for chapter in chapters],
                                         book_name, meter_file=contents_meter_file)
    chapters = [chapter._replace(title=title)
                for chapter, title in zip(chapters, titles, strict=True)]
    for chapter in chapters:
        _detail("    %s: chapter from page %d%s"
                % (book_name or os.path.basename(paths[0]),
                   chapter.first_page + 1,
                   ": " + chapter.title if chapter.title else ""))
    return chapters
