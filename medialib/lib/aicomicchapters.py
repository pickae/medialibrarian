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
            BOOK, a new CHAPTER, or neither, the title printed on it, and how
            sure it is (:data:`SWITCH_VARIABLE`). Where the book is checked
            for ads too, one look at each page answers both
            (:mod:`medialib.lib.aicomicscan`).
  research  the starts it read - sure or not - with their titles and how
            many pages each start runs, and what is known of the book
            (:func:`account`: its name and folders, the comics beside it,
            its ComicInfo.xml metadata, its cleaned name), handed to a model that
            can search the web (:data:`llmroster.COMIC_CONTENTS`), which finds
            out what the file collects and answers with the starts that are
            real and their published titles (:data:`CONTENTS_VARIABLE`). It
            answers with the page numbers it was given and no others, the way
            the recording's chapters are answered with the transcript's line
            ids: a start can be wrongly kept or left out, never put on a page
            nobody looked at. The question is put as concat-audio puts a
            book's table of contents (:func:`aicontents.ask_searching`),
            with :data:`RESEARCH_ITEMS` items' time to answer.

Where the research has no model, no answer or no usable one, the read step's
own starts are written (:func:`pick_starts`):

* only confident answers count;
* a book that turned out to hold several books keeps only those starts: the
  anthology's table of contents is its books, not every chapter of each;
* a start too close after the one before it (:data:`SHORTEST_CHAPTER`) is
  the same start - a cover and the title page behind it - and gives it its
  title if it had none;
* the first page always starts the first chapter.

Anything else going wrong - no vision model, a page left unanswered, fewer
than two starts - is no chapters, and the book is packaged as it would have
been.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from medialib.lib import (
    aicomicpage,
    aicontents,
    comicpdf,
    enums,
    formatting,
    llmbatch,
    llmclient,
    llmroster,
    modelmeter,
    runlog,
    safety,
    settings,
)
from medialib.lib.comicchapters import ComicChapter
from medialib.lib.versionsort import version_key

__all__ = ["SWITCH_VARIABLE", "CONTENTS_VARIABLE", "MIN_PAGES_VARIABLE",
           "PURPOSE", "CONTENTS_PURPOSE", "LOOK_GEOMETRY", "SHORTEST_CHAPTER",
           "SYSTEM", "CONTENTS_SYSTEM", "PageRead", "enabled",
           "contents_enabled", "min_pages", "wanted", "group_prompt",
           "page_prompt", "parse_page", "ask_of_pages", "all_answered",
           "read_comic_pages",
           "pick_starts",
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

# The fewest pages a chapter has. A start this close behind the one before is
# the same start seen twice: a cover, then an inside title page.
SHORTEST_CHAPTER = 4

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

# How many pages are made ready for looking at once.
_PREPARE_THREADS = 4

_STARTS = ("book", "chapter")
_CONFIDENT = frozenset(("high", "certain", "sure", "medium", "moderate"))
_MIN_NUMERIC_CONFIDENCE = 0.6

_VERDICT_SHAPE = (
    '{"starts": "book" | "chapter" | "no", '
    '"title": "<title printed on the page, or empty>", '
    '"confidence": "high" | "medium" | "low"}'
)

SYSTEM = (
    "You look through the pages of one long comic book file, which may be "
    "several comic books concatenated (an omnibus or anthology), and find "
    "the pages where something new starts.\n\n"
    'Answer "book" for a page that starts a new book: the front cover of an '
    "issue or volume, or the title page of a separate story by itself.\n"
    'Answer "chapter" for a page that starts a chapter or part inside a '
    'book: a chapter title page or splash ("Chapter 3", "Part Two", a '
    "story's title over its first page).\n"
    'Answer "no" for every other page: story pages that continue, back '
    "covers, credits, indexes, letters pages, advertisements, previews, "
    "pin-ups and blank pages.\n"
    "Give the title as printed on the page - with the series name, issue or "
    'volume number and story title where they are printed - or "" when there '
    "is none or it cannot be read. Do not invent one.\n\n"
    "Answer with JSON only. For one page:\n" + _VERDICT_SHAPE
    + "\nFor several pages, a JSON array of one such object per page, in order."
)

CONTENTS_SYSTEM = """You settle the chapter list of one long comic book file \
in a personal library. You can search the web and read pages.

A vision model has looked at every page of the file and listed the pages it \
took for the start of a new book (a cover, the title page of a separate \
story) or of a chapter, with the title it read off each one and how sure it \
was. It can be wrong both ways: a splash page or an advertisement taken for \
a title page, a misread title, a start it was unsure of that is real.

Find out what the file is - an omnibus, a collected edition, an anthology, \
one long graphic novel - and what it collects, from what is known of it: \
its name, the folders it is in, the files beside it, the metadata inside \
it, and the titles read. The metadata and names may be wrong or stale; \
trust what you find. Look up its contents. Then choose which of the listed pages \
start the file's entries - the books, issues or stories it collects; for a \
single book, its chapters - and give each its title as the collection or \
its publisher lists it. Choose only from the listed page numbers, and leave \
out a listed page that is not a start. Check the choice against the page \
counts: a comic issue runs some 20 to 40 pages. Where you cannot confirm \
what the file collects, answer with no chapters: the vision model's sure \
starts are then used as they are.

Spend at most some ten searches and page reads. A search or page that fails \
(rate limited, blocked, not found) will fail again: do not retry it or try \
other search sites, answer from what you have.

Answer with JSON only, in this form:
{"chapters": [{"page": <a listed page number>, "title": "<title>"}, ...], \
"source": "the page you found the contents on", \
"why": "one sentence on why these are this file's entries"}
{"chapters": []} when you found nothing you are sure of."""

_log = runlog.log
_detail = runlog.detail


class PageRead(NamedTuple):
    """What the vision model read off one page: "book", "chapter" or "" for
    what it starts, the title printed on it, and whether it was sure."""

    starts: str = ""
    title: str = ""
    sure: bool = False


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


def _clean_title(value) -> str:
    title = " ".join(str(value or "").split())
    return title if len(title) <= MAX_TITLE_CHARS else ""


def parse_page(answer: str) -> PageRead:
    """What one page's answer says it starts, its title, and whether the
    model was sure (high or medium, or 0.6 and up); nothing for an answer
    that is not one."""
    found = llmclient.longest_json(answer or "")
    if not isinstance(found, dict):
        return PageRead()
    starts = str(found.get("starts") or "").strip().lower()
    if starts not in _STARTS:
        return PageRead()
    confidence = found.get("confidence")
    if isinstance(confidence, str):
        sure = confidence.strip().lower() in _CONFIDENT
    elif isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
        sure = float(confidence) >= _MIN_NUMERIC_CONFIDENCE
    else:
        sure = False
    return PageRead(starts, _clean_title(found.get("title")), sure)


def pick_starts(reads: Sequence[PageRead],
                page_count: int) -> list[ComicChapter]:
    """The chapters of a book from what was read off each page, without the
    research: its sure book starts only when it holds more than one book,
    else its sure chapter starts; starts closer than
    :data:`SHORTEST_CHAPTER` merged; the first page always the first
    chapter's. Empty when that leaves fewer than two."""
    sure = [read if read.sure else PageRead() for read in reads[:page_count]]
    books = [at for at, read in enumerate(sure)
             if read.starts == "book" and at > 0]
    level = ("book",) if books else _STARTS
    chosen: list[ComicChapter] = [ComicChapter(0, "")]
    for at, read in enumerate(sure):
        if read.starts not in level and not (at == 0 and read.starts):
            continue
        last = chosen[-1]
        if at - last.first_page < SHORTEST_CHAPTER:
            if read.title and not last.title:
                chosen[-1] = last._replace(title=read.title)
            continue
        chosen.append(ComicChapter(at, read.title))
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
                   enums.COMIC_EXTENSIONS + enums.COMIC_PDF_EXTENSIONS)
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
    sections = ["Settle this comic file's chapters.",
                *(about or ["## The input file\n\nIts name: %s"
                            % (book_name or "(no name)")]),
                "## Its pages\n\n%d pages." % page_count,
                "## The starts the pages were read for\n\n%s\n\n"
                "Answer with the starts that are real, from these page "
                "numbers only, and their titles - or none."
                % "\n".join(listed)]
    return "\n\n".join(sections) + "\n"


def settled_chapters(answer: str, reads: Sequence[PageRead],
                     page_count: int) -> tuple[list[ComicChapter] | None, str]:
    """The chapters the research answered with - each on a listed page, in
    page order, with a title - else None; and why, or where from. A first
    chapter on a later page is moved to the first: no page is left before
    every chapter."""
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
        title = _clean_title(entry.get("title"))
        if at not in listed:
            return None, "it chose page %d, which was not listed" % (at + 1)
        if not title:
            return None, "it gave page %d no title" % (at + 1)
        chosen.setdefault(at, title)
    chapters = [ComicChapter(at, title) for at, title in sorted(chosen.items())]
    if len(chapters) < 2:
        return None, "it kept fewer than two chapters"
    if chapters[0].first_page != 0:
        chapters[0] = chapters[0]._replace(first_page=0)
    return chapters, why


def ask_of_pages(
    paths: Sequence[str],
    *,
    models: Sequence[llmclient.Llm],
    system: str,
    group: Callable[[Sequence[int]], str],
    alone: Callable[[int], str],
    batch: Callable[[llmclient.Llm], int],
    prepare: Callable[[str, str], str],
    purpose: str,
    failed: str,
    meter_file: str = "",
) -> list[str]:
    """The vision ``models``' answer about each page of ``paths``, in order,
    "" for a page none of them answered. ``batch`` pages are shown a request,
    asked about with ``group`` of their page numbers (counted from 1), or
    ``alone`` of one, as many requests at once as the model takes
    (:meth:`llmclient.Llm.lanes`). A page one model did not answer is asked of the next.
    ``failed`` is said, with the model's name and the error, of one that
    fails; the requests are counted under ``purpose``."""
    count = len(paths)
    dests = [path + ".look.jpg" for path in paths]
    pictures = [""] * count
    answers: list[str] = [""] * count
    tally, spans = modelmeter.Tally(), modelmeter.Spans()
    try:
        for llm in models:
            pending = [at for at in range(count) if not answers[at]]
            if not pending:
                break
            try:
                with llm.serving(_detail) as bound:
                    # The server may hold another model than the roster says.
                    if not bound.sees_images():
                        _detail("    %s does not see pictures"
                                % (bound.model or llm.name))
                        continue
                    todo = [at for at in pending if not pictures[at]]
                    with ThreadPoolExecutor(_PREPARE_THREADS) as pool:
                        for at, picture in zip(todo, pool.map(
                                lambda at: prepare(paths[at], dests[at]), todo),
                                strict=True):
                            pictures[at] = picture
                    asked = [at for at in pending if pictures[at]]

                    def ask(some: Sequence[int],
                            bound: llmclient.Llm = bound) -> None:
                        with spans.timing():
                            found = bound.ask_pictures(
                                system,
                                group([at + 1 for at in some]),
                                [alone(at + 1) for at in some],
                                [pictures[at] for at in some],
                                tally,
                                objects=True,
                            )
                        for at, text in zip(some, found, strict=True):
                            if text:
                                answers[at] = text

                    llmclient.at_once(llmbatch.split(asked, batch(bound)),
                                      ask, bound.lanes())
            except llmclient.LlmError as error:
                _log(failed % (llm.name, error))
    finally:
        for path, dest, picture in zip(paths, dests, pictures, strict=True):
            if dest != path:
                safety.remove_quietly(dest)
            if picture and picture not in (path, dest):
                safety.remove_quietly(picture)
        if tally.requests:
            _detail("    " + modelmeter.rate_line(purpose, spans.seconds, tally))
        if meter_file and tally.requests:
            modelmeter.record(meter_file, spans, tally)
    return answers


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
    answers = ask_of_pages(
        paths, models=models, system=SYSTEM,
        group=lambda pages: group_prompt(pages[0], len(pages), count, book_name),
        alone=lambda page: page_prompt(page, count, book_name),
        batch=lambda llm: llmroster.batch_size(llmroster.COMIC_CHAPTERS, llm),
        prepare=prepare or (lambda path, dest: aicomicpage._for_looking(
            path, dest, LOOK_GEOMETRY)),
        purpose=PURPOSE, meter_file=meter_file,
        failed="%s: the chapter search failed on %%s: %%s"
               % (book_name or "book").replace("%", "%%"))
    if not all_answered(answers, book_name):
        return None
    return [parse_page(text) for text in answers]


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
    answer = aicontents.ask_searching(
        searchers, CONTENTS_PURPOSE, CONTENTS_SYSTEM,
        contents_prompt(book_name, page_count, reads, about),
        meter_file=meter_file,
        failed="    No chapter research from %s: %s")
    if not answer:
        return None
    chapters, why = settled_chapters(answer, reads, page_count)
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
    with llmclient.time_limit(llmroster.item_seconds() * RESEARCH_ITEMS):
        chapters = research_comic_chapters(
            book_name, count, reads, searchers=searchers,
            meter_file=contents_meter_file, about=account)
    if chapters is None:
        chapters = pick_starts(reads, count)
    for chapter in chapters:
        _detail("    %s: chapter from page %d%s"
                % (book_name or os.path.basename(paths[0]),
                   chapter.first_page + 1,
                   ": " + chapter.title if chapter.title else ""))
    return chapters
