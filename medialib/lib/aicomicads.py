"""Detecting advertisement and promotional pages in a comic book before
:mod:`medialib.cli.convert_comics` packages it.

Asked only under ``-A`` when a vision model is configured (the
:data:`llmroster.COMIC_ADS` task, needing ``vision`` and leaning ``light``)
and :data:`SWITCH_VARIABLE` (``comicAdsLlm``) is on. Every page of the book
is shown in reading order in batches of up to ``comicAdsBatch`` pages
(:func:`llmroster.batch_size`, lowered for a small context window), together
with its page range out of the book's total page count and, when the book
carries chapters, how the batch overlaps those chapters.

* Only a confident ``"ad"`` verdict (``"high"`` or ``"medium"`` confidence,
  or numeric confidence >= 0.6) marks a page for removal.
* ``"book"``, ``"unsure"``, ``"low"`` or missing confidence, malformed JSON,
  an image that cannot be rendered, or :class:`llmclient.LlmError` keeps the
  page.
* A batch whose answer is not a JSON array of one verdict object per image is
  asked again a page at a time; a page still unanswered is asked of the next
  model in the ladder.

What the model was asked is counted (:mod:`medialib.lib.modelmeter`) and
recorded for the run's closing total when ``meter_file`` is given.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from medialib.lib import (
    aiads,
    llmbatch,
    llmclient,
    llmroster,
    modelmeter,
    runlog,
    safety,
    settings,
)
from medialib.lib.comicchapters import ComicChapter

__all__ = [
    "SWITCH_VARIABLE",
    "PURPOSE",
    "LOOK_GEOMETRY",
    "PAGES_PER_ITEM",
    "SYSTEM",
    "enabled",
    "resolve_models",
    "chapter_overlap",
    "page_prompt",
    "group_prompt",
    "parse_verdict",
    "are_ads",
]

# Whether comic pages are checked for ads at all: on unless set to off (and
# asked only under -A either way).
SWITCH_VARIABLE = "comicAdsLlm"

# What the model's requests are counted under in modelmeter.
PURPOSE = "comic-ads"

# Sharp enough to read small cover thumbnails, promotional text, URLs and
# release-group banners while keeping vision token usage modest.
LOOK_GEOMETRY = aiads.LOOK_GEOMETRY

# The ad check is given one item's time (llmItemSeconds) for every this many
# pages so long omnibuses are not cut off partway through.
PAGES_PER_ITEM = 100

_PREPARE_THREADS = 4

_VERDICT_SHAPE = aiads.VERDICT_SHAPE

# The pages of a book that look most like a promotion of other books and are
# its own. Told to every check of a comic's pages for ads.
OWN_PAGES = (
    "this book's own covers, however many share a page: a cover gallery, "
    "variant or alternative covers (often captioned with an issue number and "
    "the cover artist), and the original covers of the issues or stories it "
    "collects",
    "this book's own back cover, also when it carries a blurb, press quotes, "
    "a price, an ISBN or barcode, the publisher's logo, or small covers of "
    "the stories collected in this book - only a back cover given over to "
    "OTHER volumes or titles is an ad",
    "a page of comic panels, also with a line or banner in its margin naming "
    "another book or the next issue: judge the page by its panels",
)

SYSTEM = aiads.system_prompt(
    role=(
        "You inspect pages from a comic book, shown in reading order, and "
        "decide whether each page is an advertisement or promotional junk "
        'page to remove ("ad") or real content belonging to this comic book '
        '("book").'
    ),
    keep_items=(
        "this book's own front cover",
        *OWN_PAGES,
        "story panels, artwork, splash pages, chapter or part openers, title "
        "and half-title pages, table of contents, credits/copyright/colophon "
        "pages for this book, letters pages, and sketches or pin-ups that "
        "belong to this book",
    ),
    batch_note=True,
)

_log = runlog.log
_detail = runlog.detail


def enabled() -> bool:
    """Whether a run checks comic pages for ads: on unless the setting says
    off."""
    return settings.switched_on(SWITCH_VARIABLE)


def resolve_models() -> list[llmclient.Llm]:
    """Configured vision models for :data:`llmroster.COMIC_ADS`, or an empty
    list when :data:`SWITCH_VARIABLE` is off or no vision model exists."""
    if not enabled():
        return []
    models, _why = llmroster.optional(llmroster.COMIC_ADS)
    return list(models)


def _format_number_run(numbers: Sequence[int], singular: str, plural: str) -> str:
    """``page 5`` / ``pages 1-8`` / ``pages 3, 6, 8``."""
    if len(numbers) == 1:
        return "%s %d" % (singular, numbers[0])
    if list(numbers) == list(range(numbers[0], numbers[0] + len(numbers))):
        return "%s %d-%d" % (plural, numbers[0], numbers[-1])
    return "%s %s" % (plural, ", ".join(str(n) for n in numbers))


def _chapter_ranges(
    total: int, chapters: Sequence[ComicChapter],
) -> list[tuple[int, str, int, int]]:
    """1-based ``(chapter_number, title, start_page, end_page)`` tuples for
    ``chapters`` over a book of ``total`` pages."""
    if total <= 0 or not chapters:
        return []
    by_start: dict[int, ComicChapter] = {}
    for chapter in chapters:
        if 0 <= chapter.first_page < total:
            by_start.setdefault(chapter.first_page, chapter)
    ordered = [by_start[start] for start in sorted(by_start)]
    if not ordered:
        return []
    ranges: list[tuple[int, str, int, int]] = []
    for index, chapter in enumerate(ordered):
        start = chapter.first_page + 1
        end = ordered[index + 1].first_page if index + 1 < len(ordered) else total
        ranges.append((index + 1, chapter.title.strip(), start, end))
    return ranges


def chapter_overlap(
    pages: Sequence[int],
    total: int,
    chapters: Sequence[ComicChapter],
) -> str:
    """Human-readable summary of how the 1-based ``pages`` selection overlaps
    ``chapters`` (0-based :class:`ComicChapter` starts) in a ``total``-page
    book, or ``""`` when there are no chapters or no overlap."""
    ranges = _chapter_ranges(total, chapters)
    if not ranges or not pages:
        return ""
    chapter_count = len(ranges)
    overlaps: list[tuple[int, str, int, int, list[int], list[int]]] = []
    for number, title, ch_start, ch_end in ranges:
        matched_pages: list[int] = []
        matched_images: list[int] = []
        for img_num, page_num in enumerate(pages, 1):
            if ch_start <= page_num <= ch_end:
                matched_pages.append(page_num)
                matched_images.append(img_num)
        if matched_pages:
            overlaps.append(
                (number, title, ch_start, ch_end, matched_pages, matched_images)
            )
    if not overlaps:
        return ""

    if len(pages) == 1:
        number, title, ch_start, ch_end, matched_pages, _imgs = overlaps[0]
        label = 'Chapter %d "%s"' % (number, title) if title else "Chapter %d" % number
        end_note = "; end of this chapter" if matched_pages[0] == ch_end else ""
        return (
            "This book has %d chapters: page %d is in %s (pages %d-%d%s)."
            % (chapter_count, matched_pages[0], label, ch_start, ch_end, end_note)
        )

    lines = [
        "This book has %d chapters; this page selection overlaps them as follows:"
        % chapter_count
    ]
    for number, title, ch_start, ch_end, matched_pages, matched_images in overlaps:
        label = 'Chapter %d "%s"' % (number, title) if title else "Chapter %d" % number
        page_span = _format_number_run(matched_pages, "page", "pages")
        img_span = _format_number_run(matched_images, "Image", "Images")
        end_note = (
            "; includes the end of this chapter"
            if ch_end in matched_pages else ""
        )
        lines.append(
            "- %s (%s): %s (pages %d-%d%s)"
            % (page_span, img_span, label, ch_start, ch_end, end_note)
        )
    return "\n".join(lines)


def page_prompt(
    page: int,
    total: int,
    book_name: str = "",
    chapters: Sequence[ComicChapter] = (),
) -> str:
    """What the vision model is asked about a single comic page."""
    where = " of %s" % book_name if book_name else ""
    sections = ["You are looking at page %d out of a total %d%s."
                % (page, total, where)]
    overlap = chapter_overlap([page], total, chapters)
    if overlap:
        sections.append(overlap)
    sections.append(
        'Decide whether this page is an advertisement or promotional page to '
        'remove ("ad") or real comic-book content to keep ("book"). Look '
        "extra closely if this page is towards the end of the book or a "
        "chapter."
    )
    sections.append("Answer with JSON only: %s" % _VERDICT_SHAPE)
    return "\n\n".join(sections)


def group_prompt(
    pages: Sequence[int],
    total: int,
    book_name: str = "",
    chapters: Sequence[ComicChapter] = (),
) -> str:
    """What the vision model is asked about ``pages`` (1-based page numbers
    in reading order) shown as Image 1 to Image ``len(pages)``."""
    count = len(pages)
    where = " of %s" % book_name if book_name else ""
    page_span = _format_number_run(pages, "page", "pages")
    sections = [
        "You are looking at %s in that order out of a total %d%s, shown as "
        "Image 1 to Image %d." % (page_span, total, where, count)
    ]
    overlap = chapter_overlap(pages, total, chapters)
    if overlap:
        sections.append(overlap)
    sections.append(
        'For each image, decide whether it is an advertisement or promotional '
        'page to remove ("ad") or real comic-book content to keep ("book"). '
        "Look extra closely at pages towards the end of the book or the end "
        "of a chapter, and watch for series-overview pages with small cover "
        "thumbnails as well as unofficial distributor/scanlator pages with a "
        "different color scheme or art style."
    )
    sections.append(
        "Answer with a JSON array only, of %d objects: one per image, in "
        "order, each %s" % (count, _VERDICT_SHAPE)
    )
    return "\n\n".join(sections)


def parse_verdict(answer: str) -> tuple[bool, str]:
    """``(should_drop, reason)`` parsed from the model's answer via
    :func:`aiads.parse_verdict`.

    Returns ``(True, why)`` for an ``"ad"`` verdict with ``"high"`` or
    ``"medium"`` confidence. ``"book"``, ``"unsure"``, ``"low"`` confidence,
    and malformed or missing JSON return ``(False, reason)`` so the page is
    kept.
    """
    verdict = aiads.parse_verdict(answer)
    if verdict is None:
        return False, "unparseable model answer"
    if aiads.should_drop(verdict, allow_medium=True):
        return True, verdict.why or "advertisement page"
    if verdict.verdict == "ad":
        detail = "not confident enough to drop (%s)" % verdict.confidence
        return False, ("%s: %s" % (detail, verdict.why)) if verdict.why else detail
    default = "book content" if verdict.verdict == "book" else "model unsure"
    return False, verdict.why or default


def are_ads(
    paths: Sequence[str],
    *,
    book_name: str = "",
    page_names: Sequence[str] | None = None,
    chapters: Sequence[ComicChapter] = (),
    models: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
    prepare: Callable[[str, str], str] | None = None,
) -> list[bool]:
    """Whether each page of ``paths`` (in reading order) is a confirmed
    advertisement page to remove.

    Pages are shown in batches of :func:`llmroster.batch_size` with their
    1-based page range out of ``len(paths)`` and any chapter overlap. A batch
    whose answer is not an array of one verdict object per page is asked again
    a page at a time; a page still unanswered is asked of the next model.
    """
    prepare = prepare or (
        lambda path, dest: aiads.prepare_for_looking(
            path, dest, geometry=LOOK_GEOMETRY, fallback_to_source=False
        )
    )
    count = len(paths)
    verdicts: list[bool] = [False] * count
    if not count:
        return verdicts
    if not enabled():
        _detail("    Comic pages not checked for ads: the %s setting is off"
                % SWITCH_VARIABLE)
        return verdicts
    if models is None:
        models, why = llmroster.optional(llmroster.COMIC_ADS)
        if not models:
            _detail("    Comic pages not checked for ads: %s" % why)
            return verdicts
    elif not models:
        return verdicts

    names = (
        list(page_names)
        if page_names is not None
        else [os.path.basename(path) for path in paths]
    )
    labels = [
        "%s: %s" % (book_name, name) if book_name and name
        else name or os.path.basename(path)
        for path, name in zip(paths, names, strict=True)
    ]
    dests = [path + ".ad.jpg" for path in paths]
    pictures = [""] * count
    answers = [""] * count
    unrenderable = [False] * count
    tally, spans = modelmeter.Tally(), modelmeter.Spans()
    try:
        for llm in models:
            pending = [
                at for at in range(count)
                if not unrenderable[at] and not answers[at]
            ]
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
                    if todo:
                        with ThreadPoolExecutor(_PREPARE_THREADS) as pool:
                            for at, picture in zip(
                                todo,
                                pool.map(
                                    lambda at: prepare(paths[at], dests[at]),
                                    todo,
                                ),
                                strict=True,
                            ):
                                if picture:
                                    pictures[at] = picture
                                else:
                                    unrenderable[at] = True
                                    _log(
                                        "%s: kept page (could not render image "
                                        "for ad-check vision model)"
                                        % labels[at]
                                    )
                    asked = [at for at in pending if pictures[at]]

                    def ask(group: Sequence[int],
                            bound: llmclient.Llm = bound,
                            name: str = llm.name) -> None:
                        page_nums = [at + 1 for at in group]
                        with spans.timing():
                            found = bound.ask_pictures(
                                SYSTEM,
                                group_prompt(page_nums, count, book_name, chapters),
                                [
                                    page_prompt(num, count, book_name, chapters)
                                    for num in page_nums
                                ],
                                [pictures[at] for at in group],
                                tally,
                                objects=True,
                            )
                        for at, text in zip(group, found, strict=True):
                            if text:
                                answers[at] = text
                            else:
                                _log("%s: ad check failed on %s: no answer"
                                     % (labels[at], name))

                    llmclient.at_once(
                        llmbatch.split(asked, llmroster.batch_size(
                            llmroster.COMIC_ADS, bound)),
                        ask, bound.lanes())
            except llmclient.LlmError as error:
                _log("%s: ad check failed on %s: %s"
                     % (book_name or "book", llm.name, error))
    finally:
        for path, dest, picture in zip(paths, dests, pictures, strict=True):
            if dest != path:
                safety.remove_quietly(dest)
            if picture and picture not in (path, dest):
                safety.remove_quietly(picture)
        if tally.requests:
            _detail("    " + modelmeter.rate_line(PURPOSE, spans.seconds, tally))
        if meter_file and tally.requests:
            modelmeter.record(meter_file, spans, tally)

    for at in range(count):
        if not answers[at]:
            continue
        is_ad, why = parse_verdict(answers[at])
        if is_ad:
            _log("%s: dropped ad (%s)" % (labels[at], why))
            verdicts[at] = True
        else:
            _detail("    %s: kept page (%s)" % (labels[at], why))
    return verdicts
