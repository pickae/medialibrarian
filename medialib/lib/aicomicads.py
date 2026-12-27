"""What is particular to a comic book when its pages are checked for ads
(:mod:`medialib.lib.aiads`), before :mod:`medialib.cli.convert_comics` packages
it: the pages that look like a promotion of other books and are its own, and
where each page stands in the book's chapters.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from medialib.lib import (
    aiads,
    llmclient,
    llmpages,
    llmroster,
)
from medialib.lib.comicchapters import ComicChapter

__all__ = [
    "KIND",
    "LOOK_GEOMETRY",
    "PAGES_PER_ITEM",
    "chapter_overlap",
    "verdicts",
]

# Sharp enough to read small cover thumbnails, promotional text, URLs and
# release-group banners while keeping vision token usage modest.
LOOK_GEOMETRY = llmpages.LOOK_GEOMETRY

# The ad check is given one item's time (llmItemSeconds) for every this many
# pages so long omnibuses are not cut off partway through.
PAGES_PER_ITEM = 100

# Whether a model is asked at all: on unless set to off.
SWITCH_VARIABLE = "comicAdsLlm"

KIND = aiads.Kind(
    task=llmroster.COMIC_ADS,
    switch=SWITCH_VARIABLE,
    purpose="comic-ads",
    what="comic book",
    unit="page",
    role=(
        "You inspect pages from a comic book, shown in reading order, and "
        "decide whether each page is an advertisement or promotional junk "
        "page to remove, or real content belonging to this comic book."
    ),
    keep=(
        "character profiles, guides to the story's world, a summary of the "
        "story so far, a chronology, credits, an interview or a letter from the "
        "author, also when a strip, box or row of covers on the same page sells "
        "other books with prices or lists the volumes published",
        "the book's covers however many share a page: a cover gallery, variant "
        "or alternative covers (often captioned with an issue number and the "
        "cover artist), the original covers of the issues or stories it "
        "collects, and small covers of the stories collected in it on its back "
        "cover",
        "the cover art of a volume or chapter collected in this book, also in "
        "the middle of it: a full-page picture with the series' name on it and "
        "nothing else to sell is not an ad",
        "bonus pages between or after the chapters: character designs, drawings "
        "or designs sent in by readers and the artist's versions of them, "
        "drawings by guest artists that congratulate the author, short joke "
        "comics, and the author's notes, also when they mention a film, a game "
        "or another series",
        "a page of comic panels that continues the story, also with a line or "
        "banner in its margin naming another book or the next issue",
        "story panels, artwork, splash pages, chapter or part openers, letters "
        "pages, and sketches or pin-ups that belong to this book",
    ),
    ads=(
        "an announcement of the next volume: a teaser text, its cover, or a "
        'collage of panels from it under a line such as "in the next volume" or '
        "a release date",
        'the publisher\'s standard notice on how to read the book ("Stop! This '
        'is the last page", reading from right to left, how to use the e-book), '
        "which is the same in all its books",
        "scanlator credits and release-group banners",
    ),
    position=(
        "in a collected edition, also towards the end of each chapter or issue",
    ),
    safety=(
        "content means the story, its characters, its world or its makers",
    ),
    allow_medium=True,
)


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
        page_span = llmpages.span(matched_pages)
        img_span = llmpages.span(matched_images, "Image", "Images")
        end_note = (
            "; includes the end of this chapter"
            if ch_end in matched_pages else ""
        )
        lines.append(
            "- %s (%s): %s (pages %d-%d%s)"
            % (page_span, img_span, label, ch_start, ch_end, end_note)
        )
    return "\n".join(lines)


def verdicts(
    paths: Sequence[str],
    *,
    book_name: str = "",
    chapters: Sequence[ComicChapter] = (),
    models: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
    prepare: Callable[[str, str], str] | None = None,
) -> list[aiads.Verdict | None]:
    """The verdict on each page of a book, ``paths`` in reading order."""
    return aiads.judge(
        paths, KIND, name=book_name, models=models, meter_file=meter_file,
        prepare=prepare, context=lambda numbers: chapter_overlap(
            numbers, len(paths), chapters)).verdicts
