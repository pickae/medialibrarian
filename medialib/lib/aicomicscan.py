"""Looking at a long comic's pages once for both its ads and its chapters,
for :mod:`medialib.cli.convert_comics` where a run asks for both.

The ad check (:mod:`medialib.lib.aicomicads`) and the read step of the chapter
search (:mod:`medialib.lib.aicomicchapters`) each show a vision model every
page. A page is one thing only - an advertisement, the start of a book or
chapter, or neither - so one request can ask for it, at little more than the
ad check costs alone. Each is still asked by itself where only it applies: a
run without the other, a short book, or one that arrived with its chapters.

The pages are shown as the ad check shows them (its geometry is the larger,
for small print), to its models, and a request holds no more pages than either
task's setting allows. The answers are taken by the two modules' own rules:

* only a confident "ad" removes a page (:func:`aiads.to_drop`), and a page
  with no answer is kept;
* a start is sure or unsure as :func:`aicomicchapters.parse_page` reads it,
  and a page with no answer from any model leaves the book without chapters.

The requests are counted with the ad check's.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import NamedTuple

from medialib.lib import (
    aiads,
    aicomicads,
    aicomicchapters,
    instructions,
    llmclient,
    llmpages,
    llmroster,
    runlog,
)
from medialib.lib.aicomicchapters import PageRead

__all__ = ["PURPOSE", "SYSTEM", "Scan", "group_prompt", "page_prompt",
           "parse_page", "scan_pages"]

# What the requests are counted under in modelmeter.
PURPOSE = "comic-ads+chapters"

_SHAPE = (
    '{"page": "ad" | "book" | "chapter" | "intro" | "contents" | "story", '
    '"title": "<for book, chapter or intro: the title printed on the page, or empty>", '
    '"confidence": "high" | "medium" | "low", '
    '"why": "<for ad: what it promotes, in a few words; else empty>"}'
)

_TOLD = aiads.layers(aicomicads.KIND)

SYSTEM = "\n\n".join((
    "You look through the pages of one long comic book file, in reading "
    "order. It may be several comic books concatenated (an omnibus or "
    "anthology). For each page, say what it is.",
    'Answer "book" for a page that starts a new book: the front cover of an '
    "issue or volume, or the title page of a separate story by itself.",
    'Answer "chapter" for a page that starts a chapter or part inside a '
    'book: a chapter title page or splash ("Chapter 3", "Part Two", a '
    "story's title over its first page).",
    aicomicchapters.INTRO_HINT,
    aicomicchapters.CONTENTS_HINT,
    aicomicchapters.SHAPE_HINT,
    aiads.listed(
        'Answer "ad" for advertising or promotional material that is not part of '
        "this work's own content, to be removed:", (
            *_TOLD.ads,
            "a page that only lists other publications by the same authors or "
            "publisher, with or without pictures")),
    'Answer "story" for every other page: story pages that continue, '
    "credits and copyright pages, letters pages, sketches, "
    "pin-ups and blank pages.",
    aiads.listed("These belong to the work and are never ads:", _TOLD.keep),
    aiads.listed("Where to look closely for ads:", _TOLD.position),
    aiads.listed("Before you call a page an ad:", _TOLD.safety),
    "Give the title of a start as printed on the page - with the series "
    "name, issue or volume number and story title where they are printed - "
    'or "" when there is none or it cannot be read. Do not invent one.',
    "Answer with JSON only. For one page:\n" + _SHAPE
    + "\nFor several pages, a JSON array of one such object per page, in order.\n"
    + aicomicchapters.ENTRIES_SHAPE,
))


# What the user's instructions, which are for the chapters, have no say in.
_NOT_ADS = (
    "The user's instructions are about where chapters start. Whether a page is "
    "an ad is decided without them: a page is no ad because they leave it out, "
    "and an ad stays one.")


class Scan(NamedTuple):
    """What one look at a book's pages found: the verdict on each as an ad,
    and what each starts - None when a page went unanswered."""

    verdicts: list[aiads.Verdict | None]
    reads: list[PageRead] | None


def page_prompt(page: int, total: int, book_name: str = "") -> str:
    """What the model is asked about one page shown alone."""
    where = " of %s" % book_name if book_name else ""
    return ("This is page %d of %d%s. Is it an ad, the start of a new book or "
            "chapter, or a story page?\n\nAnswer with JSON only: %s"
            % (page, total, where, _SHAPE))


def group_prompt(pages: Sequence[int], total: int, book_name: str = "") -> str:
    """What the model is asked about ``pages`` (counted from 1), shown as
    Image 1 to Image ``len(pages)``."""
    where = " of %s" % book_name if book_name else ""
    return ("These are %s of %d%s, in reading order, shown as Image 1 to "
            "Image %d. For each one: is it an ad, the start of a new book or "
            "chapter, or a story page?\n\nAnswer with a JSON array only, of "
            "%d objects: one per image, in order, each %s"
            % (llmpages.span(pages), total,
               where, len(pages), len(pages), _SHAPE))


def parse_page(answer: str) -> tuple[aiads.Verdict | None, PageRead]:
    """The verdict on one page as an ad, None for a page that is not said to be
    one, and what the page starts."""
    found = llmclient.longest_json(answer or "")
    if not isinstance(found, dict):
        return None, PageRead()
    kind = str(found.get("page") or "").strip().lower()
    if kind == "ad":
        return aiads.parse_verdict(
            json.dumps({**found, "verdict": "ad"})), PageRead()
    return None, aicomicchapters.parse_page(
        json.dumps({**found, "starts": kind}))


def scan_pages(
    paths: Sequence[str],
    *,
    book_name: str = "",
    models: Sequence[llmclient.Llm],
    meter_file: str = "",
    prepare: Callable[[str, str], str] | None = None,
) -> Scan:
    """The verdict on each page of ``paths`` (in reading order), and what each
    starts, from one look at each by the vision ``models``."""
    count = len(paths)
    answers = llmpages.ask(
        paths, models=models,
        system=instructions.after(
            SYSTEM, llmroster.COMIC_CHAPTERS,
            _NOT_ADS + " " + aicomicchapters.AS_PRINTED),
        group=lambda pages: group_prompt(pages, count, book_name),
        alone=lambda pages: [page_prompt(page, count, book_name)
                             for page in pages],
        batch=lambda llm: min(
            llmroster.batch_size(llmroster.COMIC_ADS, llm),
            llmroster.batch_size(llmroster.COMIC_CHAPTERS, llm)),
        prepare=prepare or (lambda path, dest: llmpages.prepared(
            path, dest, geometry=aicomicads.LOOK_GEOMETRY,
            original=llmpages.NEVER)),
        purpose=PURPOSE, meter_file=meter_file, twice=True,
        failed=lambda model, error, _left: runlog.log(
            "%s: the ad and chapter check failed on %s: %s"
            % (book_name or "book", model, error))).answers
    pages = [parse_page(answer) for answer in answers]
    whole = aicomicchapters.all_answered(answers, book_name)
    return Scan([verdict for verdict, _read in pages],
                [read for _verdict, read in pages] if whole else None)
