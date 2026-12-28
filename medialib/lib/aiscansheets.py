"""Asking a vision model whether a scanned sheet shows two facing pages, where
the sheet itself leaves that open (:mod:`medialib.lib.scansheets`)."""

from __future__ import annotations

from collections.abc import Sequence

from medialib.lib import llmclient, llmpages, llmroster, modelmeter, runlog

__all__ = ["SYSTEM", "facing_pages", "says_two"]

PURPOSE = "scan-sheets"

_SHAPE = ('{"shows": "two pages" | "one page" | "unsure", '
          '"why": "<one short sentence>"}')

SYSTEM = (
    "You look at a sheet of a scanned document that is wider than high and "
    "has an empty band down its middle. Decide whether it shows two facing "
    "pages, as an open book, booklet or folded leaflet does, or one page in "
    "landscape format.\n\n"
    'Say "two pages" where\n'
    "- each half has margins, a heading, a page number or a beginning and an end "
    "of its own\n"
    "- there is a fold, a gutter or a shadow between them\n\n"
    'Say "one page" where\n'
    "- a title, a table, a drawing or a line runs across both halves\n"
    "- the halves are columns of one page, under one heading or with one page "
    "number\n\n"
    'Say "unsure" where you cannot tell. The sheet is cut in two where you say '
    '"two pages", and half a page is of no use.\n\n'
    "Answer with JSON only, in this exact form:\n" + _SHAPE)

_ASKED = "Does this sheet show two facing pages, or one? Answer with JSON only."


def facing_pages(paths: Sequence[str], scratch: str,
                 tally: modelmeter.Tally | None = None) -> list[bool]:
    """Whether a model says of each sheet pictured in ``paths`` that it shows
    two pages. No for all of them where there is none to ask."""
    models, why = llmroster.optional(llmroster.SCAN_SHEETS)
    if not models or not paths:
        if paths:
            runlog.detail("  sheets that could be two pages stay whole: %s" % why)
        return [False] * len(paths)

    look = llmpages.ask(
        paths, models=models, system=SYSTEM, group=lambda _numbers: _ASKED,
        alone=lambda _numbers: _ASKED,
        batch=lambda llm: llmroster.batch_size(llmroster.SCAN_SHEETS, llm),
        prepare=lambda path, dest: llmpages.prepared(
            path, dest, original=llmpages.NEVER),
        purpose=PURPOSE, scratch=scratch, tally=tally,
        failed=lambda model, error, _left: runlog.log(
            "  %s could not say whether sheets are two pages: %s"
            % (model, error)))
    return [says_two(answer) for answer in look.answers]


def says_two(answer: str) -> bool:
    """Whether an answer says that a sheet shows two pages."""
    told = llmclient.longest_json(answer)
    return isinstance(told, dict) and told.get("shows") == "two pages"
