"""Detecting and dropping advertisement and promotional pages in scanned
documents for :mod:`medialib.cli.ocr_document`.

Asked only under ``-A`` when a vision model is configured (the
:data:`llmroster.DOCUMENT_ADS` task, needing ``vision`` and leaning ``light``)
and :data:`SWITCH_VARIABLE` (``documentAdsLlm``) is on. Every page of a
multi-page document is shown in reading order in batches of up to
``documentAdsBatch`` pages (:func:`llmroster.batch_size`, lowered for a small
context window), together with its 1-based page range out of the document's
total page count.

* Only an explicit, high-confidence ``"ad"`` verdict marks a page for removal
  (:func:`aiads.should_drop` with ``allow_medium=False``).
* ``"book"``, ``"unsure"``, medium/low or missing confidence, malformed JSON,
  an image that cannot be rendered, or :class:`llmclient.LlmError` keeps the
  page.
* A single-page document, a digitally signed PDF, a PDF that cannot be opened
  or drawn whole, or a document where every page is flagged as an ad is left
  untouched.
* A batch whose answer is not a JSON array of one verdict object per image is
  asked again a page at a time; a page still unanswered is asked of the next
  model in the ladder.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from typing import NamedTuple

from medialib.lib import (
    aiads,
    llmclient,
    llmpages,
    llmroster,
    modelmeter,
    pdfobjects,
    pdfocr,
    pdfpages,
    runlog,
    settings,
    tooldeps,
)

__all__ = [
    "SWITCH_VARIABLE",
    "PURPOSE",
    "LOOK_GEOMETRY",
    "SYSTEM",
    "enabled",
    "resolve_models",
    "page_prompt",
    "group_prompt",
    "parse_verdict",
    "are_ads",
    "Checked",
    "filter_image_ads",
    "filter_pdf_ads",
]

# Whether document pages are checked for ads at all: on unless set to off (and
# asked only under -A either way).
SWITCH_VARIABLE = "documentAdsLlm"

# What the model's requests are counted under in modelmeter.
PURPOSE = "document-ads"

LOOK_GEOMETRY = llmpages.LOOK_GEOMETRY
_LOOK_SIDE = int(LOOK_GEOMETRY.split("x", 1)[0])

_VERDICT_SHAPE = aiads.VERDICT_SHAPE

SYSTEM = aiads.system_prompt(
    role=(
        "You inspect pages from a scanned document or book, shown in reading "
        "order, and decide whether each page is an advertisement or "
        'promotional junk page to remove ("ad") or real content belonging to '
        'this document ("book").'
    ),
    keep_items=(
        "this document's own cover, title page, half-title page, table of "
        "contents, copyright/colophon/imprint page, acknowledgements, "
        "preface, index, bibliography, references, appendices, and errata",
        "body text, headings, formulas, tables, footnotes, figures, diagrams, "
        "illustrations, photographs, charts, maps, and plates that belong to "
        "this document",
    ),
    batch_note=True,
)

_log = runlog.log
_detail = runlog.detail


def enabled() -> bool:
    """Whether a run checks document pages for ads: on unless the setting says
    off."""
    return settings.switched_on(SWITCH_VARIABLE)


def resolve_models() -> list[llmclient.Llm]:
    """Configured vision models for :data:`llmroster.DOCUMENT_ADS`, or an empty
    list when :data:`SWITCH_VARIABLE` is off or no vision model exists."""
    if not enabled():
        return []
    models, _why = llmroster.optional(llmroster.DOCUMENT_ADS)
    return list(models)


def page_prompt(page: int, total: int, doc_name: str = "") -> str:
    """What the vision model is asked about a single document page."""
    where = " of %s" % doc_name if doc_name else ""
    return "\n\n".join((
        "You are looking at page %d out of a total %d%s."
        % (page, total, where),
        'Decide whether this page is an advertisement or promotional page to '
        'remove ("ad") or real document content to keep ("book"). Look extra '
        "closely if this page is towards the end of the document.",
        "Answer with JSON only: %s" % _VERDICT_SHAPE,
    ))


def group_prompt(pages: Sequence[int], total: int, doc_name: str = "") -> str:
    """What the vision model is asked about ``pages`` (1-based page numbers
    in reading order) shown as Image 1 to Image ``len(pages)``."""
    count = len(pages)
    where = " of %s" % doc_name if doc_name else ""
    page_span = llmpages.span(pages)
    return "\n\n".join((
        "You are looking at %s in that order out of a total %d%s, shown as "
        "Image 1 to Image %d." % (page_span, total, where, count),
        'For each image, decide whether it is an advertisement or promotional '
        'page to remove ("ad") or real document content to keep ("book"). '
        "Look extra closely at pages towards the end of the document, and "
        "watch for series-overview pages with small cover thumbnails as well "
        "as unofficial distributor/scanner pages with a different color "
        "scheme or visual style.",
        "Answer with a JSON array only, of %d objects: one per image, in "
        "order, each %s" % (count, _VERDICT_SHAPE),
    ))


def parse_verdict(answer: str) -> tuple[bool, str]:
    """``(should_drop, reason)`` parsed from the model's answer via
    :func:`aiads.parse_verdict`.

    Returns ``(True, why)`` only for an explicit, high-confidence ``"ad"``
    verdict. ``"book"``, ``"unsure"``, medium/low confidence, and malformed or
    missing JSON return ``(False, reason)`` so the page is kept.
    """
    verdict = aiads.parse_verdict(answer)
    if verdict is None:
        return False, "unparseable model answer"
    if aiads.should_drop(verdict):
        return True, verdict.why or "advertisement page"
    if verdict.verdict == "ad":
        detail = "not confident enough to drop (%s)" % verdict.confidence
        return False, ("%s: %s" % (detail, verdict.why)) if verdict.why else detail
    default = "document content" if verdict.verdict == "book" else "model unsure"
    return False, verdict.why or default


def are_ads(
    paths: Sequence[str],
    *,
    doc_name: str = "",
    page_names: Sequence[str] | None = None,
    models: Sequence[llmclient.Llm] | None = None,
    tally: modelmeter.Tally | None = None,
    meter_file: str = "",
    prepare: Callable[[str, str], str] | None = None,
) -> list[bool]:
    """Whether each page of ``paths`` (in reading order) is a confirmed
    advertisement page to remove."""
    prepare = prepare or (
        lambda path, dest: llmpages.prepared(
            path, dest, geometry=LOOK_GEOMETRY, original=llmpages.NEVER
        )
    )
    count = len(paths)
    if not count:
        return []
    if not enabled():
        _detail("    Document pages not checked for ads: the %s setting is off"
                % SWITCH_VARIABLE)
        return [False] * count
    if models is None:
        models, why = llmroster.optional(llmroster.DOCUMENT_ADS)
        if not models:
            _detail("    Document pages not checked for ads: %s" % why)
            return [False] * count
    elif not models:
        return [False] * count

    return aiads.pages_of_ads(
        paths, models, llmroster.DOCUMENT_ADS,
        name=doc_name, what="document", page_names=page_names, system=SYSTEM,
        group_prompt=lambda numbers: group_prompt(numbers, count, doc_name),
        page_prompt=lambda number: page_prompt(number, count, doc_name),
        verdict_of=parse_verdict, prepare=prepare, purpose=PURPOSE,
        meter_file=meter_file, tally=tally)


def filter_image_ads(
    members: Sequence[str],
    *,
    doc_name: str = "",
    models: Sequence[llmclient.Llm] | None = None,
    tally: modelmeter.Tally | None = None,
    check_ads: Callable[..., Sequence[bool]] | None = None,
) -> tuple[list[str], int]:
    """Filter confirmed advertisement pages out of an ordered list of page
    image paths, returning ``(kept_paths, dropped_count)``."""
    pages = list(members)
    if len(pages) <= 1:
        return pages, 0
    if check_ads is None:
        resolved = resolve_models() if models is None else list(models)
        if not resolved:
            return pages, 0
        verdicts = are_ads(
            pages, doc_name=doc_name, models=resolved, tally=tally,
        )
    else:
        verdicts = list(check_ads(pages, doc_name=doc_name, tally=tally))

    kept = [
        path for path, is_ad in zip(pages, verdicts, strict=True)
        if not is_ad
    ]
    dropped = len(pages) - len(kept)
    if not dropped:
        return pages, 0
    if not kept:
        _log("%s: ad check flagged every page (%d) — keeping all pages"
             % (doc_name or "document", len(pages)))
        return pages, 0
    return kept, dropped


class Checked(NamedTuple):
    """What became of a PDF: where it is now, which of its pages, numbered from
    1, were dropped, and why its pages were not checked where they were not."""

    path: str
    dropped: tuple[int, ...] = ()
    unchecked: str = ""


def filter_pdf_ads(
    src: str,
    scratch: str,
    *,
    doc_name: str = "",
    models: Sequence[llmclient.Llm] | None = None,
    tally: modelmeter.Tally | None = None,
    check_ads: Callable[..., Sequence[bool]] | None = None,
) -> Checked:
    """Drop confirmed advertisement pages from PDF ``src`` into a new PDF in
    ``scratch``. ``src`` itself is the result where none is dropped."""
    name = doc_name or os.path.basename(src)
    if check_ads is None:
        resolved = resolve_models() if models is None else list(models)
        if not resolved:
            return Checked(src, unchecked="no model is set up for it")
    else:
        resolved = []

    def unchecked(why: str, say: Callable[[str], None] = _log) -> Checked:
        say("%s: pages not checked for ads: %s" % (name, why))
        return Checked(src, unchecked=why)

    if pdfocr.is_signed(src):
        return unchecked("it is digitally signed", _detail)
    if not tooldeps.tool_present("qpdf"):
        return unchecked("qpdf is not installed", _detail)
    count = pdfpages.count(src)
    if not count:
        return unchecked("it cannot be opened (damaged, or it needs a password)")
    if count == 1:
        return Checked(src)

    render_dir = tempfile.mkdtemp(prefix="adpages-", dir=scratch)
    try:
        rendered = pdfpages.draw(src, render_dir, _LOOK_SIDE)
        # Which page a picture is of is only known while there is one of each.
        if len(rendered) != count:
            return unchecked("only %d of its %d pages can be drawn"
                             % (len(rendered), count))
        page_names = ["page %d" % i for i in range(1, count + 1)]
        if check_ads is None:
            verdicts = are_ads(
                rendered,
                doc_name=doc_name,
                page_names=page_names,
                models=resolved,
                tally=tally,
                prepare=lambda path, _dest: path,
            )
        else:
            verdicts = list(check_ads(
                rendered, doc_name=doc_name, page_names=page_names, tally=tally,
            ))
    finally:
        shutil.rmtree(render_dir, ignore_errors=True)

    dropped = tuple(number for number, is_ad in enumerate(verdicts, 1) if is_ad)
    if not dropped:
        return Checked(src)
    if len(dropped) == count:
        _log("%s: ad check flagged every page (%d) — keeping all pages"
             % (name, count))
        return Checked(src)
    trimmed = os.path.join(scratch, "trimmed.pdf")
    try:
        withdrawn = pdfpages.keep(src, trimmed, [
            number for number in range(1, count + 1) if number not in dropped])
    except pdfobjects.PdfError as error:
        _log("%s: could not be written without its ad pages, so they stay: %s"
             % (name, error))
        return Checked(src)
    if withdrawn:
        _log("%s: no longer marked as %s, which it could not be shown to be "
             "without its ad pages" % (name, " and ".join(withdrawn)))
    return Checked(trimmed, dropped)
