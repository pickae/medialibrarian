"""Dropping the advertisement pages of a document, for
:mod:`medialib.cli.ocr_document`: a PDF, or a document that is page images.

The pages are judged by :mod:`medialib.lib.aiads`; here is what is particular to
a document. One that has a single page is not checked, nor is a PDF that is
digitally signed, or that cannot be opened or drawn whole.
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
    pageorder,
    pdfobjects,
    pdfocr,
    pdfpages,
    runlog,
    tooldeps,
)

__all__ = [
    "KIND",
    "SWITCH_VARIABLE",
    "TOOLS",
    "Checked",
    "filter_image_ads",
    "filter_pdf_ads",
    "verdicts",
]

# What a PDF is checked and its pages are taken out with.
TOOLS = ("pdfinfo", "pdftoppm", "qpdf")

_LOOK_SIDE = int(llmpages.LOOK_GEOMETRY.split("x", 1)[0])

# Whether a model is asked at all: on unless set to off.
SWITCH_VARIABLE = "documentAdsLlm"

KIND = aiads.Kind(
    task=llmroster.DOCUMENT_ADS,
    switch=SWITCH_VARIABLE,
    purpose="document-ads",
    what="document",
    unit="page",
    role=(
        "You inspect pages from a scanned document or book, shown in reading "
        "order, and decide whether each page is an advertisement or "
        'promotional junk page to remove ("ad") or real content belonging to '
        'this document ("book").'
    ),
    keep=(
        "this document's own cover, title page, half-title page, table of "
        "contents, copyright/colophon/imprint page, acknowledgements, "
        "preface, index, bibliography, references, appendices, and errata",
        "body text, headings, formulas, tables, footnotes, figures, diagrams, "
        "illustrations, photographs, charts, maps, and plates that belong to "
        "this document",
    ),
    ask_one=(
        'Decide whether this page is an advertisement or promotional page to '
        'remove ("ad") or real document content to keep ("book"). Look extra '
        "closely if this page is towards the end of the document."
    ),
    ask_each=(
        'For each image, decide whether it is an advertisement or promotional '
        'page to remove ("ad") or real document content to keep ("book"). '
        "Look extra closely at pages towards the end of the document, and "
        "watch for series-overview pages with small cover thumbnails as well "
        "as unofficial distributor/scanner pages with a different color "
        "scheme or visual style."
    ),
)

_log = runlog.log
_detail = runlog.detail


def verdicts(
    paths: Sequence[str],
    *,
    doc_name: str = "",
    page_names: Sequence[str] | None = None,
    models: Sequence[llmclient.Llm] | None = None,
    tally: modelmeter.Tally | None = None,
    prepare: Callable[[str, str], str] | None = None,
) -> list[aiads.Verdict | None]:
    """The verdict on each page of a document, ``paths`` in reading order."""
    return aiads.judge(paths, KIND, name=doc_name, labels=page_names,
                       models=models, tally=tally, prepare=prepare).verdicts


# :func:`verdicts`, or what a caller has in its place.
Check = Callable[..., Sequence["aiads.Verdict | None"]]


def filter_image_ads(
    members: Sequence[str],
    *,
    doc_name: str = "",
    models: Sequence[llmclient.Llm] | None = None,
    tally: modelmeter.Tally | None = None,
    check_ads: Check | None = None,
) -> tuple[list[str], int]:
    """The page images ``members`` without the advertisement pages, and how many
    went. A page named as the document's cover stays."""
    pages = list(members)
    if len(pages) <= 1:
        return pages, 0
    found = (check_ads or verdicts)(pages, doc_name=doc_name, models=models,
                                    tally=tally)
    dropped = aiads.to_drop(
        found, KIND, paths=pages, name=doc_name,
        protected=[at for at, page in enumerate(pages)
                   if pageorder.is_cover_name(page)])
    return ([page for at, page in enumerate(pages) if at not in dropped],
            len(dropped))


class Checked(NamedTuple):
    """What became of a PDF: where it is now, which of its pages, numbered from
    1, were dropped, and why it may still have ads where nothing of it was
    checked or none could be taken out. ``unjudged`` are the pages of a checked
    one that no model gave a verdict on."""

    path: str
    dropped: tuple[int, ...] = ()
    unchecked: str = ""
    unjudged: tuple[int, ...] = ()


def filter_pdf_ads(
    src: str,
    scratch: str,
    *,
    doc_name: str = "",
    models: Sequence[llmclient.Llm] | None = None,
    tally: modelmeter.Tally | None = None,
    check_ads: Check | None = None,
) -> Checked:
    """Drop confirmed advertisement pages from PDF ``src`` into a new PDF in
    ``scratch``. ``src`` itself is the result where none is dropped."""
    name = doc_name or os.path.basename(src)
    if check_ads is None:
        models = aiads.models_for(KIND) if models is None else models
        if not models:
            return Checked(src, unchecked="no model is set up for it")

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
        found = (check_ads or verdicts)(
            rendered, doc_name=doc_name, page_names=page_names, models=models,
            tally=tally, prepare=lambda path, _dest: path)
    finally:
        shutil.rmtree(render_dir, ignore_errors=True)

    unjudged = tuple(at + 1 for at, one in enumerate(found) if one is None)
    if len(unjudged) == count:
        return unchecked("no model gave a verdict")
    dropped = tuple(sorted(at + 1 for at in aiads.to_drop(
        found, KIND, paths=rendered, name=name, labels=page_names)))
    if not dropped:
        return Checked(src, unjudged=unjudged)
    trimmed = os.path.join(scratch, "trimmed.pdf")
    try:
        withdrawn = pdfpages.keep(src, trimmed, [
            number for number in range(1, count + 1) if number not in dropped])
    except pdfobjects.PdfError as error:
        _log("%s: could not be written without its ad pages, so they stay: %s"
             % (name, error))
        return Checked(src, unchecked="it could not be written without its ad pages: "
                       "%s" % error)
    if withdrawn:
        _log("%s: no longer marked as %s, which it could not be shown to be "
             "without its ad pages" % (name, " and ".join(withdrawn)))
    return Checked(trimmed, dropped, unjudged=unjudged)
