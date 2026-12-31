"""A comic book that arrives as a PDF.

Drives the poppler tools: ``pdfinfo`` for the page count and the page sizes,
``pdfimages -list`` for what each page holds and how large its image is drawn,
``pdftoppm`` for the render. The judgement itself - one image per page, drawn
across the page - is made over the tools' combined output.
"""

import os
import re
import shutil
import subprocess

from medialib.lib import (
    aicomicpdf,
    djvu,
    llmclient,
    llmroster,
    pdfprobe,
    resolutionlimit,
    runcontext,
    runlog,
    settings,
    toolcapture,
)
from medialib.lib.formatting import awk_number

__all__ = [
    "is_comic_pdf",
    "render_comic_pdf_pages",
    "comic_pdf_missing_tools",
    "comic_pdf_has_pages",
    "document_info",
]

# The conventional exit statuses for a tool that is not there or will not run.
_MISSING = 127
_UNRUNNABLE = 126

_A_NUMBER = re.compile(r"[0-9]+")


def _knob(name: str) -> float:
    """A setting read as a number: ``value + 0``."""
    return awk_number(settings.value(name))


def _run(argv: list[str]) -> int:
    """Run a tool with its output silenced and answer with its status.

    The silence is deliberate: the tool's complaints are not the caller's to
    interleave, and a tool that is missing is a state the caller already
    handles.
    """
    try:
        # Kept in the error log when it fails: pages it did not render are
        # missing from the book.
        proc = toolcapture.watched(argv, announce=False,
                                   stdout=subprocess.DEVNULL)
    except FileNotFoundError:
        return _MISSING
    except PermissionError:
        return _UNRUNNABLE
    return proc.returncode


def _capture(argv: list[str]) -> bytes:
    """A tool's stdout, or nothing when it is missing or says nothing."""
    try:
        proc = subprocess.run(
            argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
    except (FileNotFoundError, PermissionError):
        return b""
    return proc.stdout


def _awk_number_printed(value: float) -> str:
    """An integer value with no point, anything else in the ``%.6g`` form.

    It is the PRINTED form that the ``^[0-9]+$`` test runs against.
    """
    if value == int(value):
        return str(int(value))
    return f"{value:.6g}"


def _page_count(info: bytes) -> str:
    """``pdfinfo`` on its own, for the range the per-page listings must be
    asked for.

    The first ``Pages:`` line, its second field as a number; the empty string
    when the line is not there, which is the "page count cannot even be read"
    case.
    """
    for line in info.decode("utf-8", "replace").split("\n"):
        if line.startswith("Pages:"):
            fields = line.split()
            return _awk_number_printed(
                awk_number(fields[1] if len(fields) > 1 else "")
            )
    return ""


def _stats_line(pdf: str, max_res: str) -> tuple[str, int]:
    """``<pages> <fullPagePages> <dpi>`` - how many pages, how many are a single
    full-page image, and the dpi the pages should be rendered at - and a
    status: ``0 0 0`` and 1 for a file whose page count cannot be read."""
    pages = _page_count(_capture(["pdfinfo", pdf]))
    if not _A_NUMBER.fullmatch(pages) or int(pages) < 1:
        return "0 0 0", 1
    pages_n = int(pages)

    info_out = _capture(
        ["pdfinfo", "-f", "1", "-l", str(pages_n), pdf]
    ).decode("utf-8", "replace")
    images_out = _capture(
        ["pdfimages", "-list", "-f", "1", "-l", str(pages_n), pdf]
    ).decode("utf-8", "replace")

    min_coverage = _knob("comicPdfMinCoverage")
    min_pixels = _knob("comicPdfMinPixels")
    min_dpi = _knob("comicPdfMinDpi")
    max_dpi = _knob("comicPdfMaxDpi")
    fallback_dpi = _knob("comicPdfFallbackDpi")
    limit = resolutionlimit.parse(max_res)

    page_sizes = pdfprobe.parse_page_sizes(info_out)
    tallest = max((h for _w, h in page_sizes.values()), default=0.0)
    narrowest = min((w for w, _h in page_sizes.values()), default=0.0)
    images: dict[int, int] = {}
    last_row: dict[int, pdfprobe.ImageRow] = {}
    for row in pdfprobe.parse_pdfimages_list(images_out):
        if row.kind not in ("image", "stencil"):
            continue
        images[row.page] = images.get(row.page, 0) + 1
        last_row[row.page] = row

    good = 0
    native_dpi = 0.0
    for p in range(1, pages_n + 1):
        # Exactly one image. Zero is a text page, more is a layout.
        if images.get(p, 0) != 1:
            continue
        row = last_row[p]
        if row.width < min_pixels or row.height < min_pixels:
            continue
        # Coverage, when the placement is known: the size the image is drawn
        # at, in points, against the size of the page - compared as an AREA,
        # so a sideways image counts the same as an upright one.
        page_w, page_h = page_sizes.get(p, (0.0, 0.0))
        if row.x_ppi > 0 and row.y_ppi > 0 and page_w > 0 and page_h > 0:
            if row.drawn_area_pts * 100 < page_w * page_h * min_coverage:
                continue
        good += 1
        ppi = row.x_ppi if row.x_ppi > row.y_ppi else row.y_ppi
        if ppi > native_dpi:
            native_dpi = ppi

    dpi = native_dpi if native_dpi > 0 else fallback_dpi
    # The cap is worked out on the TALLEST page, so no page renders past the
    # height the caller keeps. A width is worked out on the narrowest, so that
    # a double page does not make the others coarser: it is scaled down after
    # the render.
    if limit and tallest > 0 and narrowest > 0:
        cap = limit.dpi_on(narrowest, tallest)
        if cap < dpi:
            dpi = cap
    # A resolution asked for by name may be lower than that.
    if limit.dpi:
        min_dpi = min(min_dpi, limit.dpi)
    if dpi < min_dpi:
        dpi = min_dpi
    if dpi > max_dpi:
        dpi = max_dpi

    return f"{pages_n} {good} {int(dpi + 0.999)}", 0


def comic_pdf_verdict(pdf: str, max_res: str = "0") -> tuple:
    """``(is_a_comic, pages, full_page_pages, dpi)`` - the verdict and the three
    numbers it was reached on, for a caller that wants them rather than a line.

    A comic is a PDF where at least ``comicPdfMinPageShare`` percent of the
    pages are a single full-page image. A PDF that misses that bar but is near
    it, or has zero matching pages at all (as digitally drawn or tiled comics
    do), is shown to a vision model (:mod:`medialib.lib.aicomicpdf`) whose
    verdict is cached per file so ``convert-comics`` and ``content-census``
    agree; anything else is a magazine or a text document, which rasterising
    page by page would only turn into a large, unreadable .cbz.
    """
    try:
        with djvu.as_pdf(pdf) as source_pdf:
            stats, _ = _stats_line(source_pdf, max_res)
            if not stats:
                stats = "0 0 0"
            fields = stats.split()

            def number(index: int) -> int:
                return (int(fields[index])
                        if len(fields) > index and _A_NUMBER.fullmatch(fields[index])
                        else 0)

            pages, good, dpi = number(0), number(1), number(2)
            if pages <= 0:
                return False, pages, good, dpi
            min_page_share = int(_knob("comicPdfMinPageShare"))
            if good * 100 >= pages * min_page_share:
                return True, pages, good, dpi
            if aicomicpdf.should_ask(pages, good, min_page_share):
                meter_file = runcontext.get(aicomicpdf.METER_VARIABLE, "")
                # A judge that breaks or runs out of time is no verdict: the rule's
                # "not a comic" stands.
                verdict = None
                with llmclient.time_limit(llmroster.item_seconds()), \
                        llmclient.guarded("the comic check of %s" % os.path.basename(pdf),
                                          runlog.log):
                    verdict = aicomicpdf.judge(source_pdf, pages, good,
                                               meter_file=meter_file)
                if verdict is not None and verdict.comic:
                    return True, pages, good, dpi
            return False, pages, good, dpi
    except djvu.DjvuError:
        return False, 0, 0, 0


def is_comic_pdf(pdf: str, max_res: str = "0") -> int:
    """The verdict as an exit status, the stats line printed either way - so one
    probe answers both "is it?" and "why not?"."""
    comic, pages, good, dpi = comic_pdf_verdict(pdf, max_res)
    print("%d %d %d" % (pages, good, dpi))
    return 0 if comic else 1


def comic_pdf_has_pages(directory: str) -> bool:
    """Did the render put anything in ``directory``? The scan stops at the
    first page, so a 400-page book is not walked to answer it.
    """
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.startswith("page") and entry.is_file():
                    return True
    except OSError:
        return False
    return False


def render_comic_pdf_pages(pdf: str, dest: str, max_res: str = "0") -> int:
    """One JPEG per page of the comic, in ``dest``, named so they sort in
    reading order.

    Returns 1 when the file yielded no page at all, which is the caller's cue
    to treat the book as it treats an archive that held nothing.
    """
    try:
        with djvu.as_pdf(pdf) as source_pdf:
            stats, _ = _stats_line(source_pdf, max_res)
            fields = stats.split()
            dpi = fields[2] if len(fields) > 2 else ""
            if not _A_NUMBER.fullmatch(dpi) or int(dpi) < 1:
                dpi = settings.value("comicPdfFallbackDpi")

            try:
                os.makedirs(dest, exist_ok=True)
            except OSError:
                pass

            quality = settings.value("comicPdfJpegQuality")
            _run(["pdftoppm", "-jpeg", "-jpegopt", f"quality={quality}",
                  "-r", dpi, source_pdf, f"{dest}/page"])

            # -jpegopt is younger than -jpeg (poppler 0.31). A poppler too old for it
            # rejects the whole invocation, so ask again without it.
            if not comic_pdf_has_pages(dest):
                _run(["pdftoppm", "-jpeg", "-r", dpi, source_pdf, f"{dest}/page"])
    except djvu.DjvuError:
        return 1

    return 0 if comic_pdf_has_pages(dest) else 1


# The fields of a PDF's document info that may say what the book is; the
# rest (its producer, page size, encryption) say how it was made.
DOCUMENT_FIELDS = ("Title", "Subject", "Keywords", "Author", "CreationDate")


def document_info(pdf: str) -> dict[str, str]:
    """``pdf``'s own document info (:data:`DOCUMENT_FIELDS`, those that hold
    something), as ``pdfinfo`` reads it; empty when it cannot."""
    if djvu.is_djvu(pdf):
        return {}
    info = {}
    for line in _capture(["pdfinfo", pdf]).decode("utf-8", "replace").split("\n"):
        field, colon, value = line.partition(":")
        value = " ".join(value.split())
        if colon and field in DOCUMENT_FIELDS and value:
            info[field] = value[:500]
    return info


def comic_pdf_missing_tools() -> int:
    """The poppler tools this library needs and cannot find, space separated,
    or nothing when all three are present.
    """
    missing = [
        tool
        for tool in ("pdfinfo", "pdfimages", "pdftoppm")
        if shutil.which(tool) is None
    ]
    print(" ".join(missing), end="")
    return 0