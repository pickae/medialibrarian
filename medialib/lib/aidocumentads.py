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
* A single-page document, a digitally signed PDF, or a document where every
  page is flagged as an ad is left untouched.
* A batch whose answer is not a JSON array of one verdict object per image is
  asked again a page at a time; a page still unanswered is asked of the next
  model in the ladder.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from medialib.lib import (
    aiads,
    llmbatch,
    llmclient,
    llmroster,
    modelmeter,
    pageorder,
    pdfocr,
    runlog,
    safety,
    settings,
    toolcapture,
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
    "format_page_ranges",
    "render_pdf_pages",
    "drop_pdf_pages",
    "filter_image_ads",
    "filter_pdf_ads",
]

# Whether document pages are checked for ads at all: on unless set to off (and
# asked only under -A either way).
SWITCH_VARIABLE = "documentAdsLlm"

# What the model's requests are counted under in modelmeter.
PURPOSE = "document-ads"

LOOK_GEOMETRY = aiads.LOOK_GEOMETRY
_LOOK_SIDE = LOOK_GEOMETRY.split("x", 1)[0]

_PREPARE_THREADS = 4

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


def _format_number_run(numbers: Sequence[int], singular: str, plural: str) -> str:
    """``page 5`` / ``pages 1-8`` / ``pages 3, 6, 8``."""
    if len(numbers) == 1:
        return "%s %d" % (singular, numbers[0])
    if list(numbers) == list(range(numbers[0], numbers[0] + len(numbers))):
        return "%s %d-%d" % (plural, numbers[0], numbers[-1])
    return "%s %s" % (plural, ", ".join(str(n) for n in numbers))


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
    page_span = _format_number_run(pages, "page", "pages")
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
        lambda path, dest: aiads.prepare_for_looking(
            path, dest, geometry=LOOK_GEOMETRY, fallback_to_source=False
        )
    )
    count = len(paths)
    verdicts: list[bool] = [False] * count
    if not count:
        return verdicts
    if not enabled():
        _detail("    Document pages not checked for ads: the %s setting is off"
                % SWITCH_VARIABLE)
        return verdicts
    if models is None:
        models, why = llmroster.optional(llmroster.DOCUMENT_ADS)
        if not models:
            _detail("    Document pages not checked for ads: %s" % why)
            return verdicts
    elif not models:
        return verdicts

    names = (
        list(page_names)
        if page_names is not None
        else [os.path.basename(path) for path in paths]
    )
    labels = [
        "%s: %s" % (doc_name, name) if doc_name and name
        else name or os.path.basename(path)
        for path, name in zip(paths, names, strict=True)
    ]
    dests = [path + ".ad.jpg" for path in paths]
    pictures = [""] * count
    answers = [""] * count
    unrenderable = [False] * count
    local_tally, spans = modelmeter.Tally(), modelmeter.Spans()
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
                    for group in llmbatch.split(
                        asked, llmroster.batch_size(llmroster.DOCUMENT_ADS, bound)
                    ):
                        page_nums = [at + 1 for at in group]
                        with spans.timing():
                            found = bound.ask_pictures(
                                SYSTEM,
                                group_prompt(page_nums, count, doc_name),
                                [
                                    page_prompt(num, count, doc_name)
                                    for num in page_nums
                                ],
                                [pictures[at] for at in group],
                                local_tally,
                                objects=True,
                            )
                        for at, text in zip(group, found, strict=True):
                            if text:
                                answers[at] = text
                            else:
                                _log("%s: ad check failed on %s: no answer"
                                     % (labels[at], llm.name))
            except llmclient.LlmError as error:
                _log("%s: ad check failed on %s: %s"
                     % (doc_name or "document", llm.name, error))
    finally:
        for path, dest, picture in zip(paths, dests, pictures, strict=True):
            if dest != path:
                safety.remove_quietly(dest)
            if picture and picture not in (path, dest):
                safety.remove_quietly(picture)
        if local_tally.requests:
            _detail("    " + modelmeter.rate_line(
                PURPOSE, spans.seconds, local_tally))
            if tally is not None:
                tally.merge(local_tally)
            if meter_file:
                modelmeter.record(meter_file, spans, local_tally)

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


def format_page_ranges(pages: Sequence[int]) -> str:
    """Compact 1-based qpdf page range string for ``pages``, e.g. ``1-3,5,7-8``."""
    ordered = sorted(set(pages))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for page in ordered[1:]:
        if page == prev + 1:
            prev = page
        else:
            ranges.append(str(start) if start == prev else "%d-%d" % (start, prev))
            start = prev = page
    ranges.append(str(start) if start == prev else "%d-%d" % (start, prev))
    return ",".join(ranges)


def render_pdf_pages(pdf_path: str, dest_dir: str) -> list[str]:
    """Render every page of ``pdf_path`` as a JPEG no larger than
    :data:`LOOK_GEOMETRY` inside ``dest_dir``, returning paths in page order."""
    prefix = os.path.join(dest_dir, "page")
    done = toolcapture.watched(
        ["pdftoppm", "-jpeg", "-scale-to", _LOOK_SIDE, pdf_path, prefix],
        announce=False, ok=(0,), stdin=subprocess.DEVNULL,
    )
    if done.returncode != 0:
        return []
    return [
        os.path.join(dest_dir, name)
        for name in sorted(os.listdir(dest_dir), key=pageorder.page_key)
        if name.lower().endswith(".jpg")
    ]


def drop_pdf_pages(src: str, dest: str, kept_pages: Sequence[int]) -> bool:
    """Write a copy of ``src`` at ``dest`` containing only the 1-based
    ``kept_pages``, preserving document metadata via ``qpdf``."""
    ranges = format_page_ranges(kept_pages)
    if not ranges:
        return False
    done = toolcapture.watched(
        ["qpdf", src, "--pages", ".", ranges, "--", dest],
        announce=False, ok=(0, 3), stdin=subprocess.DEVNULL,
    )
    if done.returncode in (0, 3) and os.path.isfile(dest) and os.path.getsize(dest):
        return True
    safety.remove_quietly(dest)
    # Fallback for systems where AppArmor confines qpdf away from RAM scratch.
    try:
        with tempfile.TemporaryDirectory() as folder:
            local_src = os.path.join(folder, "in.pdf")
            local_dest = os.path.join(folder, "out.pdf")
            shutil.copyfile(src, local_src)
            retry = toolcapture.watched(
                ["qpdf", local_src, "--pages", ".", ranges, "--", local_dest],
                announce=False, ok=(0, 3), stdin=subprocess.DEVNULL,
            )
            if (retry.returncode in (0, 3)
                    and os.path.isfile(local_dest)
                    and os.path.getsize(local_dest)):
                shutil.copyfile(local_dest, dest)
                return True
    except OSError:
        pass
    safety.remove_quietly(dest)
    return False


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


def filter_pdf_ads(
    src: str,
    scratch: str,
    *,
    doc_name: str = "",
    models: Sequence[llmclient.Llm] | None = None,
    tally: modelmeter.Tally | None = None,
    check_ads: Callable[..., Sequence[bool]] | None = None,
    render: Callable[[str, str], list[str]] | None = None,
    rewrite: Callable[[str, str, Sequence[int]], bool] | None = None,
) -> tuple[str, int]:
    """Drop confirmed advertisement pages from PDF ``src`` into a new PDF in
    ``scratch``, returning ``(result_path, dropped_count)``."""
    if check_ads is None:
        resolved = resolve_models() if models is None else list(models)
        if not resolved:
            return src, 0
    else:
        resolved = []
    if pdfocr.is_signed(src):
        _detail("    %s: digitally signed, skipping ad check"
                % (doc_name or os.path.basename(src)))
        return src, 0
    if rewrite is None and not tooldeps.tool_present("qpdf"):
        _detail("    %s: qpdf is not installed, skipping PDF ad check"
                % (doc_name or os.path.basename(src)))
        return src, 0

    render_fn = render or render_pdf_pages
    rewrite_fn = rewrite or drop_pdf_pages
    render_dir = tempfile.mkdtemp(prefix="adpages-", dir=scratch)
    try:
        rendered = render_fn(src, render_dir)
        if len(rendered) <= 1:
            return src, 0
        page_names = ["page %d" % i for i in range(1, len(rendered) + 1)]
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

    kept = [
        index + 1 for index, is_ad in enumerate(verdicts)
        if not is_ad
    ]
    dropped = len(rendered) - len(kept)
    if not dropped:
        return src, 0
    if not kept:
        _log("%s: ad check flagged every page (%d) — keeping all pages"
             % (doc_name or os.path.basename(src), len(rendered)))
        return src, 0
    trimmed = os.path.join(scratch, "trimmed.pdf")
    if not rewrite_fn(src, trimmed, kept):
        _log("%s: could not rewrite PDF without ad pages — keeping original"
             % (doc_name or os.path.basename(src)))
        return src, 0
    return trimmed, dropped
