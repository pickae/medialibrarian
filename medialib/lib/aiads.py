"""Shared vision-LLM advertisement detection building blocks for e-books
(:mod:`medialib.lib.aibookimages`), comics (:mod:`medialib.lib.aicomicads`),
and scanned documents (:mod:`medialib.lib.aidocumentads`).

Both formats look for the same kinds of promotional junk — publisher series
overviews with small cover thumbnails, cross-promotion banners, and unofficial
online distributor/scanlator pages with a different color scheme or visual
style, all of which cluster towards the end of a book or chapter — and share
the same strict JSON verdict schema and image preparation. Each caller supplies
only its own book/comic context and where the image appears in the book.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from medialib.lib import (
    llmclient,
    llmpages,
    llmroster,
    modelmeter,
    runlog,
)

__all__ = [
    "VERDICTS",
    "CONFIDENCES",
    "VERDICT_SHAPE",
    "COMMON_AD_CRITERIA",
    "COMMON_POSITION_GUIDANCE",
    "Verdict",
    "system_prompt",
    "parse_verdict",
    "should_drop",
    "pages_of_ads",
]

VERDICTS = ("book", "ad", "unsure")
CONFIDENCES = ("high", "medium", "low")

VERDICT_SHAPE = (
    '{"verdict": "book" | "ad" | "unsure", '
    '"confidence": "high" | "medium" | "low", '
    '"why": "<one short sentence>"}'
)

COMMON_AD_CRITERIA = (
    "Series overview, checklist, or backlist graphics/pages showing an "
    "overview of an ongoing series of books or comics or other volumes/issues, "
    "especially grids or lists displaying small thumbnails of their covers "
    '(for example "Also by...", "Also in this series", "Already published", '
    '"Collect them all", "Read the next book", "Coming soon", "Sneak peek", '
    '"Preview", or publisher series catalogues).',
    "Promotional or advertising material for other titles, merchandise, "
    "subscriptions, newsletter signup cards, store / social-media / website / "
    "app call-to-action banners, QR codes selling other books, coupons, "
    "previews/teasers of unrelated series, or third-party commercial "
    "advertisements.",
    "Unofficial pages or graphics added by whoever scanned, ripped, or "
    "distributed the file online rather than by the publisher (uploader / "
    "scanlator credit pages, release-group banners, site/tracker/forum plugs, "
    "donation requests). These are ALWAYS to be removed; they often appear at "
    "the end (or occasionally the very start) of the file and can often be "
    "recognized because they have a completely different color scheme, "
    "layout, typography, or visual/art style than the whole rest of the book.",
)

COMMON_POSITION_GUIDANCE = (
    "Position and visual-style guidance:\n"
    "- Advertisements (both publisher series overviews/promos and unofficial "
    "online distributor material) are especially common towards the end of a "
    "book, and towards the end of individual chapters or issues inside a "
    "collected edition. Look extra closely when an image or page is towards "
    "the end of the book or a chapter, and compare its color scheme and "
    "visual/art style against the rest of the book."
)


@dataclass(frozen=True)
class Verdict:
    """One parsed model judgement of a book image or comic page."""

    verdict: str
    confidence: str
    why: str = ""

    def is_confident_ad(self, *, allow_medium: bool = False) -> bool:
        """Whether this verdict is a confident ``"ad"`` judgement."""
        if self.verdict != "ad":
            return False
        if allow_medium:
            return self.confidence in ("high", "medium")
        return self.confidence == "high"


def system_prompt(
    *,
    role: str,
    keep_items: Sequence[str],
    extra_ad_items: Sequence[str] = (),
    extra_safety: str = "",
    batch_note: bool = False,
) -> str:
    """Build a vision-model system prompt combining shared ad-detection rules
    with format-specific ``role``, ``keep_items``, and ``extra_safety``."""
    keep_lines = "\n".join("- " + item for item in keep_items)
    ad_lines = "\n".join(
        "- " + item for item in (*COMMON_AD_CRITERIA, *extra_ad_items)
    )
    safety_text = (
        "Safety rule: when in doubt, or when the picture could plausibly "
        'belong to this book\'s own content, answer "book" or "unsure".'
    )
    if extra_safety:
        safety_text = safety_text + " " + extra_safety.strip()
    answer_text = (
        "Answer with JSON only, in this exact form:\n" + VERDICT_SHAPE
    )
    if batch_note:
        answer_text += (
            "\nFor several images, answer with a JSON array of one such "
            "verdict object per image, in order."
        )
    return "\n\n".join((
        role.strip(),
        'Classify as "book" (KEEP):\n' + keep_lines,
        'Classify as "ad" (REMOVE / JUNK) when the picture is promotional or '
        "advertising material not part of this book's own content:\n" + ad_lines,
        COMMON_POSITION_GUIDANCE,
        safety_text,
        answer_text,
    ))


def _verdict_of(found) -> Verdict | None:
    """``found``, one decoded JSON value, as a :class:`Verdict`; None unless
    it is an object with an allowed verdict and confidence."""
    if not isinstance(found, dict):
        return None
    raw_verdict = found.get("verdict")
    raw_confidence = found.get("confidence")
    if not isinstance(raw_verdict, str) or not isinstance(raw_confidence, str):
        return None
    verdict = raw_verdict.strip().lower()
    confidence = raw_confidence.strip().lower()
    if verdict not in VERDICTS or confidence not in CONFIDENCES:
        return None
    why = " ".join(str(found.get("why") or "").split())
    return Verdict(verdict=verdict, confidence=confidence, why=why)


def parse_verdict(answer: str) -> Verdict | None:
    """Strict JSON parse of the model's answer. Returns None on anything
    malformed, missing required fields, or outside the allowed values."""
    return _verdict_of(llmclient.longest_json(answer or ""))


def should_drop(verdict: Verdict | None, *, allow_medium: bool = False) -> bool:
    """Whether ``verdict`` authorises deleting the image or page."""
    return verdict is not None and verdict.is_confident_ad(
        allow_medium=allow_medium
    )


def pages_of_ads(
    paths: Sequence[str],
    models: Sequence[llmclient.Llm],
    task: llmroster.Task,
    *,
    name: str,
    what: str,
    page_names: Sequence[str] | None,
    system: str,
    group_prompt: Callable[[Sequence[int]], str],
    page_prompt: Callable[[int], str],
    verdict_of: Callable[[str], tuple[bool, str]],
    prepare: Callable[[str, str], str],
    purpose: str,
    meter_file: str = "",
    tally: modelmeter.Tally | None = None,
) -> list[bool]:
    """Whether each page of ``paths`` (in reading order) is a confirmed
    advertisement page: ``name``, which is a ``what``, shown in batches of
    :func:`llmroster.batch_size`, with ``group_prompt`` for the 1-based numbers
    of a batch's pages and ``page_prompt`` for each. A page still unanswered is
    asked of the next model. ``verdict_of`` reads an answer as whether the page
    goes, and why."""
    names = (
        list(page_names)
        if page_names is not None
        else [os.path.basename(path) for path in paths]
    )
    labels = [
        "%s: %s" % (name, page) if name and page
        else page or os.path.basename(path)
        for path, page in zip(paths, names, strict=True)
    ]
    look = llmpages.ask(
        paths, models=models, system=system, group=group_prompt,
        alone=lambda numbers: [page_prompt(number) for number in numbers],
        batch=lambda llm: llmroster.batch_size(task, llm),
        prepare=prepare, purpose=purpose, suffix=".ad.jpg",
        unprepared=lambda at: runlog.log(
            "%s: kept page (could not render image for ad-check vision model)"
            % labels[at]),
        unanswered=lambda at, model: runlog.log(
            "%s: ad check failed on %s: no answer" % (labels[at], model)),
        failed=lambda model, error, _left: runlog.log(
            "%s: ad check failed on %s: %s" % (name or what, model, error)),
        meter_file=meter_file, tally=tally)

    verdicts = [False] * len(paths)
    for at, answer in enumerate(look.answers):
        if not answer:
            continue
        is_ad, why = verdict_of(answer)
        if is_ad:
            runlog.log("%s: dropped ad (%s)" % (labels[at], why))
            verdicts[at] = True
        else:
            runlog.detail("    %s: kept page (%s)" % (labels[at], why))
    return verdicts
