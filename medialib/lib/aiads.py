"""Which pages or pictures of a work are advertisements, judged by a vision model.

One judge for every kind of work. What is particular to a kind - what to keep of
it, how sure the model has to be - it says in a :class:`Kind`; what every kind
has in common, and all the asking, is here.

:func:`judge` gives a verdict on each picture, and :func:`to_drop` says which of
them go. A picture stays on any doubt: a verdict of "book" or "unsure", too
little confidence, an answer that cannot be read, a picture that cannot be shown,
or a model that fails.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from medialib.lib import (
    llmclient,
    llmpages,
    llmroster,
    modelmeter,
    runlog,
    settings,
)

__all__ = [
    "VERDICTS",
    "CONFIDENCES",
    "VERDICT_SHAPE",
    "COMMON_AD_CRITERIA",
    "COMMON_POSITION_GUIDANCE",
    "Judged",
    "Kind",
    "Verdict",
    "enabled",
    "group_prompt",
    "judge",
    "models_for",
    "page_prompt",
    "parse_verdict",
    "system_prompt",
    "to_drop",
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
class Kind:
    """What is particular to one kind of work checked for ads."""

    task: llmroster.Task
    # The setting that turns the check off.
    switch: str
    # What its requests are counted under in modelmeter.
    purpose: str
    # What it is, and what is looked at of it: "page" or "image".
    what: str
    unit: str
    role: str
    keep: tuple[str, ...]
    # What is asked of a page shown alone, and of each of several.
    ask_one: str = ""
    ask_each: str = ""
    ads: tuple[str, ...] = ()
    safety: str = ""
    # A verdict of medium confidence is enough.
    allow_medium: bool = False
    # Above this share of ads, the verdicts are not believed.
    max_share: float = 1.0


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


def system_prompt(kind: Kind) -> str:
    """What the model is told about every picture of a ``kind``."""
    keep_lines = "\n".join("- " + item for item in kind.keep)
    ad_lines = "\n".join("- " + item for item in (*COMMON_AD_CRITERIA, *kind.ads))
    safety_text = (
        "Safety rule: when in doubt, or when the picture could plausibly "
        'belong to this book\'s own content, answer "book" or "unsure".'
    )
    if kind.safety:
        safety_text += " " + kind.safety
    answer_text = (
        "Answer with JSON only, in this exact form:\n" + VERDICT_SHAPE
    )
    if kind.unit == "page":
        answer_text += (
            "\nFor several images, answer with a JSON array of one such "
            "verdict object per image, in order."
        )
    return "\n\n".join((
        kind.role,
        'Classify as "book" (KEEP):\n' + keep_lines,
        'Classify as "ad" (REMOVE / JUNK) when the picture is promotional or '
        "advertising material not part of this book's own content:\n" + ad_lines,
        COMMON_POSITION_GUIDANCE,
        safety_text,
        answer_text,
    ))


def page_prompt(kind: Kind, page: int, total: int, name: str = "",
                context: str = "") -> str:
    """What is asked about one page shown alone, counted from 1."""
    return "\n\n".join(filter(None, (
        "You are looking at page %d out of a total %d%s."
        % (page, total, " of %s" % name if name else ""),
        context,
        kind.ask_one,
        "Answer with JSON only: %s" % VERDICT_SHAPE)))


def group_prompt(kind: Kind, pages: Sequence[int], total: int, name: str = "",
                 context: str = "") -> str:
    """What is asked about ``pages``, counted from 1 and in reading order,
    shown as Image 1 to Image ``len(pages)``."""
    return "\n\n".join(filter(None, (
        "You are looking at %s in that order out of a total %d%s, shown as "
        "Image 1 to Image %d." % (llmpages.span(pages), total,
                                  " of %s" % name if name else "", len(pages)),
        context,
        kind.ask_each,
        "Answer with a JSON array only, of %d objects: one per image, in "
        "order, each %s" % (len(pages), VERDICT_SHAPE))))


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


def enabled(kind: Kind) -> bool:
    """Whether a ``kind`` is checked at all: on unless its setting says off."""
    return settings.switched_on(kind.switch)


def models_for(kind: Kind) -> list[llmclient.Llm]:
    """The vision models to ask about a ``kind``, best first; none where its
    setting is off, no model is set up, or the run did not ask for any."""
    if enabled(kind):
        models, why = llmroster.optional(kind.task)
        if models:
            return list(models)
    else:
        why = "the %s setting is off" % kind.switch
    runlog.detail("    No %s of a %s is checked for ads: %s"
                  % (kind.unit, kind.what, why))
    return []


class Judged(NamedTuple):
    """The verdict on each picture, None where no model gave one; and whether
    any model could look at all."""

    verdicts: list[Verdict | None]
    looked: bool


def judge(
    paths: Sequence[str],
    kind: Kind,
    *,
    name: str = "",
    labels: Sequence[str] | None = None,
    context: Callable[[Sequence[int]], str] = lambda _numbers: "",
    group: Callable[[Sequence[int]], str] | None = None,
    alone: Callable[[int], str] | None = None,
    models: Sequence[llmclient.Llm] | None = None,
    prepare: Callable[[str, str], str] | None = None,
    scratch: str = "",
    tally: modelmeter.Tally | None = None,
    meter_file: str = "",
) -> Judged:
    """The verdict on each picture of ``paths``, the pages or images of
    ``name`` in their order, called ``labels`` in what is said of them.

    ``context`` is what else to tell of the pictures with these numbers, counted
    from 1. ``group`` and ``alone`` replace the prompts for several pictures and
    for one. A picture without a verdict that can be read is asked of the next
    model."""
    count = len(paths)
    if models is None and count:
        models = models_for(kind)
    if not (count and models and enabled(kind)):
        return Judged([None] * count, False)
    said = _labels(paths, name, labels)
    system = system_prompt(kind)
    look = llmpages.ask(
        paths, models=models, system=system,
        group=group or (lambda numbers: group_prompt(
            kind, numbers, count, name, context(numbers))),
        alone=lambda numbers: [
            alone(number) if alone is not None else page_prompt(
                kind, number, count, name, context([number]))
            for number in numbers],
        batch=lambda llm: llmroster.batch_size(kind.task, llm),
        prepare=prepare or _prepared,
        purpose=kind.purpose, suffix=".ad.jpg", scratch=scratch,
        unreadable=lambda answer: parse_verdict(answer) is None,
        apart=None if kind.unit == "page"
        else lambda picture: not llmpages.is_direct_picture(picture),
        unprepared=lambda at: runlog.log(
            "%s: not checked for ads: it cannot be drawn" % said[at]),
        unanswered=lambda at, model: runlog.log(
            "%s: %s gave no verdict that can be read" % (said[at], model)),
        failed=lambda model, error, _left: runlog.log(
            "%s: ad check failed on %s: %s" % (name or kind.what, model, error)),
        meter_file=meter_file, tally=tally)
    return Judged([parse_verdict(answer) for answer in look.answers],
                  bool(look.tried))


def _prepared(path: str, dest: str) -> str:
    return llmpages.prepared(path, dest, original=llmpages.NEVER)


def _labels(paths: Sequence[str], name: str,
            labels: Sequence[str] | None) -> list[str]:
    return [": ".join(filter(None, (name, label or os.path.basename(path))))
            for path, label in zip(paths, labels or [""] * len(paths),
                                   strict=True)]


def to_drop(verdicts: Sequence[Verdict | None], kind: Kind, *,
            paths: Sequence[str], name: str = "",
            labels: Sequence[str] | None = None,
            protected: Collection[int] = ()) -> set[int]:
    """Which pictures go, counted from 0: the confident ads, less the
    ``protected`` ones. None of them where every page was called an ad, or more
    than ``kind`` believes: the model misjudged the whole work."""
    ads = {at for at, verdict in enumerate(verdicts) if verdict is not None
           and verdict.is_confident_ad(allow_medium=kind.allow_medium)}
    count = len(verdicts)
    if (ads and kind.unit == "page" and len(ads) == count) \
            or len(ads) > kind.max_share * count:
        runlog.log("%s: %d of %d %ss were taken for ads; keeping them all"
                   % (name or kind.what, len(ads), count, kind.unit))
        return set()
    said = _labels(paths, name, labels)
    for at, verdict in enumerate(verdicts):
        why = verdict.why if verdict is not None else ""
        if at in ads and at not in protected:
            runlog.log("%s: dropped ad%s" % (said[at], " (%s)" % why if why else ""))
        else:
            runlog.detail("    %s: kept (%s)" % (said[at], "; ".join(filter(None, (
                "a cover" if at in ads else "no verdict" if verdict is None
                else "%s, %s confidence" % (verdict.verdict, verdict.confidence),
                why)))))
    return ads - set(protected)
