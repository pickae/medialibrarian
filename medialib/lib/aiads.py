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
    instructions,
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
    "COMMON_ADS",
    "COMMON_KEEP",
    "COMMON_POSITION",
    "COMMON_SAFETY",
    "INSTRUCTED",
    "PAGE_KEEP",
    "PAGE_SAFETY",
    "Judged",
    "Kind",
    "Layers",
    "Verdict",
    "enabled",
    "group_prompt",
    "judge",
    "layers",
    "listed",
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

# What the model is told is put together from layers: what holds for any picture
# of any work, what holds for one that is a whole page, and what only one kind of
# work needs, which its :class:`Kind` adds. No kind of work is named in the first
# two, and no verdict before the last lines, as a check may have words of its own
# for them.
COMMON_KEEP = (
    "this work's own covers, front and back: a blurb, press quotes, a price, an "
    "ISBN or a barcode about this very work belong to it",
    "its title and half-title pages, table of contents, imprint, copyright page "
    "and colophon",
)

PAGE_KEEP = (
    "a page with content of its own beside the promotion: removing the page "
    "would lose that content, so judge it by the content, not by the strip, box "
    "or column that sells something",
)

COMMON_ADS = (
    "an overview, checklist or backlist of other titles or of other volumes in "
    "the series, especially a grid or list of small thumbnails of their covers "
    '(for example "Also by...", "Also in this series", "Already published", '
    '"Collect them all", "Read the next book", "Coming soon", "Sneak peek", '
    '"Preview")',
    "promotion of other titles, merchandise, subscriptions, newsletters, shops, "
    "social media, websites or apps; QR codes and coupons that sell something; "
    "previews of unrelated works; commercial advertisements of third parties",
    "the cover and blurb of another title or another volume, however much it "
    "looks like a back cover: compare its title and volume number with this "
    "work's",
    "anything added by whoever scanned, ripped or distributed the file rather "
    "than by its publisher: uploader credits, plugs for a site, tracker or "
    "forum, requests for donations. These always go. They are mostly at the end, "
    "sometimes at the very start, and often differ from the rest in color "
    "scheme, layout, typography or style",
)

COMMON_POSITION = (
    "promotion is most common towards the end: look extra closely there, and "
    "compare the style with the rest of the work",
)

COMMON_SAFETY = (
    "when in doubt, or when it could plausibly be this work's own content, do "
    "not call it an ad",
)

PAGE_SAFETY = (
    "a page is an ad only as a whole. Before calling one an ad, look at the part "
    "of it that sells nothing: when a third of the page or more is content of "
    "this work, it is not an ad, whatever the rest of it sells",
)

# Told behind the user's instructions (-P): what is called an ad is thrown away, so
# they may save anything, and only what they name themselves is lost by them.
INSTRUCTED = (
    "On ads, the user's instructions count for more in one direction than in the "
    "other. Whatever they say to keep is not an ad, even where the guidance above "
    "calls it one. They make something an ad only where they name that very thing as "
    "unwanted; never conclude it from what they leave out, or from what they say "
    "about something else. How sure you have to be stays the same, and the work's own "
    "covers are never ads.")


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
    # What it adds to each layer of what the model is told.
    keep: tuple[str, ...] = ()
    ads: tuple[str, ...] = ()
    position: tuple[str, ...] = ()
    safety: tuple[str, ...] = ()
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


class Layers(NamedTuple):
    """What the model is told to keep of a ``kind`` and to remove, where to look
    closely, and what to do in doubt."""

    keep: tuple[str, ...]
    ads: tuple[str, ...]
    position: tuple[str, ...]
    safety: tuple[str, ...]


def layers(kind: Kind) -> Layers:
    page = kind.unit == "page"
    return Layers(
        (*COMMON_KEEP, *(PAGE_KEEP if page else ()), *kind.keep),
        (*COMMON_ADS, *kind.ads),
        (*COMMON_POSITION, *kind.position),
        (*COMMON_SAFETY, *(PAGE_SAFETY if page else ()), *kind.safety))


def listed(heading: str, items: Sequence[str]) -> str:
    return "\n".join((heading, *("- " + item for item in items)))


def system_prompt(kind: Kind) -> str:
    """What the model is told about every picture of a ``kind``."""
    told = layers(kind)
    answer = (
        "Answer with JSON only, in this exact form:\n" + VERDICT_SHAPE
        + '\n"book" is for a picture to keep, "ad" for one to remove, and '
        '"unsure" for one you cannot tell.')
    if kind.unit == "page":
        answer += (
            "\nFor several images, answer with a JSON array of one such "
            "verdict object per image, in order.")
    return "\n\n".join((
        kind.role,
        listed("Keep what belongs to this work:", told.keep),
        listed("Remove what is promotion or advertising and not part of this "
               "work's own content:", told.ads),
        listed("Where to look closely:", told.position),
        listed("Before you decide:", told.safety),
        answer,
    ))


def page_prompt(kind: Kind, page: int, total: int, name: str = "",
                context: str = "") -> str:
    """What is asked about one page shown alone, counted from 1."""
    return "\n\n".join(filter(None, (
        "You are looking at page %d out of a total %d%s."
        % (page, total, " of %s" % name if name else ""),
        context,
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
    system = instructions.after(system_prompt(kind), kind.task, INSTRUCTED)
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
