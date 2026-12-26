"""A vision model's second look at the crop of the comic pages that stand out
from the rest of their book, before :mod:`medialib.cli.convert_comics`
encodes them.

Only under -A, with a vision model for :data:`llmroster.COMIC_CROP_REVIEW`
and :data:`SWITCH_VARIABLE` on. :mod:`medialib.lib.pageframe` finds the pages
whose crop is out of line with the book's majority, and the caller's rule
works out, from their speck-free ink, the crop that brings them in line
(:class:`Plan`). The model is then asked two things, each about a picture made
for the question:

* For a band of ink at an edge that plain paper sets apart from the rest
  (:class:`pageframe.Band`), shown on its own and enlarged: is it printed
  content - a page number, a title, a signature, art - or dust, hairs,
  scratches and scanner marks? Only marks are cut off.
* For the crop the page ends up with, shown as the strips it cuts off, one
  picture per side at the scan's own resolution: does any of them hold real
  content? Each side where the model says so is put back where it was.

So the crop is proposed from the pixels, adjusted on the model's word, and
the result reviewed once more before it is used. A page the model cannot be
asked about, or does not answer for, keeps the trim's own crop. What the
model was asked is counted (:mod:`medialib.lib.modelmeter`).
"""

from __future__ import annotations

import functools
import os
import subprocess
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field

from medialib.lib import (
    imagecodecs,
    imagemagick,
    llmclient,
    llmroster,
    modelmeter,
    pageframe,
    pageink,
    runlog,
    safety,
    settings,
)

__all__ = ["SWITCH_VARIABLE", "PURPOSE", "STRIP_GEOMETRY", "STRIP_SYSTEM",
           "REVIEW_SYSTEM", "Outcome", "Plan", "Review", "enabled", "resolve_models",
           "strip_prompt", "review_prompt", "parse_strip", "parse_review",
           "restored", "review_book"]

SWITCH_VARIABLE = "comicCropReviewLlm"

PURPOSE = "crop"

# A strip is shown at the scan's own resolution up to this size, so a speck
# and a full stop look as different as they are.
STRIP_GEOMETRY = "2048x2048"

# A side cut by less than this many pixels is not worth showing.
MIN_CUT = 4

# The longest a picture shown may be against its width, or the other way.
MAX_ASPECT = 40

# A crop whose area differs from the trim's by at most this share is the same
# size: a few pixels on a side.
SAME_SIZE = 0.003

# The answer's room, with the reasoning the task's effort (llmroster) takes.
ANSWER_TOKENS = 3000

STRIP_SYSTEM = (
    "You look at a narrow strip cut from the edge of a scanned comic book "
    "page, outside the main content, and say whether it holds printed "
    "content that belongs to the page or only marks that do not.\n"
    'Printed content: a page number, a title or heading, a caption, a '
    "credit or copyright line, a signature, or part of the artwork or a "
    "panel.\n"
    "Marks: dust specks, hairs, scratches, smudges, scanner noise, the "
    "edge or shadow of the scanner or the paper, or a stray line.\n"
    'Answer with JSON only: {"verdict": "content" | "marks", '
    '"why": "<short phrase>"}')

REVIEW_SYSTEM = (
    "You check what a crop would cut off a scanned comic book page. You are "
    "shown, one picture per side, the strips that would be cut off its "
    "edges, at full resolution.\n"
    "Say which strips hold real printed content that would be lost: any "
    "part of a panel or artwork, text, a caption, a credit line, a "
    "signature, or a page number. Plain paper, dust specks, scanner noise, "
    "faint marks, hairs, stray lines or a scanner edge are not content.\n"
    'Answer with JSON only: {"lost": [<sides>], "why": "<short phrase>"} - '
    "an empty list when no strip holds content.")

_log = runlog.log
_detail = runlog.detail


@dataclass
class Plan:
    """What a page's crop becomes: <box>, and the bands that could still come
    off it. <framed> when the box is the book's usual frame around content
    smaller than it."""

    page: pageframe.Page
    content: pageink.Box
    box: pageink.Box
    framed: bool = False
    bands: list[pageframe.Band] = field(default_factory=list)


# The crop that brings a page in line with the frame, from its ink; None when
# there is no ink.
Planner = Callable[[pageframe.Page, pageframe.Frame, pageink.Mask],
                   "Plan | None"]


@dataclass
class Outcome:
    """What the review made of one page: <box> when its crop changes (None
    when the trim's stands), and the words for the log."""

    page: pageframe.Page
    box: pageink.Box | None
    note: str

    @property
    def change(self) -> str:
        """Whether the page's crop is "tighter" or "looser" than the trim's,
        by its area, or the "same"."""
        if self.box is None:
            return "same"
        share = _area(self.box) / _area(self.page.box)
        if abs(share - 1) <= SAME_SIZE:
            return "same"
        return "looser" if share > 1 else "tighter"


@dataclass
class Review:
    """What the review made of one book: the crops that change, by page name,
    how many pages were looked at again, and how many of those came out
    tighter and looser than the trim left them."""

    boxes: dict[str, pageink.Box] = field(default_factory=dict)
    looked_at: int = 0
    tighter: int = 0
    looser: int = 0


def enabled() -> bool:
    return settings.switched_on(SWITCH_VARIABLE)


def resolve_models() -> list[llmclient.Llm]:
    """The vision models the review may ask, best first; none when it is off
    or there is none (or the run has no -A)."""
    if not enabled():
        return []
    models, _why = llmroster.optional(llmroster.COMIC_CROP_REVIEW)
    return list(models)


def strip_prompt(side: str) -> str:
    return ("This strip was cut from the %s edge of a comic book page. Does "
            "it hold printed content, or only marks? Answer with JSON only."
            % side)


def review_prompt(sides: Sequence[str]) -> str:
    named = ", ".join("Image %d is the strip cut off the %s edge" % (at, side)
                      for at, side in enumerate(sides, 1))
    return ("%s. Which of these strips hold real printed content? Answer "
            "with JSON only, naming the sides." % named)


def parse_strip(answer: str) -> bool | None:
    """True when the model calls the strip marks, False content, None when
    the answer says neither."""
    found = llmclient.longest_json(answer)
    if not isinstance(found, dict):
        return None
    verdict = str(found.get("verdict") or "").strip().lower()
    if verdict == "marks":
        return True
    if verdict == "content":
        return False
    return None


def parse_review(answer: str) -> tuple[set[str], str] | None:
    """The sides the model found content cut off on and its reason, or None
    when the answer is not one."""
    found = llmclient.longest_json(answer)
    if isinstance(found, list) and found and isinstance(found[0], dict):
        found = found[0]
    if not isinstance(found, dict) or not isinstance(found.get("lost"), list):
        return None
    sides = {str(side).strip().lower() for side in found["lost"]}
    why = " ".join(str(found.get("why") or "").split())
    return sides & set(pageframe.SIDES), why


def _render(argv: list[str]) -> bool:
    try:
        done = subprocess.run(imagemagick.convert_argv(argv),
                              stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=120,
                              check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def render_strip(path: str, region: pageink.Box, dest: str) -> str:
    """The <region> of the page at its own resolution - shrunk only past
    :data:`STRIP_GEOMETRY` - as a JPEG at <dest>; "" when it cannot be
    made."""
    left, top, right, bottom = region
    width, height = right - left, bottom - top
    # Padded with white to at most MAX_ASPECT: a server refuses a picture
    # much longer than it is wide.
    pad_x = max(0, -(-height // MAX_ASPECT) - width) // 2 + 1
    pad_y = max(0, -(-width // MAX_ASPECT) - height) // 2 + 1
    ok = _render([imagecodecs.coder_prefixed(path) + "[0]",
                  "-crop", "%dx%d+%d+%d" % (width, height, left, top),
                  "+repage", "-colorspace", "sRGB",
                  "-bordercolor", "white", "-border", "%dx%d" % (pad_x, pad_y),
                  "-resize", STRIP_GEOMETRY + ">", "-quality", "90", dest])
    return dest if ok else ""


def cut_regions(page: pageframe.Page, keep: pageink.Box
                ) -> list[tuple[str, pageink.Box]]:
    """What a crop to <keep> cuts off <page>, side by side: the top and
    bottom strips across the whole page, the left and right ones between
    them. A side cut by fewer than :data:`MIN_CUT` pixels is left out."""
    left, top, right, bottom = keep
    found = []
    for side, region in (("top", (0, 0, page.width, top)),
                         ("bottom", (0, bottom, page.width, page.height)),
                         ("left", (0, top, left, bottom)),
                         ("right", (right, top, page.width, bottom))):
        if (region[2] - region[0] >= MIN_CUT
                and region[3] - region[1] >= MIN_CUT):
            found.append((side, region))
    return found


def _size(box: pageink.Box) -> str:
    return "%dx%d" % (box[2] - box[0], box[3] - box[1])


def _area(box: pageink.Box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def _place(box: pageink.Box) -> str:
    return "%s+%d+%d" % (_size(box), box[0], box[1])


def _recropped(page: pageframe.Page, box: pageink.Box, steps: list[str],
               reason: str) -> Outcome:
    """<page> cropped to <box>, with every box it had and why in its note."""
    outcome = Outcome(page, box, "")
    whole = page.box == (0, 0, page.width, page.height)
    outcome.note = (
        "%s -> %s: %s - the trim found %s and kept %s, the crop is %s; %s (%s)"
        % (_size(page.box), _size(box), outcome.change,
           _place(page.trim) if page.trim else "no box",
           "the whole page" if whole else _place(page.box), _place(box),
           "; ".join(steps), reason))
    return outcome


class _Asker:
    """One bound model, asked one picture at a time and counted."""

    def __init__(self, bound: llmclient.Llm, tally: modelmeter.Tally,
                 spans: modelmeter.Spans) -> None:
        self.bound = bound
        self.tally, self.spans = tally, spans

    def ask(self, system: str, prompt: str, picture: str) -> str:
        return self.ask_many(system, prompt, [picture])

    def ask_many(self, system: str, prompt: str, pictures: list[str]) -> str:
        with self.spans.timing():
            return self.bound.ask(system, prompt, self.tally, images=pictures,
                                  numbered=len(pictures) > 1,
                                  max_tokens=ANSWER_TOKENS)


def _review_page(path: str, page: pageframe.Page,
                 frame: pageframe.Frame, reason: str, fuzz: str,
                 asker: _Asker, *, plan: Planner, least: int) -> Outcome:
    mask = pageink.ink_mask(path, page.paper, fuzz, page.width, page.height,
                            least)
    if mask is None:
        return Outcome(page, None, "kept the trim's crop (its ink could not "
                       "be measured)")
    found = plan(page, frame, mask)
    if found is None:
        return Outcome(page, None, "kept the trim's crop (no ink found)")
    box = found.box
    steps = ["framed like the book's other pages" if found.framed
             else "cropped to its ink without specks"]
    before_strips = box
    for strip in found.bands:
        dest = "%s.strip-%s.jpg" % (path, strip.side)
        try:
            picture = render_strip(path, strip.region, dest)
            if not picture:
                continue
            marks = parse_strip(asker.ask(STRIP_SYSTEM,
                                          strip_prompt(strip.side), picture))
        finally:
            safety.remove_quietly(dest)
        if marks:
            box = pageframe.cut(box, strip)
            steps.append("cut the marks at the %s edge" % strip.side)
        elif marks is False:
            steps.append("kept the content at the %s edge" % strip.side)
    if box == page.box:
        return Outcome(page, None, "the trim's crop stands (%s)" % reason)
    regions = cut_regions(page, box)
    pictures: list[str] = []
    try:
        for side, region in regions:
            picture = render_strip(path, region, "%s.cut-%s.jpg" % (path, side))
            if not picture:
                return Outcome(page, None, "kept the trim's crop (could not "
                               "render what it cuts off for the model)")
            pictures.append(picture)
        verdict = (parse_review(asker.ask_many(
            REVIEW_SYSTEM, review_prompt([side for side, _ in regions]),
            pictures)) if pictures else (set(), ""))
    finally:
        for picture in pictures:
            safety.remove_quietly(picture)
    if verdict is None:
        return Outcome(page, None, "kept the trim's crop (the model's review "
                       "could not be read)")
    lost, why = verdict
    if lost:
        # A side the strips moved goes back to where the ink put it; one the
        # ink itself moved, back to the trim's.
        moved = {side for at, side in enumerate(pageframe.SIDES)
                 if box[at] != before_strips[at]}
        box = restored(box, before_strips, lost & moved)
        box = restored(box, page.box, lost - moved)
        steps.append("put back the %s side(s) the review found content on (%s)"
                     % (", ".join(sorted(lost)), why))
    if box == page.box:
        return Outcome(page, None, "the trim's crop stands (%s)"
                       % "; ".join(steps))
    return _recropped(page, box, steps, reason)


def restored(box: pageink.Box, original: pageink.Box,
             sides: Collection[str]) -> pageink.Box:
    """<box> with each of <sides> put back at least as far out as it is in
    <original>: what the review's "content was lost there" undoes."""
    left, top, right, bottom = box
    if "left" in sides:
        left = min(left, original[0])
    if "top" in sides:
        top = min(top, original[1])
    if "right" in sides:
        right = max(right, original[2])
    if "bottom" in sides:
        bottom = max(bottom, original[3])
    return left, top, right, bottom


def review_book(
    pages: Sequence[tuple[str, pageframe.Page]],
    *,
    plan: Planner,
    least: int,
    fuzz: str,
    book_name: str = "",
    models: Sequence[llmclient.Llm] | None = None,
    meter_file: str = "",
    review: Callable[..., Outcome] | None = None,
) -> Review:
    """What the review makes of the book whose pages are ``(path, page)`` - see
    the module. <plan> works out the crop of a page that stands out, from its
    ink without the areas of fewer than <least> cells
    (:func:`pageink.ink_mask`). Empty when nothing stands out, when the review
    is off, or when no model can be had."""
    review = review or functools.partial(_review_page, plan=plan, least=least)
    plain = [page for _path, page in pages]
    frames = pageframe.survey(plain)
    odd = pageframe.outliers(plain, frames)
    label = book_name or "book"
    found = Review()
    if not odd:
        return found
    if models is None:
        models = resolve_models()
    if not models:
        return found
    where = {page.name: path for path, page in pages}
    _detail("    %s: %d of %d page(s) cropped out of line with the rest - "
            "looked at again" % (label, len(odd), len(plain)))
    tally, spans = modelmeter.Tally(), modelmeter.Spans()
    try:
        for llm in models:
            try:
                with llm.serving(_detail) as bound:
                    if not bound.sees_images():
                        _detail("    %s does not see pictures"
                                % (bound.model or llm.name))
                        continue
                    asker = _Asker(bound, tally, spans)

                    def one(item, asker=asker):
                        page, frame, reason = item
                        try:
                            return review(where[page.name], page, frame,
                                          reason, fuzz, asker)
                        except llmclient.LlmError as error:
                            return Outcome(page, None, "kept the trim's crop "
                                           "(the model failed: %s)" % error)

                    outcomes = llmclient.at_once(odd, one, bound.lanes())
                    found.looked_at = len(outcomes)
                    for outcome in outcomes:
                        name = os.path.splitext(outcome.page.name)[0]
                        if outcome.box is not None:
                            found.boxes[outcome.page.name] = outcome.box
                            found.tighter += outcome.change == "tighter"
                            found.looser += outcome.change == "looser"
                            _log("%s: %s recropped %s" % (label, name,
                                                          outcome.note))
                        else:
                            _detail("    %s: %s %s" % (label, name,
                                                       outcome.note))
                    return found
            except llmclient.LlmError as error:
                _log("%s: the crop review failed on %s: %s"
                     % (label, llm.name, error))
        return found
    finally:
        if tally.requests:
            _detail("    " + modelmeter.rate_line(PURPOSE, spans.seconds, tally))
        if meter_file and tally.requests:
            modelmeter.record(meter_file, spans, tally)
