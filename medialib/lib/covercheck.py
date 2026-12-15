"""The rules a cover is held to, whether it was found online or a recording
already has it: big enough, and - under -A, where a model that sees can be
had - this recording's cover art, with the detail its size claims.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from medialib.lib import (
    aicover,
    imagecodecs,
    imagemagick,
    llmclient,
    llmroster,
    onlinecover,
    runcontext,
    thumbnails,
    toolcapture,
)
from medialib.lib.enums import lower_extension_of

# A cover with fewer megapixels than this is no cover worth keeping, and one
# found with fewer is not written: smaller than 500x500.
DEFAULT_MIN_MEGAPIXELS = 0.25

# What an image found may be kept as; anything else is turned into a JPEG.
_KEPT_IMAGE_SUFFIXES = {".jpg": ".jpg", ".jpeg": ".jpg", ".png": ".png"}


def image_size(path: str) -> tuple[int, int]:
    """An image file's (width, height), or (0, 0) when it cannot be read."""
    try:
        done = subprocess.run(
            imagemagick.identify_argv(["-ping", "-format", "%w %h\\n",
                                       imagecodecs.coder_prefixed(path)]),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
    except OSError:
        return 0, 0
    if done.returncode != 0:
        return 0, 0
    return onlinecover.largest_size(done.stdout.decode("utf-8", "replace"))


def pixels(size: tuple[int, int]) -> int:
    return size[0] * size[1]


def shown(size: tuple[int, int]) -> str:
    return "%dx%d" % size


def figure(value: float) -> str:
    return "%g" % value


def too_small(size: tuple[int, int], min_pixels: int) -> bool:
    """Whether a cover of ``size`` is under ``min_pixels``. One whose size
    could not be read is not, since nothing is known to be gained."""
    return 0 < pixels(size) < min_pixels


def under_minimum(size: tuple[int, int], min_pixels: int) -> str:
    """Why a cover of ``size`` is too small, or ""."""
    if not too_small(size, min_pixels):
        return ""
    return "%s, is under %s megapixels" % (shown(size),
                                           figure(min_pixels / 1e6))


def model_straight_away() -> tuple[bool, str]:
    """Whether a model searches for every cover straight away, the
    catalogues not asked first: under -A, where one can search and one can
    look. Else why not - "" without -A."""
    if not runcontext.get(runcontext.AI_VARIABLE):
        return False, ""
    if not aicover.enabled():
        return False, "the %s setting is off" % aicover.SWITCH_VARIABLE
    for task in (llmroster.COVER_SEARCH, llmroster.COVER_LOOK):
        models, why = llmroster.optional(task)
        if not models:
            return False, why
    return True, ""


def carried_cover(source: str, scratch: str) -> str:
    """The cover ``source`` carries, drawn out into ``scratch`` under the
    extension of its kind, or "" when none could be."""
    thumbnails.extract_source_cover(source, scratch)
    drawn = os.path.join(scratch, "tempCover.jpg")
    if not os.path.isfile(drawn) or os.path.getsize(drawn) == 0:
        return ""
    kind = onlinecover.image_kind(drawn)
    if kind and kind != "jpg":
        named = os.path.join(scratch, "tempCover." + kind)
        os.replace(drawn, named)
        return named
    return drawn


def settled_image(image: str, scratch: str, keep_png: bool,
                  stem: str = "found") -> str:
    """``image`` moved to ``scratch`` as found.jpg (or ``stem``.jpg) - or,
    with ``keep_png``, as a .png for a PNG - turned into a JPEG first where
    it is neither; "" when that fails."""
    kept = _KEPT_IMAGE_SUFFIXES.get("." + lower_extension_of(image))
    if kept and (kept == ".jpg" or keep_png):
        found = os.path.join(scratch, stem + kept)
        os.replace(image, found)
        return found
    found = os.path.join(scratch, stem + ".jpg")
    toolcapture.run(imagemagick.convert_argv(
        ["-quiet", imagecodecs.coder_prefixed(image), found]),
        warning="the cover found was not converted to a JPEG")
    return found if os.path.isfile(found) else ""


@dataclass
class Verdict:
    """What a cover was judged: ``why`` it is unfit, "" when it is fit;
    whether it is unfit only for being ``small`` - the right picture, worth
    keeping until a larger one is found; and, where it was not judged on
    sight, why not (``unseen``)."""

    why: str = ""
    small: bool = False
    unseen: str = ""


def judge(picture: str, output_name: str,
          subject: Callable[[], onlinecover.Subject], *, min_pixels: int,
          lookers: Sequence[llmclient.Llm], meter_file: str = "") -> Verdict:
    """The cover at ``picture`` judged: its size against ``min_pixels``,
    then, where there are ``lookers``, on sight by the first that sees, as a
    cover found online is (:func:`aicover.judge_cover`). ``output_name`` is
    what the recording is called; ``subject`` gives what it is looked for
    as, asked only when a model looks."""
    small = under_minimum(image_size(picture), min_pixels)
    if small:
        return Verdict("the cover, " + small, small=True)
    if not lookers:
        return Verdict()
    fit, said = aicover.judge_cover(picture, output_name, subject(),
                                    lookers=lookers, meter_file=meter_file)
    if fit is False:
        return Verdict("a model that sees finds it unfit"
                       + (": " + said if said else ""))
    if fit is None:
        return Verdict(unseen=said)
    return Verdict()
