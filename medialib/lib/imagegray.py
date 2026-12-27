"""Whether an image is greyscale: cheap enough to ask per page during a run.

A book of black-and-white scans often has colour covers, chapter openers or
inserts, while the interior pages are saved as 3-channel RGB with slight
scanner or JPEG chroma noise. Encoding those interior pages as monochrome AVIF
(4:0:0) drops the unused chroma planes and skips chroma encoding, while keeping
colour pages untouched.

Detection uses pixel chroma ``C = max(R, G, B) - min(R, G, B)`` (0-255) rather
than HSL saturation (which explodes on dark scanner noise) or mean chroma
(which misses a small coloured logo or panel):

- an image whose 99th-percentile chroma is at most :data:`CHROMA_THRESHOLD`
  (equivalently, at most :data:`COLOR_SHARE` of pixels exceed it) is greyscale,
  unless it has a coloured area (:func:`pageink.has_coloured_area`): a stamp,
  a signature or one coloured figure is less than that share of a page;
- anything above that, or any image that cannot be measured, is kept in colour.

When ``av1gpu --identify --identify-chroma`` has already measured the image on
the GPU, its ``chroma_p99`` figure is used directly. Otherwise the CPU checks
the header colorspace first (catching true 1-channel ``Gray`` files with no
decode) and falls back to a tiny 128x128 DCT-scaled thumbnail chroma check in
ImageMagick.
"""

from __future__ import annotations

import subprocess
from typing import NamedTuple

from medialib.lib import imagecodecs, imagemagick, pageink

__all__ = [
    "MODES",
    "DEFAULT_MODE",
    "CHROMA_THRESHOLD",
    "COLOR_SHARE",
    "STORED_SO",
    "Verdict",
    "from_identify",
    "is_monochrome",
    "judge",
    "judge_on_cpu",
    "went_out",
]

MODES = ("auto", "off", "always")
DEFAULT_MODE = "auto"

# Pixel chroma C = max(R, G, B) - min(R, G, B) on a 0-255 scale. 16 (~6.3 %)
# sits above ordinary JPEG 4:2:0 and scanner chroma noise while keeping faint
# colour art, logos and covers in colour.
CHROMA_THRESHOLD = 16
# Share of pixels that may exceed CHROMA_THRESHOLD and still count as noise:
# 1 % matches the 99th-percentile chroma reported by av1gpu --identify-chroma.
COLOR_SHARE = 0.01

# A coloured area: connected cells of the quarter-size page above this chroma,
# 16 of them being 16x16 pixels. On scans of black-and-white pages the fringes
# of the print reach 32 in areas of up to 7 cells and 48 in none, while the
# smallest coloured details measured 38 cells at 48.
AREA_CHROMA = 48
AREA_CELLS = 16

_THRESHOLD_PERCENT = "%.4f%%" % (100.0 * CHROMA_THRESHOLD / 255.0)
_THUMBNAIL_SIZE = "128x128"

# An AVIF's boxes stand before its picture data, in a few hundred bytes unless
# it carries a colour profile.
_AVIF_HEAD_BYTES = 1 << 16
_MONOCHROME_FLAG = 0x10
_JPEG_HINT = "256x256"


_NAMES = {True: "greys", False: "colour"}


class Verdict(NamedTuple):
    """Whether an image is greyscale, and what that was told by."""

    gray: bool
    why: str

    def __str__(self) -> str:
        return "%s (%s)" % (_NAMES[self.gray], self.why)


# An image of one channel, which its header says.
STORED_SO = Verdict(True, "stored so")
_UNMEASURED = Verdict(False, "it could not be measured")
_COLOURED_AREA = Verdict(False, "a coloured area")


def _told(value: float, limit: float, digits: int) -> str:
    """<value> to <digits> decimals, or to as many as it takes to stand on its
    own side of <limit>: 16.3 is not told as 16 where 16 is the limit."""
    while digits < 6 and (round(value, digits) <= limit) != (value <= limit):
        digits += 1
    return "%.*f" % (digits, value)


def _unless_coloured(verdict: Verdict, path: str,
                     size: tuple[int, int] | None = None) -> Verdict:
    """<verdict> on the image at <path>, or colour where it says greys and the
    image has a coloured area."""
    if not verdict.gray:
        return verdict
    try:
        coloured = pageink.has_coloured_area(path, AREA_CHROMA, AREA_CELLS,
                                             size)
    except OSError:
        coloured = None
    if coloured is None:
        return _UNMEASURED
    return _COLOURED_AREA if coloured else verdict


def _figure(entry: dict | None, name: str) -> float | None:
    """The number an identify entry has under <name>, or None."""
    value = entry.get(name) if isinstance(entry, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return None if value != value else value  # nan


def from_identify(entry: dict | None) -> Verdict | None:
    """What the ``chroma_p99`` of an ``av1gpu --identify --identify-chroma``
    JSON entry says of the image, or None when the entry carries none. It does
    not see a small coloured area, which :func:`judge` looks for."""
    value = _figure(entry, "chroma_p99")
    if value is None:
        return None
    return Verdict(value <= CHROMA_THRESHOLD, "chroma " + _told(value, CHROMA_THRESHOLD, 0))


def judge_on_cpu(path: str) -> Verdict:
    """Whether <path> is greyscale, measured on the CPU with ImageMagick.

    True 1-channel ``Gray`` files are answered by one header ping with no
    decode. Anything else is decoded to a 128x128 thumbnail (using libjpeg's
    DCT scaling for JPEGs) and checked for the share of pixels whose HCL
    chroma exceeds :data:`CHROMA_THRESHOLD`, and one that passes is looked
    over for a coloured area. Any error or unreadable answer
    is colour, so colour is never discarded on a guess.
    """
    source = imagecodecs.coder_prefixed(path)
    try:
        ping = subprocess.run(
            imagemagick.identify_argv(
                ["-ping", "-format", "%[colorspace]", source]),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    except OSError:
        return _UNMEASURED
    if ping.returncode != 0:
        return _UNMEASURED
    colorspace = ping.stdout.decode("utf-8", "replace").strip()
    if not colorspace:
        return _UNMEASURED
    if colorspace == "Gray":
        return STORED_SO
    try:
        probe = subprocess.run(
            imagemagick.convert_argv([
                "-define", "jpeg:size=%s" % _JPEG_HINT,
                source + "[0]",
                "-thumbnail", _THUMBNAIL_SIZE,
                "-colorspace", "sRGB",
                "-colorspace", "HCL",
                "-channel", "G", "-separate", "+channel",
                "-threshold", _THRESHOLD_PERCENT,
                "-format", "%[fx:mean]", "info:",
            ]),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    except OSError:
        return _UNMEASURED
    if probe.returncode != 0:
        return _UNMEASURED
    text = probe.stdout.decode("utf-8", "replace").strip()
    try:
        share = float(text)
    except ValueError:
        return _UNMEASURED
    if share != share or not 0.0 <= share <= 1.0:
        return _UNMEASURED
    return _unless_coloured(
        Verdict(share <= COLOR_SHARE,
                _told(100 * share, 100 * COLOR_SHARE, 1) + "% of it coloured"),
        path)


def judge(path: str, mode: str,
          identified: dict | None = None) -> Verdict:
    """Whether <path> should be encoded as monochrome under <mode>
    (``"auto"``, ``"off"``, or ``"always"``)."""
    if mode in ("off", "always"):
        return Verdict(mode == "always", mode)
    verdict = from_identify(identified)
    if verdict is None:
        return judge_on_cpu(path)
    highest = _figure(identified, "chroma_max")
    if highest is not None and highest <= AREA_CHROMA:
        return verdict
    width, height = (_figure(identified, side) for side in ("width", "height"))
    size = (int(width), int(height)) if width and height else None
    return _unless_coloured(verdict, path, size)


def is_monochrome(path: str) -> bool | None:
    """Whether the AVIF at <path> was written without colour, by the AV1
    configuration of its items (``av1C``); None when it names none. A
    transparent picture has a second item, whose plane is always monochrome,
    so one item in colour is a picture in colour."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(_AVIF_HEAD_BYTES)
    except OSError:
        return None
    # Behind the box's name: a version byte, the profile and level, and the
    # flags.
    flags = [part[2] for part in head.split(b"av1C")[1:] if len(part) > 2]
    if not flags:
        return None
    return all(flag & _MONOCHROME_FLAG for flag in flags)


def went_out(verdict: Verdict, path: str) -> str:
    """What <verdict> came to in the image written at <path>. An encoder told
    to write greys keeps the colour planes of some images - a transparent one,
    or one it holds as a palette - and the file has the last word."""
    written = is_monochrome(path)
    if written is None or written == verdict.gray:
        return str(verdict)
    return "%s, though judged %s" % (_NAMES[written], verdict)
