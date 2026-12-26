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
  (equivalently, at most :data:`COLOR_SHARE` of pixels exceed it) is greyscale;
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

from medialib.lib import imagecodecs, imagemagick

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

_THRESHOLD_PERCENT = "%.4f%%" % (100.0 * CHROMA_THRESHOLD / 255.0)
_THUMBNAIL_SIZE = "128x128"

# An AVIF's boxes stand before its picture data, in a few hundred bytes unless
# it carries a colour profile.
_AVIF_HEAD_BYTES = 1 << 16
_MONOCHROME_FLAG = 0x10
_JPEG_HINT = "256x256"


class Verdict(NamedTuple):
    """Whether an image is greyscale, and what that was told by."""

    gray: bool
    why: str

    def __str__(self) -> str:
        return "%s (%s)" % ("greys" if self.gray else "colour", self.why)


# An image of one channel, which its header says.
STORED_SO = Verdict(True, "stored so")
_UNMEASURED = Verdict(False, "it could not be measured")


def from_identify(entry: dict | None) -> Verdict | None:
    """Whether an ``av1gpu --identify --identify-chroma`` JSON entry describes
    a greyscale image, or None when the entry carries no ``chroma_p99``."""
    if not isinstance(entry, dict):
        return None
    value = entry.get("chroma_p99")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value != value:  # nan
        return None
    return Verdict(value <= CHROMA_THRESHOLD, "chroma %.0f" % value)


def judge_on_cpu(path: str) -> Verdict:
    """Whether <path> is greyscale, measured on the CPU with ImageMagick.

    True 1-channel ``Gray`` files are answered by one header ping with no
    decode. Anything else is decoded to a 128x128 thumbnail (using libjpeg's
    DCT scaling for JPEGs) and checked for the share of pixels whose HCL
    chroma exceeds :data:`CHROMA_THRESHOLD`. Any error or unreadable answer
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
    return Verdict(share <= COLOR_SHARE,
                   "%.1f%% of it coloured" % (100 * share))


def judge(path: str, mode: str,
          identified: dict | None = None) -> Verdict:
    """Whether <path> should be encoded as monochrome under <mode>
    (``"auto"``, ``"off"``, or ``"always"``)."""
    if mode in ("off", "always"):
        return Verdict(mode == "always", mode)
    verdict = from_identify(identified)
    if verdict is not None:
        return verdict
    return judge_on_cpu(path)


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
