"""convert-images: a tree of images converted to AVIF, WebP or JPEG XL - or,
with -r, back to JPEG - into a mirrored output tree.

The interesting half is -c, the crop. What a `-trim` took off, measured as a
percentage of the original edge, is what decides what the trim MEANT: below the
minimum it found no margin worth removing, above the maximum it is cutting into
the picture rather than removing a border, and past the blank threshold there was
nothing on the page at all.

The other half is what this command declines to do. An image whose file size is
already below what its format, size and content need is STARVED: whatever is left
of it is all there is, and encoding it again spends a second generation of loss
on a picture that had none to spare. Those are left alone unless -a says
otherwise. The model behind the verdict is medialib/lib/imagebitrate.py.

Every conversion is one ImageMagick call whose output is checked and whose stderr
is silenced, so the tools are asked for up front: a missing ImageMagick would
otherwise read as a run in which no image could be converted.

Except where a GPU can do it: a plain AVIF run hands every image av1gpu can
take to the card first, in batches, and what the card did not write goes to
ImageMagick after it. medialib/lib/av1gpu.py says which images those are.
"""

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from medialib.launch import launch
from medialib.lib import (
    adequacy,
    av1gpu,
    clioptions,
    encodercalibration,
    enums,
    errorlog,
    formatting,
    hostmem,
    imagebitrate,
    imagecodecs,
    imagegray,
    imagemagick,
    pageink,
    ramscratch,
    redo,
    resolutionlimit,
    runcontext,
    runlog,
    safety,
    toolcapture,
    tooldeps,
    treewalk,
    workerpool,
)
from medialib.lib.runlog import log

USAGE_HEAD = """Usage:
    {program} [options] <inputDir> <outputDir>
Options:"""

# -e writes the first of enums.IMAGE_CODECS unless it is told another one. Which
# format that is belongs to the list rather than to this line: the list is in
# preference order, so the default follows a change to it.
DEFAULT_FORMAT = enums.IMAGE_CODECS[0]

# The top of the -s range, and why it is checked rather than passed through.
#
# The AVIF encoder REFUSES a speed above this instead of clamping it:
# `heic:speed=10` fails with "Invalid parameter value" and leaves a ZERO-BYTE
# file behind. With stderr silenced that is a whole run of empty images and no
# word about why, so the number is settled before the first conversion.
# Measured against ImageMagick 7.1.2-30 (libheif 1.23.1), where 0-9 all encode
# and 10 and above do not.
MAX_SPEED = 9
DEFAULT_SPEED = 5

# -u, the AVIF chroma subsampling. libheif's own default is 4:2:0, which stores
# colour at half the width and half the height of the picture: invisible on a
# photograph, a coloured fringe on the thin lines and lettering of a comic page.
# 4:4:4 is AV1's High profile - every software decoder reads it, some hardware
# ones do not. WebP has no lossy 4:4:4 to ask for, and JPEG XL does not
# subsample colour in the first place, so there is nothing for -u to change in
# either and it is refused rather than accepted and ignored.
CHROMAS = ("420", "444")
DEFAULT_CHROMA = "420"
CHROMA_DEFINE = "heic:chroma"
CHROMA_FORMAT = "avif"

# -g, monochrome encoding: auto checks each image's chroma (fast header ping
# for 1-channel Gray, tiny thumbnail chroma check for RGB, or av1gpu's
# --identify-chroma when available) so colour covers and inserts stay in colour
# while greyscale interior pages are written as monochrome (4:0:0).
GRAYSCALE_MODES = imagegray.MODES
DEFAULT_GRAYSCALE = imagegray.DEFAULT_MODE


def _spoken_list(words) -> str:
    """The formats the way a sentence reads them - "avif, webp or jxl".

    The page below and the check under it are both generated from
    :data:`enums.IMAGE_CODECS`, so a codec added there is offered and accepted
    together. Written out by hand, the two drift and the page ends up
    advertising a format the check refuses.
    """
    words = list(words)
    if len(words) < 2:
        return "".join(words)
    return "%s or %s" % (", ".join(words[:-1]), words[-1])


REDO_PARTS = (redo.OUTPUT,)

OPT_SPEC = """
h |  | Print this help page.
c |  | Trim the plain margins off each image.
a |  | convert every image, including one whose file size says it is
                    already starved. Without it such an image is left alone.
r |  | Convert images of the -e format back to JPEG.
e | <format> | output encoding: {formats}, default {default}
u | <chroma> | AVIF chroma: {chromas}. 444 keeps colour at full resolution,
                    420 at a quarter of it; 444 gives sharper coloured lines and
                    larger files. Default {chroma}. AVIF only.
g | <mode> | monochrome encoding: {grayscales}. auto encodes greyscale images
                    as monochrome while keeping colour ones in colour; always
                    forces monochrome; off leaves colour planes on every image.
                    Default {grayscale}.
j | <jobs> | Caps the number of encoders.
                    Default: what the cores allow, or what the RAM holds of
                    the largest image in the input, whichever is fewer.
Q | <quality> | Encoder quality; higher is better and larger. Default 60.
s | <speed> | av1 speed preset {speeds}, lower is slower, default {speed}
m | <maxRes> | The largest an image is kept; larger ones are scaled down,
                    none is scaled up: a height in pixels (2960h or 2960) or
                    width (2000w), a resolution (300dpi), or none for no
                    limit. An image that names no resolution counts as an A4
                    sheet. Default: the imageMaxResolution setting, and no
                    limit without it.
f | <fuzz> | With -c: how many percent a colour may differ from the margin
                    and still be trimmed. Default 10.
k |  | Measure what the GPU encoder has to be asked for to
                    match the CPU, on crops of the images in <inputDir>, and
                    save it. Works in <outputDir>; converts nothing.
{redo}
""".format(redo=redo.option(REDO_PARTS),
           formats=_spoken_list(enums.IMAGE_CODECS), default=DEFAULT_FORMAT,
           speeds="0-%d" % MAX_SPEED, speed=DEFAULT_SPEED,
           chromas=" or ".join(CHROMAS), chroma=DEFAULT_CHROMA,
           grayscales=_spoken_list(GRAYSCALE_MODES),
           grayscale=DEFAULT_GRAYSCALE)

# The format has to be one this command can write, or a typo would only surface
# as a per-image failure deep into the run; the speed preset has to be a number,
# because each format's own effort setting is derived from it. Both are settled
# here. The choices are joined with an ESCAPED pipe, because the spec is a wire
# format whose fields are separated by a plain one: `\|` is how a field says "a
# literal pipe of my own". Written with a bare pipe, the kind ends at the first
# codec and every other one is refused.
OPT_CHECKS = """
e | enum:{formats} | output encoding
s | int:0:{top} | speed preset
u | enum:{chromas} | chroma
g | enum:{grayscales} | grayscale mode
m | resolution | maximum resolution
""".format(formats="\\|".join(enums.IMAGE_CODECS), top=MAX_SPEED,
           chromas="\\|".join(CHROMAS),
           grayscales="\\|".join(GRAYSCALE_MODES))

# The setting -m overrides.
MAX_RESOLUTION_VARIABLE = "imageMaxResolution"

OPT_VARS = ("c:crop a:alwaysConvert r:reverse e:outputFormat u:chroma "
            "g:grayscale j:jobs Q:quality s:speedPreset m:maxRes f:fuzz "
            "k:calibrate R:redo")
OPT_COLUMN = 20
OPT_LONG = ("h:help c:crop a:always r:reverse e:encoding u:chroma g:grayscale "
            "j:jobs Q:quality s:speed m:max-resolution f:fuzz k:calibrate "
            "R:redo")

# One conversion spans about this many threads, so the pool is the cores divided
# by it.
THREADS_PER_CONVERSION = 4.0
# Except where AVIF's speed moves it, measured on a 2560x3473 scan with
# ImageMagick 7.1.2 and libheif's aom: the fast end spends less of each page in
# the encoder's threaded search, so each conversion holds fewer cores. Chroma
# made no difference worth a column.
AVIF_THREADS_BY_SPEED = {9: 2.5, 8: 3.5, 7: 3.5, 5: 4.5}


def threads_per_conversion(image_format: str, speed: int) -> float:
    """How many cores one conversion keeps busy at this -s."""
    if image_format != "avif":
        return THREADS_PER_CONVERSION
    return AVIF_THREADS_BY_SPEED.get(speed, THREADS_PER_CONVERSION)


# What one encoder holds in RAM per pixel of an 8-bit image: the pixel data
# and the working buffers around it. A budget, not an exact cost - the point
# is to run no more encoders than the RAM can carry the LARGEST image the run
# is asked for, and a budget that is off by a factor still keeps the run
# alive where an unbounded pool dies.
BYTES_PER_PIXEL = 8


def _mem_available() -> int:
    """The RAM the kernel says another process may take, in bytes; 0 when it
    cannot be read, which leaves the pool to the cores alone."""
    return hostmem.available_ram_bytes()


def _default_jobs(state, work, core_jobs: int, threads: float) -> int:
    """The pool the cores allow, capped by what the RAM holds of the largest
    image in <work>: an encoder that dies of memory is what the -j that used
    to be the answer to it is for, and the largest image is the one that
    costs it. The sizes are a header read each, asked <core_jobs> at a time,
    as the GPU's road asks its own.

    Said under -v: the width that came out, and what bounded it."""
    with ThreadPoolExecutor(max_workers=core_jobs) as pool:
        largest = max([0] + list(pool.map(state._pixels, work)))
    mem = _mem_available()
    if largest and mem:
        fits = mem // (largest * BYTES_PER_PIXEL)
        if fits < core_jobs:
            # When even one copy does not fit, one encoder still runs: the
            # unbounded pool it replaces ran the same image and died of it.
            jobs = max(1, fits)
            runlog.detail("%d encoder(s) at once - the RAM fits %d of the "
                          "largest image (%s at %d bytes a pixel), fewer than "
                          "the %d the %d core(s) allow" %
                          (jobs, fits, formatting.fmt_bytes(
                              largest * BYTES_PER_PIXEL), BYTES_PER_PIXEL,
                           core_jobs, runlog.cpu_count()))
            return jobs
        runlog.detail("%d encoder(s) at once - %d core(s), %g thread(s) a "
                      "conversion; the RAM fits %d of the largest image" %
                      (core_jobs, runlog.cpu_count(), threads, fits))
        return core_jobs
    runlog.detail("%d encoder(s) at once - %d core(s), %g thread(s) a "
                  "conversion" % (core_jobs, runlog.cpu_count(), threads))
    return core_jobs

# Set by a run that encodes the images of many of these runs together, one of
# these per book: the folder this run writes the manifest of its pages into.
# Under it this run only sorts the pages - which go to the card, which to the
# CPU, and with what call - and encodes none of them.
LANE_VARIABLE = "imageGpuLane"
LANE_MANIFEST = "manifest"
# Set by a run that decided some pages' -c crop itself (convert-comics' crop
# review): a JSON file of {page: [width, height, left, top]}, the page named
# as it is under <inputDir>, lower-cased. Such a page is cut to that box
# instead of being trimmed.
CROP_BOXES_VARIABLE = "imageCropBoxes"
# Set by a run that already measured some pages' colour: a JSON file of
# {page: [whether it is greyscale, what that was told by]}, the page named as
# above. Under -g auto such a page is not measured again.
GRAY_PAGES_VARIABLE = "imageGrayPages"
# A file where this run leaves, under -v, how each page went out and what that
# was judged on, for the run that started it to say: one JSON list a line, the
# page and the words.
GRAY_REASONS_VARIABLE = "imageGrayReasons"
# Set beside LANE_VARIABLE by a run whose lane measures the colour of the
# card's pages itself, for many books in one call: under -g auto they are listed
# undecided rather than each measured here on the CPU.
LANE_GRAY_VARIABLE = "imageGpuLaneGray"

# The width half of every -resize geometry. Only the height is ever capped (-m),
# so the width is given a value no page can reach: "no limit" and "cap the height
# at N" then take the same code path instead of needing two geometries.
UNBOUNDED_EDGE = 10000


class Format(NamedTuple):
    """One output format: the bit depth it is written at, the define its
    encoder takes its effort under, and the two ends of that encoder's own
    scale - the value meaning "slowest" and the value meaning "fastest"."""

    depth: int
    effort: str
    slowest: int
    fastest: int

    def level(self, speed: int) -> int:
        """<speed> from the -s scale, as this encoder's own effort number.

        Linear between the two ends, so -s 0 is exactly `slowest` and -s
        MAX_SPEED exactly `fastest` whichever direction the encoder counts in.
        The step is computed on the DISTANCE and then added or subtracted,
        because a negative span through floor division rounds the wrong way -
        `5 * -6 // 9` is -4, not -3, which would put WebP a method out.
        """
        step = speed * abs(self.fastest - self.slowest) // MAX_SPEED
        if self.fastest >= self.slowest:
            return self.slowest + step
        return self.slowest - step


# How each of enums.IMAGE_CODECS is asked for, which is the whole of what
# differs between them.
#
# AVIF and JPEG XL are written 10-bit even from 8-bit sources: at these quality
# levels the extra headroom costs almost nothing and keeps flat gradients from
# banding. WebP has no more than 8 bits to be written at. The JPEG XL header
# records 16 rather than 10: ImageMagick's JXL writer only offers integer
# samples of 8 or 16 bits, so it stores any depth above 8 as 16.
#
# The effort setting is where they disagree most, in name AND in direction.
# AVIF counts a SPEED, so its slowest end is 0; WebP's method and JPEG XL's
# effort both count effort, so theirs are 6 and 9. -s stays the single knob -
# the av1 speed of its own name - and each encoder's scale is walked from its
# own slow end to its own fast one, so turning -s down asks for a slower encode
# in every format rather than in one of them.
#
# Every bound below was measured against ImageMagick 7.1.2-30, not read off a
# manual page: webp:method refuses 7, and jxl:effort is silently CLAMPED
# outside 1-9 rather than refused, which is the worse of the two failures
# because nothing says it happened.
FORMATS = {
    "avif": Format(depth=10, effort="heic:speed", slowest=0, fastest=9),
    "webp": Format(depth=8, effort="webp:method", slowest=6, fastest=0),
    "jxl": Format(depth=10, effort="jxl:effort", slowest=9, fastest=1),
}

# The same perceived quality needs a higher number in JPEG than in AVIF.
JPEG_QUALITY_BONUS = 25

# What a trim took off, in percent of the original edge, and what each threshold
# means about it.
MIN_TRIM_PERCENT = 1
MAX_TRIM_PERCENT = 20
BLANK_TRIM_PERCENT = 99

# Ink in a margin smaller than this many cells of the mask is a speck, which
# the trim leaves out (pageink.ink_mask). A single-cell speck dilates to 9
# cells, a 2x2 one to 16; the digit of a page number is several dozen.
#
# av1gpu's --trim-specks tells a speck by another rule, a dense neighbourhood
# rather than a connected area. On 4,009 scanned pages this limit and that rule
# agreed to within 16 pixels on 98 %, so a page is trimmed alike on the card
# and on the CPU.
SPECK_CELLS = 24

# How light, in percent, the corners around a trimmed margin must be for it to
# count as paper. The measure is HSL lightness, the mean of a pixel's largest and
# smallest sRGB channel, so reaching 80 needs every channel at 60% or more: a
# saturated colour peaks at 50 however bright it looks, and only near-white,
# off-white, light grey and pale tints get there. Measured with ImageMagick
# 7.1.2-18:
#
#   white 100   cream #f5ecd7 90   pale blue #d0e8ff 91   pale yellow #fff0c0 88
#   grey 80% 80   grey 79% 79   grey 70% 70   grey 50% 50
#   pure red 50   pure yellow 50   dark blue #2050a0 38   dark red #8b0000 27
#
# On 3300 comic pages whose trim took a margin, the paper ones read 84 or more
# and nearly all of them 100; the near-black frames read 13 and the coloured
# cover frames 26-68.
LIGHTNESS_THRESHOLD = 80

# The probe's four corners and what each prints: its colour, which is what the
# border is drawn in, and its lightness.
_CORNERS = ("0,0", "w-1,0", "0,h-1", "w-1,h-1")
_CORNER_FORMAT = "".join(
    "%%[pixel:p{%s}] %%[fx:100*p{%s}.lightness]\n" % (at, at)
    for at in _CORNERS)

# The stems a disambiguated output has to look out for: two sources in one folder
# sharing a stem would otherwise map to the same converted name. Every extension
# this command reads or writes counts, in either case - the tree is lower-cased
# later in the run, not before this is computed - so a format added above is
# covered here without anybody having to add it twice.
_SAME_STEM = frozenset(
    spelling
    for extension in enums.IMAGE_EXTENSIONS + enums.IMAGE_CODECS
    for spelling in (extension, extension.upper()))


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        checks=OPT_CHECKS,
        column=OPT_COLUMN,
    ))


def disambiguated_output(relative: str, new_extension: str, input_dir: str,
                         output_dir: str) -> str:
    """Where this image's conversion goes.

    Normally the mirrored path with the new extension; but when another source in
    the same folder shares the stem - a.jpg and a.png would both become a.avif -
    the source extension is folded into the name so the two cannot clobber one
    another. Deterministic, so each worker can compute it alone, and stable
    across re-runs so the resume check keeps working.
    """
    relative_dir, _, file_name = relative.rpartition("/")
    stem, _, extension = file_name.rpartition(".")
    if not stem:                       # a name with no dot at all
        stem, extension = file_name, ""
    prefix = relative_dir + "/" if relative_dir else ""

    same_stem = 0
    directory = os.path.join(input_dir, relative_dir) if relative_dir \
        else input_dir
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                name = entry.name
                if not name.startswith(stem + "."):
                    continue
                if name.rpartition(".")[2] in _SAME_STEM:
                    same_stem += 1
    except OSError:
        pass

    if same_stem > 1:
        return os.path.join(output_dir,
                            "%s%s-%s.%s" % (prefix, stem, extension,
                                            new_extension))
    return os.path.join(output_dir, "%s%s.%s" % (prefix, stem, new_extension))


def _parse_size(text: str) -> tuple[int, int] | None:
    """``identify -format "%w %h"``'s answer as (width, height), or None when
    it is not one."""
    words = text.split()
    if len(words) != 2:
        return None
    try:
        return int(words[0]), int(words[1])
    except ValueError:
        return None


def _parse_box(text: str) -> tuple[int, int, int, int] | None:
    """``identify -format %@``'s trim box, ``WxH+X+Y``, as (width, height,
    left, top), or None when it is not one. A blank page's box is empty, 0x0,
    which is what makes the trim's verdict "blank"."""
    size, _, offsets = text.strip().partition("+")
    try:
        width, height = (int(part) for part in size.split("x"))
        left, top = (int(part) for part in offsets.split("+"))
    except ValueError:
        return None
    return width, height, left, top


def _parse_corners(text: str) -> tuple[str, float] | None:
    """The corner probe's four ``<colour> <lightness>`` lines as the
    (colour, lightness) of the margin they surround, or None when they are not
    four such lines.

    The margin is the second-darkest corner: light when at least three of the
    four are. One corner may be a speck, a scanner's shadow or a picture running
    off the page - the trim then took the margin from the other sides - and it is
    outvoted; two dark corners are a dark edge, and that is part of the picture.
    """
    corners = []
    for line in text.strip().split("\n"):
        parts = line.split(" ")
        if len(parts) != 2:
            return None
        try:
            lightness = float(parts[1])
        except ValueError:
            return None
        if lightness != lightness:      # nan
            return None
        corners.append((parts[0], lightness))
    if len(corners) != len(_CORNERS):
        return None
    return sorted(corners, key=lambda corner: corner[1])[1]


def trim_verdict(width: int, height: int, cut: tuple[int, int] | None,
                 corner: Callable[[], tuple[str, float] | None]
                 ) -> tuple[str, str, int, float]:
    """What a -c trim meant, from how much it took off a <width> x <height>
    page: ``(verdict, colour, border, lightness)``, the verdict being "blank",
    "trimmed" or "converted". <cut> is the trimmed size, None when it could not
    be measured. <colour> and <lightness> are what the corners read as, when
    they were read: for a margin, and for a whole conversion whose margin was
    measured and judged dark - "" and 0.0 when they were not.

    Past BLANK_TRIM_PERCENT in either direction there was nothing on the page.
    Between MIN_ and MAX_TRIM_PERCENT in both, the trim took a margin - if the
    corners are light enough to be one. <corner> is only asked then, because it
    costs a call of its own; what it answers is the colour, and the border is
    the thin margin given back so the content does not end flush with the edge.
    Anything else is converted whole.

    A box with no width but some height, or the other way round, is not
    blank: ImageMagick's edges met there - the page holds two flat colours,
    split across it, and each corner's colour runs to the middle. It is kept
    whole, as av1gpu's --skip-blank keeps it, so the card and the CPU decide
    such a page alike.
    """
    if cut is None or (0 in cut and cut != (0, 0)):
        return "converted", "", 0, 0.0
    width_diff = width - cut[0]
    height_diff = height - cut[1]
    min_w = width * MIN_TRIM_PERCENT // 100
    min_h = height * MIN_TRIM_PERCENT // 100
    if (width_diff > width * BLANK_TRIM_PERCENT // 100
            or height_diff > height * BLANK_TRIM_PERCENT // 100):
        return "blank", "", 0, 0.0
    in_band = (min_w <= width_diff <= width * MAX_TRIM_PERCENT // 100
               and min_h <= height_diff <= height * MAX_TRIM_PERCENT // 100)
    if in_band:
        found = corner()
        if found is not None and found[1] >= LIGHTNESS_THRESHOLD:
            return "trimmed", found[0], min(min_w, min_h), found[1]
        # The margin was measured and judged: say what it read as, so the
        # verdict can be checked against the same figure it was reached on.
        if found is not None:
            return "converted", found[0], 0, found[1]
    return "converted", "", 0, 0.0


def _trim_note(width: int, height: int, cut: tuple[int, int] | None,
               verdict: str, colour: str, border: int,
               lightness: float) -> str:
    """What a -c trim verdict was reached on, for -v - the how-much and the
    corners it was judged on, nothing else: the margin given back, the
    lightness that made it paper or did not, the share past which there was
    nothing on the page. The fragment after "<page>: " - a caller says the
    page; under a lane the lane's run says it, by the book the page is in."""
    if cut is None:
        return ("converted whole - the trim could not be measured, so the page "
                "was encoded as stored")
    across = 100.0 * (width - cut[0]) / width
    down = 100.0 * (height - cut[1]) / height
    if verdict == "blank":
        return ("blank - the trim took %.1f%% of the width and %.1f%% of the "
                "height, past the %d%% that leaves a page"
                % (across, down, BLANK_TRIM_PERCENT))
    if verdict == "trimmed":
        return ("trimmed %dx%d to %dx%d - the corners read %s at %.0f, %d px "
                "of margin given back"
                % (width, height, cut[0], cut[1], colour, lightness, border))
    # converted whole: either side out of the margin band, or a margin that
    # was measured and judged dark.
    in_band = (width * MIN_TRIM_PERCENT // 100 <= width - cut[0]
               <= width * MAX_TRIM_PERCENT // 100
               and height * MIN_TRIM_PERCENT // 100 <= height - cut[1]
               <= height * MAX_TRIM_PERCENT // 100)
    if in_band:
        if colour:
            return ("converted whole - the trim took %.1f%% of the width and "
                    "%.1f%% of the height, but the corners read %s at %.0f, "
                    "dark for the %d%% that is paper"
                    % (across, down, colour, lightness, LIGHTNESS_THRESHOLD))
        return ("converted whole - the trim took %.1f%% of the width and "
                "%.1f%% of the height, and the corners could not be read"
                % (across, down))

    def band(side: str, full: int, gone: int, percent: float) -> str:
        if gone < full * MIN_TRIM_PERCENT // 100:
            return ("%.1f%% of %s, short of the %d%% that would be a margin"
                    % (percent, side, MIN_TRIM_PERCENT))
        if gone > full * MAX_TRIM_PERCENT // 100:
            return ("%.1f%% of %s, past the %d%% that would be a margin"
                    % (percent, side, MAX_TRIM_PERCENT))
        return ""

    clauses = [c for c in (band("the width", width, width - cut[0], across),
                           band("the height", height, height - cut[1], down))
               if c]
    return "converted whole - the trim took %s" % " and ".join(clauses)


def gpu_trim_arguments(fuzz: str) -> list[str]:
    """av1gpu's options for deciding a -c trim on the card as
    :func:`trim_verdict` does: the margin given back, the share a trim must
    take, the corners' lightness, and the share past which a page is blank.
    <fuzz> is the -fuzz value, "10%"."""
    return ["--trim", "--fuzz", fuzz,
            "--trim-margin", "%d%%" % MIN_TRIM_PERCENT,
            "--trim-limits", "%d%%,%d%%" % (MIN_TRIM_PERCENT, MAX_TRIM_PERCENT),
            "--trim-lightness", str(LIGHTNESS_THRESHOLD),
            "--skip-blank", str(BLANK_TRIM_PERCENT),
            "--trim-specks", str(pageink.MASK_SCALE)]


def box_and_corners(source: str, fuzz: str, width: int, height: int):
    """``(box, corners)`` of a <width> x <height> page: the trim's box as
    :func:`_parse_box` reads it and the corners as :func:`_parse_corners`
    does, from one decode - the box measured on the page as stored, the
    corners after an sRGB conversion, so that a CMYK or greyscale page is
    measured in the channels the lightness is defined on. Either is None when
    it cannot be read, a page of several frames included.

    Where the corners are paper, the box leaves out the dust specks in the
    margin that would hold the trim out (:func:`pageink.box_without_specks`, a
    second decode), as the card's ``--trim-specks`` does: a page of nothing
    but specks is then blank."""
    answer = subprocess.run(
        imagemagick.convert_argv(
            [imagecodecs.coder_prefixed(source), "-fuzz", fuzz,
             "-format", "%@\n", "-write", "info:",
             "-colorspace", "sRGB", "-format", _CORNER_FORMAT, "info:"]),
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if answer.returncode != 0:
        return None, None
    lines = answer.stdout.decode("utf-8", "replace").strip().split("\n")
    if len(lines) != 1 + len(_CORNERS):
        return None, None
    box = _parse_box(lines[0])
    corners = _parse_corners("\n".join(lines[1:]))
    if (box is None or corners is None or corners[1] < LIGHTNESS_THRESHOLD
            or 0 in box[:2]):
        return box, corners
    cut_w, cut_h, left, top = box
    kept = pageink.box_without_specks(
        source, corners[0], fuzz, width, height,
        (left, top, left + cut_w, top + cut_h), SPECK_CELLS)
    if kept is None:
        return (0, 0, 0, 0), corners
    return (kept[2] - kept[0], kept[3] - kept[1], kept[0], kept[1]), corners


def cpu_trim(entry: dict):
    """The CPU's encode of a page listed for the card to trim (``"trim"`` in
    its manifest line) that the card did not write: the trim decided here, as
    it would have been had the page never been the card's. ``(argv, verdict,
    note)``, argv None for a blank page, the note what the verdict was
    reached on - which the lane's run says under -v, by the book the page is
    in."""
    width, height = entry["size"]
    box, corners = box_and_corners(entry["input"], entry["fuzz"], width,
                                   height)
    cut = box[:2] if box else None
    verdict, colour, border, lightness = trim_verdict(
        width, height, cut, lambda: corners)
    note = _trim_note(width, height, cut, verdict, colour, border, lightness)
    argv = entry["cpu"]
    if verdict == "blank":
        return None, verdict, note
    if verdict == "trimmed":
        assert box is not None
        at = argv.index(imagecodecs.coder_prefixed(entry["input"])) + 1
        argv = argv[:at] + ["-crop", "%dx%d+%d+%d" % box, "+repage",
                            "-bordercolor", colour, "-border",
                            str(border)] + argv[at:]
    return argv, verdict, note


def encode_arguments(options, source, out, extra=(), grayscale: bool = False,
                     resize=None):
    """The conversion, in whichever format <options> asks for.

    <extra> goes between the source and the resize, which is where an
    operation on the loaded image has to sit. <resize> is what scales the
    image, where that is not the run's own cap.

    -depth is the one setting that must come AFTER the source. Placed before
    it, it is a read setting: it tells the decoder how to read the source
    and the image keeps the source's own depth. The encoder then writes
    whatever the source had. An 8-bit JPEG came out as 8-bit AVIF, and a
    16-bit PNG came out as 12-bit AVIF, which is profile 2 and which many
    decoders cannot play. Placed just before the output, it sets the depth
    of the image being written, whatever the source was.
    """
    chosen = FORMATS[options["format"]]
    # Named only when it is not the encoder's own default, so a run that
    # does not ask leaves the encoder's own choice alone. Monochrome output has
    # no chroma planes to configure.
    chroma = (["-define", "%s=%s" % (CHROMA_DEFINE, options["chroma"])]
              if options["chroma"] != DEFAULT_CHROMA and not grayscale else [])
    color = ["-colorspace", "Gray"] if grayscale else []
    return ["-format", options["format"],
            "-quality", str(options["quality"]),
            "-define", "%s=%d" % (chosen.effort,
                                  options["effortLevel"]),
            *chroma,
            imagecodecs.coder_prefixed(source), *extra,
            *(["-resize", options["maxResCommand"]] if resize is None
              else resize),
            *color,
            "-depth", str(chosen.depth), out]


class Run:
    """One conversion run: the settled options, and the counters its workers
    share through files because they are separate processes."""

    def __init__(self, input_dir, output_dir, counter_dir, options, total):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.counter_dir = counter_dir
        self.options = options
        self.total = total
        # The header reads the pool's RAM bound makes in the parent, by the
        # name the workers use: a size read once is not read again.
        self._pixels_by_name = {}
        self._gray_by_name: dict[str, imagegray.Verdict] = {}
        self._identified: dict[str, dict] = {}
        self._shares: dict[str, float] = {}
        self.again = redo.NOTHING
        # When the CPU's pool began, which is when the GPU's chunks ended.
        self.cpu_started = 0.0

    # --- the counters and the one progress line ---------------------------
    def record(self, category: str, label: str, path: str,
               stream=None, pixels: int = 0, road: str = "cpu") -> None:
        """Bump the global counter and this category's, then print one clean
        line. The lock serialises both across the parallel workers - or, without
        flock, takes nothing and the line comes out unnumbered. Under -q only
        the error line is printed; the counting goes on regardless.

        <pixels> is what an encode was given, added to <road>'s total for the
        closing report's speed: "cpu" or "gpu"."""
        out = sys.stderr if stream is None else stream
        with open(os.path.join(self.counter_dir, "lock"), "w") as handle, \
                runlog.take_lock(handle):
                current = self._bump("current")
                self._bump(category)
                if category in ("converted", "trimmed"):
                    self._bump(road + "Images")
                    self._bump(road + "Pixels", pixels)
                line = "%s%s: %s\n" % (
                    runlog.counted_prefix(current, self.total), label, path)
                if category in ("notFound", "failed"):
                    out.write(line)
                else:
                    runlog.say(line, out)

    def _bump(self, name: str, amount: int = 1) -> int:
        path = os.path.join(self.counter_dir, name)
        try:
            with open(path) as handle:
                value = int(handle.read() or "0")
        except (OSError, ValueError):
            value = 0
        value += amount
        with open(path, "w") as handle:
            handle.write(str(value))
        return value

    def counter(self, name: str) -> int:
        try:
            with open(os.path.join(self.counter_dir, name)) as handle:
                return int(handle.read() or "0")
        except (OSError, ValueError):
            return 0

    def is_done(self, out: str) -> bool:
        """Whether the image <out> is made of stays as it is: its output is
        there, and -R does not ask for it again."""
        return os.path.isfile(out) and self.again.keeps(redo.OUTPUT, out, out)

    # --- the conversions --------------------------------------------------
    def _convert(self, arguments) -> int:
        # Replayed and kept when it fails: the image it was making is missing.
        return toolcapture.watched(imagemagick.convert_argv(arguments),
                                   tool="ImageMagick",
                                   stdout=subprocess.DEVNULL).returncode

    def _encode(self, arguments, relative: str, out: str,
                category: str = "converted", label: str = "CONV",
                pixels: int = 0) -> None:
        """One encode, counted by what it did: <category> once ImageMagick has
        written <out>, FAILED when it did not - its replay and the error log
        say why. Counted after the call, not before, so the closing figures
        are of images on disk; and an exit 0 that left no file is a failure
        like any other.

        <out>, the last of <arguments>, is written under a hidden name beside
        it and renamed onto it only once ImageMagick has finished: a run
        skips any image whose output exists, so the half-written file of an
        encoder killed midway must never carry the real name."""
        staged = _staged_output(out)
        status = self._convert(list(arguments[:-1]) + [staged])
        killed = status == 137 or status < 0
        if status == 0 and _written(staged):
            # A rename within one folder: the output's name holds nothing or
            # the whole image, at every moment. Not safety.replace_file, which
            # refuses a hidden name - and an input's own hidden name is one an
            # output may carry.
            try:
                os.replace(staged, out)
                self.again.done(redo.OUTPUT, out)
                self.record(category, label, relative, pixels=pixels)
                self._say_gray(relative, out)
                return
            except OSError as error:
                errorlog.record("output-check", "%s: the image could not be "
                                "moved into place (%s)"
                                % (relative, error.strerror or error),
                                files=[relative, out])
        elif status == 0:
            errorlog.record("tool-bad-output", "%s: ImageMagick exited 0 but "
                            "wrote no image" % relative,
                            files=[relative, out], tool_argv=arguments)
        try:
            os.remove(staged)
        except OSError:
            pass
        if killed:
            # The kernel's out-of-memory killer, or a wrapper that answers it
            # as 137: the line says so, with the size of the image that cost
            # it. The replay above already gave the tool its own last word.
            size = (", %.1f MP" % (pixels / 10**6)) if pixels else ""
            self.record("failed",
                        "FAILED (killed, probably out of memory%s)" % size,
                        relative, stream=sys.stderr)
        else:
            self.record("failed", "FAILED", relative, stream=sys.stderr)

    def _identify(self, arguments) -> str:
        proc = subprocess.run(imagemagick.identify_argv(arguments),
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
        if proc.returncode != 0:
            return ""
        return proc.stdout.decode("utf-8", "replace").strip()

    def _pixels(self, source: str) -> int:
        """The picture's pixel count, from its header, or 0 when it cannot be
        read - which leaves the image out of the speed and nothing else.
        Read once per name: the pool's RAM bound reads them all before the
        pool starts, and the workers read the same names again."""
        try:
            return self._pixels_by_name[source]
        except KeyError:
            size = _parse_size(self._identify(
                ["-ping", "-format", "%w %h", imagecodecs.coder_prefixed(
                    source)]))
            pixels = size[0] * size[1] if size else 0
            self._pixels_by_name[source] = pixels
            return pixels

    def _known_grayscale(self, relative: str) -> bool | None:
        """Whether <relative> should be encoded as monochrome under this run's
        -g mode, None when that takes measuring it."""
        mode = self.options.get("grayscale", "off")
        if mode != "auto":
            return mode == "always"
        verdict = self._gray_verdict(relative)
        return None if verdict is None else verdict.gray

    def _gray_verdict(self, relative: str) -> imagegray.Verdict | None:
        """What -g auto judged <relative>, here or in the run that started this
        one; None before it has, and under the other modes."""
        if self.options.get("grayscale") != "auto":
            return None
        return self._gray_by_name.get(relative) or self.options.get(
            "grayPages", {}).get(os.path.normpath(relative).lower())

    def _is_grayscale(self, relative: str) -> bool:
        """Whether <relative> should be encoded as monochrome under this run's
        -g mode, measured once per image name."""
        known = self._known_grayscale(relative)
        if known is not None:
            return known
        identified = self._identified.get(os.path.abspath(relative))
        verdict = imagegray.judge(relative, "auto", identified)
        self._gray_by_name[relative] = verdict
        return verdict.gray

    def _say_gray(self, relative: str, out: str) -> None:
        """Under -v, whether <relative> went out in greys at <out> and what
        that was judged on - left in :data:`GRAY_REASONS_VARIABLE`'s file
        instead, where the run that started this one asked to say it. The image
        is converted by now, so failing to say so is no failure of the image.
        """
        verdict = self._gray_verdict(relative)
        if verdict is None or not runlog.tells_details():
            return
        said = imagegray.went_out(verdict, out)
        reasons = self.options.get("grayReasons", "")
        if reasons:
            with contextlib.suppress(OSError), \
                    open(reasons, "ab", buffering=0) as handle:
                # One write a line: the workers append side by side.
                handle.write((json.dumps([relative, said]) + "\n").encode())
                return
        runlog.detail("%s: %s" % (relative, said))

    def _judged_entry(self, relative: str) -> dict:
        """What a page's line of the lane's manifest says of its colour, for
        the lane to say once the page is encoded."""
        verdict = self._gray_verdict(relative)
        return {} if verdict is None else {"judged": list(verdict)}

    def _encode_arguments(self, source, out, extra=(),
                          grayscale: bool = False):
        return encode_arguments(self.options, source, out, extra,
                                grayscale=grayscale,
                                resize=self._resize(source))

    def _share(self, source: str) -> float:
        """How much of its size this image keeps under an -m in dpi: 1 where
        it is no finer than that, or its header cannot be read."""
        source = imagecodecs.coder_prefixed(source)
        if source not in self._shares:
            told = self._identify(["-ping", "-format", "%w|%h|%x|%y|%U\n",
                                   source]).split("\n")[0].split("|")
            share = 1.0
            if len(told) == 5 and told[0].isdigit() and told[1].isdigit():
                share = resolutionlimit.Limit(dpi=self.options["maxDpi"]).share(
                    resolutionlimit.believed_dpi(int(told[0]), int(told[1]),
                                                 *told[2:]), 0, 0)
            self._shares[source] = share
        return self._shares[source]

    def _resize(self, source: str) -> list[str]:
        """What scales this image down to -m. A share rather than a size, so
        that a trimmed page comes to the same resolution as a whole one; and
        what is written names the resolution it now has."""
        if not self.options.get("maxDpi"):
            return ["-resize", self.options["maxResCommand"]]
        share = self._share(source)
        if share >= 1:
            return []
        return ["-resize", "%.4f%%" % (100 * share), "-units", "PixelsPerInch",
                "-density", str(self.options["maxDpi"])]

    def crop_convert(self, relative: str) -> None:
        """The -c path: trim, then decide from HOW MUCH came off what the trim
        meant."""
        out = disambiguated_output(relative, self.options["format"],
                                   self.input_dir, self.output_dir)
        source = imagecodecs.coder_prefixed(relative)
        # Under a lane the card's probe is the header read: it holds the size
        # too, and the page would otherwise be pinged twice.
        probe = (self._identify(["-ping", "-format", av1gpu.PROBE_FORMAT,
                                 source])
                 if self.options.get("gpuLane") else "")
        words = probe.split()
        dimensions = (_parse_size(" ".join(words[2:4])) if len(words) >= 5
                      else _parse_size(self._identify(
                          ["-ping", "-format", "%w %h", source])))
        if dimensions is None:
            self._encode(self._encode_arguments(
                source, out, grayscale=self._is_grayscale(relative)),
                relative, out)
            return
        width, height = dimensions
        pixels = width * height
        decided = self.options.get("cropBoxes", {}).get(
            os.path.normpath(relative).lower())
        if decided:
            self._decided_crop(relative, out, pixels, decided, probe)
            return
        if self.options.get("gpuLane"):
            self._crop_for_lane(relative, out, width, height, probe)
            return

        box, corners = self._box_and_corners(relative, width, height)
        cut = box[:2] if box else None
        verdict, colour, border, lightness = trim_verdict(
            width, height, cut, lambda: corners)
        note = _trim_note(width, height, cut, verdict, colour, border,
                          lightness)
        if verdict == "blank":
            self.record("blank", "SKIP (blank)", relative, stream=sys.stderr)
        elif verdict == "trimmed":
            assert box is not None
            self._encode(self._encode_arguments(source, out, [
                "-crop", "%dx%d+%d+%d" % box, "+repage",
                "-bordercolor", colour, "-border", str(border)],
                grayscale=self._is_grayscale(relative)),
                relative, out, "trimmed", "TRIM", pixels)
        else:
            self._encode(self._encode_arguments(
                source, out, grayscale=self._is_grayscale(relative)),
                relative, out, pixels=pixels)
        runlog.detail("%s: %s" % (relative, note))

    def _decided_crop(self, relative: str, out: str, pixels: int,
                      box: tuple, probe: str = "") -> None:
        """A page whose crop the run that started this one decided
        (:data:`CROP_BOXES_VARIABLE`): cut to <box>, ``(width, height, left,
        top)``, rather than trimmed - by the card when there is a lane that
        takes it."""
        geometry = "%dx%d+%d+%d" % tuple(box)
        note = "cropped to %s, as the crop review decided" % geometry
        cut = ["-crop", geometry, "+repage"]
        if self.options.get("gpuLane"):
            reason = self._to_lane(relative, out, tuple(box), "trimmed",
                                   "FOR THE GPU (reviewed crop)", probe,
                                   note=note)
            if reason:
                self._cpu_to_lane(relative, out, cut, "trimmed", "TRIM",
                                  pixels, why=reason, note=note)
        else:
            self._encode(self._encode_arguments(
                imagecodecs.coder_prefixed(relative), out, cut,
                grayscale=self._is_grayscale(relative)),
                relative, out, "trimmed", "TRIM (reviewed)", pixels)
        runlog.detail("%s: %s" % (relative, note))

    def _crop_for_lane(self, relative: str, out: str, width: int,
                       height: int, probe: str = "") -> None:
        """The -c path under a GPU lane: each page sorted, none encoded here.

        A page the card can take is listed whole, and the card decides its
        trim - specks left out - after its own decode, so the page is never
        decoded here and nothing lossy is written in between. One thing
        differs from the CPU's trim: the margin given back is the page's own
        rather than a border of the corner's colour.

        What the card cannot take - see :meth:`_to_lane` - is measured here
        and listed for the lane's CPU encoders, with the call that trims and
        encodes it.
        """
        pixels = width * height
        reason = self._to_lane(
            relative, out, category="converted", label="FOR THE GPU",
            probe=probe, size=(width, height))
        if reason is None:
            return
        box, corners = self._box_and_corners(relative, width, height)
        cut = box[:2] if box else None
        verdict, colour, border, lightness = trim_verdict(
            width, height, cut, lambda: corners)
        note = _trim_note(width, height, cut, verdict, colour, border,
                          lightness)
        runlog.detail("%s: %s" % (relative, note))
        if verdict == "blank":
            self.record("blank", "SKIP (blank)", relative, stream=sys.stderr)
            # The page is done without an encode: the lane must learn it is
            # done at all - and what it was found blank on, for -v.
            self._list({"output": os.path.abspath(out), "page": relative,
                        "blank": True, "note": note})
        elif verdict == "converted":
            self._cpu_to_lane(relative, out, (), "converted", "CONV",
                              pixels, why=reason, note=note)
        else:
            assert box is not None
            self._cpu_to_lane(relative, out, [
                "-crop", "%dx%d+%d+%d" % box, "+repage",
                "-bordercolor", colour, "-border", str(border)],
                "trimmed", "TRIM", pixels, why=reason, note=note)

    def _cpu_to_lane(self, relative: str, out: str, extra, category: str,
                     label: str, pixels: int, why: str = "",
                     note: str = "") -> None:
        """List a page for the lane's CPU encoders, with the ImageMagick call
        that encodes it - <extra> being the trim, when there is one. <why> is
        why the card did not take the page, and <note> the trim this run
        measured it on, when it did: the lane's run says both under -v, by the
        book the page is in."""
        out = os.path.abspath(out)
        gray = self._is_grayscale(relative)
        self._list({"output": out, "page": relative, "why": why, "note": note,
                    "pixels": pixels,
                    "cpu": imagemagick.convert_argv(self._encode_arguments(
                        os.path.abspath(relative), out, extra,
                        grayscale=gray)),
                    **self._judged_entry(relative)})
        self.record(category, "FOR THE CPU (%s)" % label, relative,
                    pixels=pixels)

    def _list(self, entry: dict) -> None:
        """One line of the lane's manifest."""
        lane = self.options["gpuLane"]
        with open(os.path.join(lane, LANE_MANIFEST + ".lock"), "w") as handle, \
                runlog.take_lock(handle), \
                open(os.path.join(lane, LANE_MANIFEST), "a") as manifest:
            manifest.write(json.dumps(entry) + "\n")

    def _box_and_corners(self, source: str, width: int, height: int):
        """:func:`box_and_corners` at this run's -fuzz."""
        return box_and_corners(source, self.options["fuzzCommand"], width,
                               height)

    def starved(self, relative: str) -> bool:
        """Whether this image is already too small to be worth re-encoding.

        One ``identify -ping`` - a read of the header and no decoding at all -
        against the model's requirement for that format at that size. What is IN
        the picture is deliberately not measured: that costs a full decode per
        image, which is the conversion's own cost paid twice, and leaving the axis
        unmeasured is the reading that cannot skip an image that deserved
        converting.

        An image nothing could measure is CONVERTED: the check exists to avoid
        pointless work, and refusing a conversion over a missing measurement
        would lose one worth doing.
        """
        return adequacy.is_starved(imagebitrate.image_adequacy(relative))

    def _starved_judgement(self, relative: str) -> tuple[bool, str]:
        """Whether this image is starved, with the figures the check was
        reached on for -v: what the image is, what its format at its size
        would need, and what was missing when the check could not be reached.
        The fragment after "<relative>: " - the caller says the name and the
        road the check was taken on."""
        verdict, measured, adequate, image_format, width, height, colour = \
            imagebitrate.image_adequacy_figures(relative)
        if verdict == adequacy.UNKNOWN:
            if not image_format:
                note = ("the starved check was not reached - its header could "
                        "not be read, so it is converted")
            elif not measured:
                note = ("the starved check was not reached - its size could "
                        "not be read, so it is converted")
            else:
                note = ("the starved check was not reached - the model has no "
                        "requirement for a %s at %sx%s, so it is converted"
                        % (image_format, width, height))
        else:
            what = "a %s at %sx%s" % (image_format, width, height)
            if colour:
                what += ", %s" % colour
            have = formatting.fmt_bytes(measured)
            need = formatting.fmt_bytes(adequate)
            if adequacy.is_starved(verdict):
                note = ("already starved - it is %s, and %s would be adequate "
                        "for %s, so re-encoding can only make it worse"
                        % (have, need, what))
            else:
                note = ("not starved - it is %s, and %s would be adequate for "
                        "%s" % (have, need, what))
        return adequacy.is_starved(verdict), note

    def _cpu_road_note(self, relative: str) -> str:
        """Why the card left this image to the CPU, for -v: the card's own
        shortfall, in the words :meth:`_gpu_job` answers - or the card's own
        hands, when it took the image and wrote it nothing."""
        _pixels, _crop, _fit, _width, _height, reason = \
            self._gpu_job(relative)
        if reason:
            return "%s: to the CPU - %s" % (relative, reason)
        return ("%s: to the CPU - the card took it, but its call left it "
                "unwritten" % relative)

    def transcode(self, relative: str) -> None:
        out = disambiguated_output(relative, self.options["format"],
                                   self.input_dir, self.output_dir)
        if not os.path.isfile(relative):
            self.record("notFound", "ERROR (not found)", relative,
                        stream=sys.stderr)
            errorlog.record("input-missing", "not found: %s" % relative,
                            files=[os.path.join(self.input_dir, relative)],
                            stack=False)
            return
        if self.is_done(out):
            self.record("alreadyDone", "SKIP (already done)", relative,
                        stream=sys.stderr)
            return
        note = ""
        if self.options["skipStarved"]:
            starved, note = self._starved_judgement(relative)
            if starved:
                self.record("starved", "SKIP (starved)", relative,
                            stream=sys.stderr)
                runlog.detail("%s: %s" % (relative, note))
                return
        road = (self._cpu_road_note(relative)
                if self.options.get("gpuEncoder")
                and runlog.verbosity() >= runlog.VERBOSE else "")
        if self.options["crop"]:
            self.crop_convert(relative)
        else:
            reason = self._to_lane(relative, out)
            if reason:
                self._cpu_to_lane(relative, out, (), "converted", "CONV",
                                  self._pixels(relative), why=reason)
            elif not self.options.get("gpuLane"):
                self._encode(self._encode_arguments(
                    relative, out, grayscale=self._is_grayscale(relative)),
                    relative, out, pixels=self._pixels(relative))
        if note:
            runlog.detail("%s: %s" % (relative, note))
        if road:
            runlog.detail(road)

    def _to_lane(self, relative: str, out: str, crop=None,
                 category: str = "converted",
                 label: str = "FOR THE GPU", probe: str = "",
                 size=None, note: str = "") -> str | None:
        """Hand this image to the GPU lane of the run that started this one,
        and answer why it was not taken: None when it was, or when there is no
        lane - otherwise the card's own shortfall, in the words
        :func:`av1gpu.probe_reason` speaks, which the lane's run says under -v
        for the page it leaves to the CPU. Only under a lane
        (:data:`LANE_VARIABLE`):
        that run owns the card and encodes the pages of many of these runs
        together, so this one only writes down where each page is.

        What av1gpu reads goes - a JPEG, decoded on the card, or a PNG or WebP,
        decoded on several CPU threads at about 80 % of a JPEG's speed - when
        it has no alpha and, for a PNG or WebP, is upright (see
        :func:`av1gpu.takes_probe`). <crop>, ``(width, height, left, top)``,
        and the -m cap are done by the card after the decode.

        Each line of the manifest is the card's input, the output, its pixels
        once cropped and shrunk, the card's crop and max-size, the page's name
        the run knows it by, the note this run reached its -c trim on, when it
        measured one, and the ImageMagick call that does the same on the CPU -
        which the lane runs for a page the card did not write, or one a CPU
        encoder takes while the card has more than it can start on.

        With <size>, the page's ``(width, height)``, the card decides its -c
        trim: the line says so, with the -fuzz,
        and its ImageMagick call is the untrimmed one, which
        :func:`cpu_trim` completes should the CPU take the page.

        A page whose colour the lane measures (:data:`LANE_GRAY_VARIABLE`) is
        listed with both its ImageMagick calls, for the lane to pick from.
        """
        lane = self.options.get("gpuLane", "")
        if not lane:
            return None
        pixels, geometry, fit, _width, _height, reason = \
            self._gpu_job(relative, crop, probe)
        if pixels is None:
            return reason
        source, out = os.path.abspath(relative), os.path.abspath(out)
        gray = (self._known_grayscale(relative)
                if self.options.get("laneGray")
                else self._is_grayscale(relative))
        extra = ["-crop", geometry, "+repage"] if geometry else []
        entry = {"input": source, "output": out, "page": relative,
                 "pixels": pixels, "crop": geometry, "maxSize": fit,
                 "note": note,
                 "cpu": imagemagick.convert_argv(
                     self._encode_arguments(source, out, extra,
                                            grayscale=bool(gray))),
                 **self._judged_entry(relative)}
        if gray:
            entry["grayscale"] = True
        elif gray is None:
            entry["cpuGray"] = imagemagick.convert_argv(
                self._encode_arguments(source, out, extra, grayscale=True))
        if size:
            entry.update(trim=True, size=list(size),
                         fuzz=self.options["fuzzCommand"])
        self._list(entry)
        self.record(category, label, relative, pixels=pixels, road="gpu")
        return None

    def _gpu_job(self, relative: str, crop=None, probe: str = "") -> tuple:
        """What the card is asked to do with this image:
        ``(pixels, crop, max_size, width, height, reason)``, the pixels being
        those it encodes, the other two av1gpu's own geometry, "" for none,
        the size as stored, and the reason it cannot take the image - "" when
        it can, the pixels None when it cannot, the reason in the words
        :func:`av1gpu.probe_reason` speaks. One header read, or none when the
        caller already made it (<probe>)."""
        extension = relative.rpartition(".")[2]
        if extension not in av1gpu.EXTENSIONS:
            return (None, "", "", 0, 0,
                    "it is a %s, which the card does not read" % extension)
        probe_text = (probe or self._identify(
            ["-ping", "-format", av1gpu.PROBE_FORMAT,
             imagecodecs.coder_prefixed(relative)]))
        if av1gpu.probed_gray(probe_text) \
                and self.options.get("grayscale") == "auto" \
                and not self._known_grayscale(relative):
            self._gray_by_name[relative] = imagegray.STORED_SO
        probed = av1gpu.takes_probe(
            probe_text, jpeg=relative.endswith((".jpg", ".jpeg")))
        if probed is None:
            return (None, "", "", 0, 0,
                    av1gpu.probe_reason(probe_text,
                                        jpeg=relative.endswith(
                                            (".jpg", ".jpeg"))))
        width, height, orientation = probed
        source_width, source_height = width, height
        geometry = ""
        if crop:
            width, height = crop[0], crop[1]
            geometry = "%dx%d+%d+%d" % tuple(crop)
        max_height = self.options["maxHeight"]
        if self.options.get("maxDpi"):
            share = self._share(relative)
            max_height = max(1, round(height * share)) if share < 1 else 0
        fit = (av1gpu.max_size(max_height, orientation)
               if max_height and height > max_height else "")
        width, height = av1gpu.fitted_size(width, height, max_height)
        max_width = self.options.get("maxWidth", 0)
        if max_width and width > max_width:
            fit = av1gpu.max_size(max_width, orientation, across=True)
            height, width = av1gpu.fitted_size(height, width, max_width)
        if width * height > av1gpu.MAX_PIXELS:
            return (None, "", "", source_width, source_height,
                    "it is %.1f MP after the -m shrink, over the card's "
                    "100 MP" % (width * height / 1e6))
        return width * height, geometry, fit, source_width, source_height, \
            ""

    def gpu_job(self, relative: str):
        """``(pixels, max_size, width, height)`` of this image when it goes to
        the GPU encoder rather than to the transcode below, and None when it
        does not - the size as stored, for what the run says of the road under
        -v.

        Everything the transcode would SKIP stays with it - a missing source,
        an output already there, a starved image - so that it is counted and
        reported there, the one place that does. What is left goes to the GPU
        when av1gpu can read it, -m done by the card: the extension is free to
        ask, and alpha and size cost one header read.
        """
        if relative.rpartition(".")[2] not in av1gpu.EXTENSIONS:
            return None
        if not os.path.isfile(relative):
            return None
        if self.is_done(disambiguated_output(relative, self.options["format"],
                                             self.input_dir, self.output_dir)):
            return None
        note = ""
        if self.options["skipStarved"]:
            starved, note = self._starved_judgement(relative)
            if starved:
                return None
        pixels, _geometry, fit, width, height, _reason = \
            self._gpu_job(relative)
        if pixels is None:
            return None
        # The transcode will not see this image again: its starved figures are
        # said here, under the road they were taken on.
        if note:
            runlog.detail("%s: %s" % (relative, note))
        return (pixels, fit, width, height)

    def reverse_to_jpeg(self, relative: str) -> None:
        """The -r path, which the starved check has nothing to say about: -r
        exists to get a picture into a format something else can open, and a
        source too small to improve is exactly as unopenable as a large one."""
        out = disambiguated_output(relative, "jpg", self.input_dir,
                                   self.output_dir)
        if self.is_done(out):
            self.record("alreadyDone", "SKIP (already done)", relative,
                        stream=sys.stderr)
            return
        quality = self.options["quality"] + JPEG_QUALITY_BONUS
        trim = (["-fuzz", self.options["fuzzCommand"], "-trim"]
                if self.options["crop"] else [])
        self._encode([imagecodecs.coder_prefixed(relative), *trim,
                      "-quality", str(quality),
                      *self._resize(relative), out], relative, out, label="REV",
                     pixels=self._pixels(relative))


# What an encode's output is written under until it is finished: hidden, so
# no listing of the output takes it for an image, and ending in the output's own
# name, so ImageMagick still picks the format from the extension.
PARTIAL_PREFIX = ".partial-"


def _staged_output(out: str) -> str:
    """The hidden name beside <out> its encode is written under, unique to
    this process so that two workers never share one."""
    folder, name = os.path.split(out)
    return os.path.join(folder, "%s%d-%s" % (PARTIAL_PREFIX, os.getpid(), name))


def _drop_partials(directory: str) -> None:
    """The staged outputs of encodes an earlier run was killed in the middle
    of: nothing will ever finish them, and the images they were for are
    encoded afresh."""
    for parent, _dirs, files in os.walk(directory):
        for name in files:
            if name.startswith(PARTIAL_PREFIX):
                try:
                    os.remove(os.path.join(parent, name))
                except OSError:
                    pass


def _written(path: str) -> bool:
    """Whether an encode left a file with something in it at <path>."""
    try:
        return os.path.getsize(path) > 0
    except OSError:
        return False


# --- the run -------------------------------------------------------------------

def _images_under(directory: str, extensions, lowercase_only=False):
    """Every image below <directory>, as paths relative to it."""
    wanted = set(extensions) if lowercase_only else {
        e.lower() for e in extensions}
    found = []
    for parent, _dirs, names in os.walk(directory):
        for name in names:
            extension = name.rpartition(".")[2]
            hit = extension in wanted if lowercase_only else \
                extension.lower() in wanted
            if hit:
                found.append(os.path.relpath(os.path.join(parent, name),
                                             directory))
    return sorted(found, key=os.fsencode)


def _holds_bytes(path: str) -> bool:
    """Whether <path> is a file that _prune() would leave in place."""
    try:
        return os.path.getsize(path) > 0
    except OSError:
        return False


def _prune(directory: str) -> None:
    """Empty folders and zero-byte files go, deepest first - the pretreatment
    both trees get before anything is converted."""
    for parent, dirs, files in os.walk(directory, topdown=False):
        for name in files:
            path = os.path.join(parent, name)
            try:
                if os.path.getsize(path) == 0:
                    os.remove(path)
            except OSError:
                pass
        for name in dirs:
            path = os.path.join(parent, name)
            try:
                if not os.listdir(path):
                    os.rmdir(path)
            except OSError:
                pass


def _gpu_road_note(relative: str, job: tuple) -> str:
    """What the card is asked for with this image, for -v: the size it encodes
    - the -m shrink already applied - and the -m cap, when there is one."""
    pixels, fit, width, height = job
    note = "%s: to the card - %d x %d, %.1f MP" % (
        relative, width, height, pixels / 1e6)
    if fit:
        note += ", the -m %s done by the card" % fit
    return note


def _encode_on_gpu(state, work, jobs: int, encoder: str) -> list:
    """Hand every image the GPU can take to <encoder>, in chunks of
    av1gpu.CHUNK_MEGAPIXELS, and return the work that is left for the CPU:
    what it could not take, what it did not write, and every skip, which the
    CPU road reports.

    The question of which images it can take is a header read each, asked
    <jobs> at a time - those are subprocesses, and asked one after another they
    would cost more than the GPU's own encode of a small page.

    An encoder that ran and wrote nothing at all could not start - no card, no
    driver, no memory to spare - and it is not asked again this run: every
    further chunk would pay the same start-up only to fail the same way.
    """
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        jobs_of = {relative: job for relative, job in
                   zip(work, pool.map(state.gpu_job, work), strict=True) if job}
    gpu_work = [relative for relative in work if relative in jobs_of]
    if gpu_work and state.options.get("grayscale") == "auto":
        state._identified = av1gpu.identify_chroma(
            encoder, [os.path.join(state.input_dir, relative)
                      for relative in gpu_work
                      if state._known_grayscale(relative) is None])
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        gray_of = dict(zip(gpu_work, pool.map(state._is_grayscale, gpu_work),
                           strict=True))
    # The road, said before the encode, one line per image the card takes -
    # and what the batching below was taken on.
    for relative in gpu_work:
        runlog.detail(_gpu_road_note(relative, jobs_of[relative]))
    # Colour and greyscale images go in separate chunks so each av1gpu call
    # runs one uniform pipeline (4:2:0/4:4:4 vs. 4:0:0 monochrome).
    grouped = []
    for gray in (False, True):
        sized = [(relative, jobs_of[relative][0]) for relative in gpu_work
                 if gray_of[relative] is gray]
        for chunk in av1gpu.chunks(sized):
            grouped.append((gray, chunk))
    if grouped:
        runlog.detail("%d image(s) for the card in %d call(s) of about %d MP "
                      "each" % (len(gpu_work), len(grouped),
                                 av1gpu.CHUNK_MEGAPIXELS))
    done = set()
    for gray, chunk in grouped:
        if safety.abort_requested():
            break
        items = [(os.path.join(state.input_dir, relative),
                  disambiguated_output(relative, state.options["format"],
                                       state.input_dir, state.output_dir),
                  "", jobs_of[relative][1])
                 for relative in chunk]
        extra = ("--colorspace", "Gray") if gray else ()
        workdir = tempfile.mkdtemp(prefix="av1gpu_", dir=state.counter_dir)
        try:
            written, status = av1gpu.encode_chunk(
                encoder, items, workdir, state.options["gpuQuality"],
                state.options["gpuPreset"], chroma=state.options["chroma"],
                extra=extra)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        for index in written:
            relative = chunk[index]
            state.again.done(redo.OUTPUT, items[index][1])
            state.record("converted", "CONV (GPU)", relative,
                         pixels=jobs_of[relative][0], road="gpu")
            state._say_gray(relative, items[index][1])
            done.add(relative)
        if not written and status > 0:
            log("WARNING: %s could not encode (exit status %d) - the rest of "
                "this run is encoded on the CPU." % (encoder, status))
            break
    return [relative for relative in work if relative not in done]


def main(argv: list, program: str = "convert-images",
         script_dir: str = "") -> int:
    declaration = spec(program)
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status

    paths = clioptions.path_arguments(declaration, result.positionals, 2, 2)
    if paths is None:
        return 1

    parts = redo.typed(declaration, result, REDO_PARTS)
    if parts is None or redo.refuse(declaration, parts, redo.OUTPUT,
                                    "k" not in result.given,
                                    "has nothing to do under -k"):
        return 1
    input_dir, output_dir = paths
    if safety.require_separate_output(input_dir, output_dir):
        return 1

    if "k" in result.given:
        # Imported here, not at the top: the calibration encodes by this
        # module's rules, so this module cannot need it while still loading.
        from medialib.cli import convert_images_calibrate as calibration
        return calibration._calibrate(declaration, program, result, input_dir,
                                      output_dir)

    crop = "c" in result.given
    always = "a" in result.given
    reverse = "r" in result.given
    image_format = result.values["outputFormat"] or DEFAULT_FORMAT
    chroma = result.values["chroma"] or DEFAULT_CHROMA
    # -r writes JPEG whatever -e says, so -u has nothing to act on there either.
    if result.values["chroma"] and (reverse or image_format != CHROMA_FORMAT):
        clioptions.refuse_usage(
            declaration, "-u only applies when writing %s, not %s."
            % (CHROMA_FORMAT, "jpeg" if reverse else image_format))
        return 1
    grayscale = result.values["grayscale"] or DEFAULT_GRAYSCALE
    if result.values["grayscale"] and reverse:
        clioptions.refuse_usage(declaration, "-g does not apply with -r.")
        return 1
    if reverse:
        grayscale = "off"
    speed = int(result.values["speedPreset"] or DEFAULT_SPEED)
    limit = resolutionlimit.asked(result.values["maxRes"], MAX_RESOLUTION_VARIABLE)
    quality = int(result.values["quality"] or 60)
    # -r never asks: converting back to JPEG is about what can open the file, not
    # about what it would cost to store, so the check would only refuse a
    # conversion nobody asked it to judge.
    skip_starved = not always and not reverse
    options, encoder = _settle_options(result.values, crop, skip_starved,
                                       image_format, chroma, quality, speed,
                                       limit, reverse, grayscale)
    if result.values["jobs"]:
        jobs = int(result.values["jobs"])
        runlog.detail("%d encoder(s) at once - what -j asked for" % jobs)
    else:
        # The pool the cores allow, until the images are known: the RAM's
        # share of the answer is the largest image's, and the sizes are a
        # header read the input does not hold.
        jobs = max(1, int(runlog.cpu_count()
                          / threads_per_conversion(image_format, speed)))

    runlog.settle_flock()
    if _missing_tools(program, image_format, reverse,
                      crop or skip_starved):
        return 1

    # Nothing to convert? Say so before the input is de-duplicated, pruned and
    # lower-cased, so a refused run leaves it exactly as it was. A 0-byte image
    # is not something to convert: the pruning would take it away first.
    if reverse:
        wanted = "%s images (.%s) to convert back to JPEG" % (
            image_format.upper(), image_format)
        extensions = [image_format]
    else:
        wanted = "images (%s)" % enums.extension_list(
            list(enums.IMAGE_EXTENSIONS))
        extensions = list(enums.IMAGE_EXTENSIONS)
    if not any(_holds_bytes(os.path.join(input_dir, relative))
               for relative in _images_under(input_dir, extensions)):
        return safety.fail_no_relevant_input(input_dir, wanted)

    counter_dir = ""
    started = None
    state = None
    own_safety_log = not (runcontext.get("SAFETY_LOG")
                          and os.path.isfile(runcontext.get("SAFETY_LOG")))
    try:
        ramscratch.init_ram_base()
        counter_dir, status = ramscratch.ram_scratch_dir("counters")
        if status != 0 or not counter_dir:
            return safety.no_scratch()
        ramscratch.add_exit_cleanup([counter_dir])
        if own_safety_log:
            safety.init_safety_log(os.path.join(counter_dir, "safetySkips.log"))
        safety.init_abort_flag(os.path.join(counter_dir, "abortRequested"))
        safety.trap_run_abort()

        def footer():
            # A run stopped before the conversion began has only the safety
            # recap to give, and gives that rather than a page of zeroes.
            if started is not None and state is not None:
                _print_footer(state, started, own_safety_log)
            elif own_safety_log:
                safety.report_safety_skips()

        safety.set_run_footer(footer)

        _prepare_folders(input_dir, output_dir)

        # Resolved BEFORE the move into the input: a relative pair resolved
        # after it lands inside the input folder, where nothing exists, and
        # every conversion then fails silently.
        input_dir, output_dir = (os.path.realpath(input_dir),
                                 os.path.realpath(output_dir))
        os.chdir(input_dir)
        # Lower-cased above, so the search is case-sensitive from here on.
        work = _images_under(".", extensions, lowercase_only=True)
        total = len(work)
        # Belt and braces: the probe refused an empty input, but the preparation
        # between the two could have taken the last image away.
        if total == 0:
            return safety.fail_no_relevant_input(input_dir, wanted)

        for name in ("current", "converted", "trimmed", "blank", "starved",
                     "alreadyDone", "notFound", "failed", "gpuImages",
                     "gpuPixels", "cpuImages", "cpuPixels"):
            with open(os.path.join(counter_dir, name), "w") as handle:
                handle.write("0")

        state = Run(input_dir, output_dir, counter_dir, options, total)
        state.again = redo.Redo(program, script_dir, parts,
                                (input_dir, output_dir, image_format))
        state.again.announce(redo.OUTPUT, [
            out for out in (disambiguated_output(
                relative, "jpg" if reverse else image_format, input_dir,
                output_dir) for relative in (work if parts else ()))
            if os.path.isfile(out)])
        # The pool's RAM bound needs the input's largest image, known only now.
        if not result.values["jobs"]:
            jobs = _default_jobs(state, work, jobs,
                                 threads_per_conversion(image_format, speed))
        started = time.time()
        if encoder:
            work = _encode_on_gpu(state, work, jobs, encoder)
        # Each road's speed is over its own stretch of the wall clock: the
        # GPU's chunks come first, and the CPU's pool runs after them.
        state.cpu_started = time.time()
        workerpool.map(work, jobs, state.reverse_to_jpeg if reverse
                       else state.transcode)
        safety.exit_if_aborted()
        state.again.finish()
        safety.print_run_footer()
        # An image that could not be converted is a run that did not do what
        # it was asked, and its caller has to know.
        return workerpool.exit_status(1 if state.counter("failed") else 0)
    finally:
        ramscratch.run_exit_cleanup()


def _by_page(path: str) -> dict:
    """What the JSON file at <path> says of each page, by its lower-cased
    name; nothing when it is unset or cannot be read."""
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(found, dict):
        return {}
    return {os.path.normpath(name).lower(): said
            for name, said in found.items()}


def _crop_boxes(path: str) -> dict:
    """:data:`CROP_BOXES_VARIABLE`'s boxes by page."""
    return {name: tuple(int(v) for v in box)
            for name, box in _by_page(path).items()
            if isinstance(box, list) and len(box) == 4}


def _gray_pages(path: str) -> dict:
    """:data:`GRAY_PAGES_VARIABLE`'s verdicts by page."""
    return {name: imagegray.Verdict(*said)
            for name, said in _by_page(path).items()
            if isinstance(said, list) and len(said) == 2}


def _settle_options(values: dict, crop: bool, skip_starved: bool,
                    image_format: str, chroma: str, quality: int, speed: int,
                    limit: resolutionlimit.Limit, reverse: bool,
                    grayscale: str = DEFAULT_GRAYSCALE) -> tuple:
    """The options every conversion of the run reads, and the av1gpu binary
    this run encodes on itself ("" for none)."""
    options = {
        "crop": crop,
        "skipStarved": skip_starved,
        "format": image_format,
        "chroma": chroma,
        "grayscale": grayscale,
        "quality": quality,
        # Derived once, here: it is the same number for every conversion of the
        # run, and the workers that read it are separate processes.
        "effortLevel": FORMATS[image_format].level(speed),
        "fuzzCommand": "%s%%" % (values["fuzz"] or "10"),
        "maxResCommand": ("%dx>" % limit.width if limit.width else
                          "%dx%d>" % (UNBOUNDED_EDGE,
                                      limit.height or UNBOUNDED_EDGE)),
        "maxHeight": 0 if limit.width or limit.dpi
                     else limit.height or UNBOUNDED_EDGE,
        "maxWidth": limit.width,
        "maxDpi": limit.dpi,
    }
    # This run only asks the GPU where the card can do the whole of what is
    # wanted: not for -c, whose trim decides per image what to encode. Under a
    # lane the run that set it asks instead, -c included: the trim is measured
    # here and done by the card - but not with an -m in dpi, as the card, which
    # is told a height, trims a page to one not known here.
    options["cropBoxes"] = _crop_boxes(os.environ.get(CROP_BOXES_VARIABLE, ""))
    options["grayPages"] = _gray_pages(os.environ.get(GRAY_PAGES_VARIABLE, ""))
    options["grayReasons"] = os.environ.get(GRAY_REASONS_VARIABLE, "")
    encoder = ""
    lane = os.environ.get(LANE_VARIABLE, "")
    if image_format == CHROMA_FORMAT and not reverse \
            and not (lane and limit.dpi):
        if lane:
            options["gpuLane"] = lane
            options["laneGray"] = bool(os.environ.get(LANE_GRAY_VARIABLE))
        elif not crop:
            encoder = av1gpu.binary()
    options["gpuEncoder"] = encoder
    # -Q and -s mean what they mean on the CPU; what av1gpu has to be asked
    # for to give the same was measured, not assumed.
    if encoder:
        gpu_preset, gpu_quality = \
            encodercalibration.active().gpu_settings(speed, quality)
        options["gpuPreset"], options["gpuQuality"] = gpu_preset, gpu_quality
        runlog.detail("the card is asked for quality %d, preset %s - what the "
                      "calibration measured for -Q %d -s %d"
                      % (gpu_quality, gpu_preset, quality, speed))
    return options, encoder


def _missing_tools(program: str, image_format: str, reverse: bool,
                   identify: bool) -> bool:
    """True, said, when a tool the run needs is missing; fdupes, which only
    changes what is done, is settled and warned about instead."""
    tools = [imagemagick.CONVERT_SPEC] + (
        [imagemagick.IDENTIFY_SPEC] if identify else [])
    skip_preflight = tooldeps.preflight_skipped()
    if tooldeps.require_tools(program, tools,
                              skip_preflight=skip_preflight):
        return True
    # Having ImageMagick is not the same as having an ImageMagick that can do
    # THIS format: each one is a separate delegate the build was or was not
    # given, and a build without it converts nothing while failing one image at
    # a time. -r reads the format instead of writing it, so that is what is
    # asked about.
    if imagemagick.require_format(program, image_format, writing=not reverse,
                                  skip_preflight=skip_preflight):
        return True
    # fdupes is the one tool whose absence changes WHAT happens rather than
    # whether it happens. A parent may have settled it already; inherit that
    # instead of warning a second time.
    if runcontext.get("HAVE_FDUDES", None) is None:
        if tooldeps.tool_present("fdupes"):
            runcontext.settle("HAVE_FDUDES", "1")
        else:
            runcontext.settle("HAVE_FDUDES", "")
            log("WARNING: fdupes not found (apt install fdupes) - the input "
                "will not be de-duplicated,")
            log("         so identical files are converted and stored as "
                "separate copies. The")
            log("         conversion itself is unaffected.")
    runlog.warn_uncounted_progress()
    return False


def _prepare_folders(input_dir: str, output_dir: str) -> None:
    """The input de-duplicated, pruned and lower-cased, and the output's
    partial files dropped and its folder tree mirrored from the input."""
    if runcontext.get("HAVE_FDUDES", None):
        toolcapture.watched(["fdupes", "-rdN", input_dir],
                            skipped="duplicates were not removed",
                            stdout=subprocess.DEVNULL)
    os.makedirs(output_dir, exist_ok=True)
    _prune(input_dir)
    _drop_partials(output_dir)
    _prune(output_dir)
    safety.lower_case_extensions(os.path.realpath(input_dir))
    treewalk.mirror_folders(input_dir, output_dir)


def _print_footer(state, started, own_safety_log) -> None:
    runtime = time.time() - started
    total = state.total
    # What was actually encoded - a trimmed image is converted too - which is
    # what the time is spent on: an image skipped as already done or starved
    # costs a stat or a header read, and averaging over those would flatter the
    # encoder.
    encoded = state.counter("converted") + state.counter("trimmed")
    # Under a lane nothing was encoded here: the pages were listed for the run
    # that owns the encoders, which reports their time and speed itself.
    listed = bool(state.options.get("gpuLane"))
    runlog.say("\n")
    if listed:
        runlog.say("Sorted %d of %d images for the encoders in %.2f seconds\n"
                   % (encoded, total, runtime))
    elif encoded == total:
        runlog.say("Converted %d images in %.2f seconds\n" % (total, runtime))
    else:
        runlog.say("Converted %d of %d images in %.2f seconds\n"
                   % (encoded, total, runtime))
    if encoded > 0 and not listed:
        runlog.say("%.3f seconds per image\n" % (runtime / encoded))
    ended = time.time()
    cpu_started = state.cpu_started or ended
    for label, road, seconds in (("GPU", "gpu", cpu_started - started),
                                 ("CPU", "cpu", ended - cpu_started)):
        line = _road_line(label, state.counter(road + "Images"),
                          state.counter(road + "Pixels"), seconds)
        if line and not listed:
            runlog.say(line)

    # The breakdown only once there is one: a run in which every image was
    # plainly converted has said all of it in the line above.
    if total > 0 and state.counter("converted") < total:
        for label, name in (("FAILED", "failed"),
                            ("input not found", "notFound"),
                            ("already done", "alreadyDone"),
                            ("blank", "blank"),
                            ("starved, left alone", "starved"),
                            ("converted", "converted"),
                            ("trimmed", "trimmed")):
            count = state.counter(name)
            if count >= 1:
                runlog.say("%s: %d (%.1f%%)\n"
                           % (label, count, 100.0 * count / total))

    # The same numbers again, machine-readable, for a caller that runs this
    # script once per unit of work and throws each child's output away. Under a
    # lock, because several of those children can finish at once and each one's
    # record has to survive whole.
    stats_file = runcontext.get("imageStatsFile", "")
    if stats_file:
        with open(stats_file + ".lock", "w") as handle, \
                runlog.take_lock(handle), \
                open(stats_file, "a") as out:
            out.write("%d %d %d %d %d %d %d %d\n" % (
                total, state.counter("converted"),
                state.counter("trimmed"), state.counter("blank"),
                state.counter("alreadyDone"),
                state.counter("notFound"),
                state.counter("starved"),
                state.counter("failed")))

    if own_safety_log:
        safety.report_safety_skips()


def _road_line(label: str, images: int, pixels: int, seconds: float) -> str:
    """One road's share of the run and its speed, in megapixels a second of
    that road's own stretch of the wall clock - or nothing, for a road that
    encoded nothing."""
    if images == 0:
        return ""
    megapixels = pixels / 1e6
    speed = (" = %.1f MP/s" % (megapixels / seconds)
             if seconds > 0 and pixels else "")
    return "%s: %d image(s), %.0f MP in %.1f seconds%s\n" % (
        label, images, megapixels, seconds, speed)


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
