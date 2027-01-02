"""convert-video: a folder of videos re-encoded into a clean, uniform library.

Every source becomes one Matroska: the video re-encoded to a modern codec, the
audio to Opus, and the subtitles and attachments copied across. The input tree is
never touched.

Two things make this script what it is. The video encode dwarfs everything else
and lives in RAM until the final mux, so it is never thrown away when a cheap step
fails - a file whose audio or mux dies still gets its encode, marked
" (video only)". And parallelism is per FILE rather than across files: one video
at a time is cut into chunks that encode in parallel and re-join with a stream
copy, because the chunk count is already sized to fill the encoder.

How a file is encoded is chosen by NAME: a video profile and an audio profile each
name a bundle of ffmpeg arguments in the tables below, so adding or tuning a preset
is one row. What a row deliberately does not fix is decided per file or per run -
the quality level moves with the tier the file is ENCODED at, film grain and the
black bands around the picture are measured per source, and the resolution ceiling,
fast-decode level and Dolby Vision mode all come from the run or the file.
"""

import math
import os
import re
import textwrap
from typing import NamedTuple

from medialib.cli import convert_video_source as videosource
from medialib.lib import (
    aivideoprofile,
    batchplan,
    bitrates,
    channellayout,
    clioptions,
    codecs,
    enums,
    hostmem,
    redo,
    resolutions,
    settings,
    upscale,
    videobitrate,
)
from medialib.lib.runlog import log

USAGE_HEAD = r"""Usage:
    {program} [options] <inputDir> <outputDir>

    inputDir      directory holding the source videos to convert
    outputDir     directory the re-encoded library is written to
                  (created if it does not exist)

While it runs:
    p             Pause the video encoding: every encoder of the moment is stopped
                  where it is, so the CPU cores or the NVENC engines are free for
                  something else. Their memory is NOT released, and the pause lasts
                  only as long as the run. Audio keeps encoding.
    r             Resume: every paused encoder carries on where it stopped.
    i             End the run and keep what is encoded of the film beside where it
                  will be: the same command goes on from there.
                  (Ctrl+C still ends the run, paused or not.)

Options:"""

# What -R does again: the chapters a video has.
REDO_PARTS = (redo.CHAPTERS, redo.OUTPUT)

OPT_SPEC = r"""
h |  | Print this help page.
j | <cores> | Logical-core count to size the per-file chunking for
                  (default: the number of CPU cores). Parallelism comes from
                  chunking one file at a time, not from encoding files in
                  parallel, so this scales the chunk count up or down.
p | <profile> | Video encoding profile to use. av1BluRay, the default, suits
                  most films and shows, grainy ones too; av1Animation is for
                  drawn animation, and av1Fast encodes faster at a lower
                  quality. A *Nvenc profile (hevcNvenc, av1Nvenc) encodes on
                  the GPU. "auto", the default under -A, asks a vision model
                  to classify each file from sampled frames and pick av1BluRay
                  or av1Animation (av1BluRay on any uncertainty); it needs -A.
{videoProfiles}
a | <profile> | Audio encoding profile to use (default: opus). opusCustom
                  needs -b, and passthrough copies the audio as it is.
{audioProfiles}
b | <kbit/s> | Opus bitrate applied to every audio track, a whole number
                  of 1 or more, overriding the per-channel table. Implies
                  -a opusCustom when no audio profile is given explicitly;
                  required by, and only valid with, that profile.
d | <layout> | The widest channel layout of an audio track: {downmixes}. A wider
                  track is downmixed to it, a narrower one keeps its
                  channels; only mono changes every track. Not with -k, which
                  does not re-encode the audio at all. Default: {downmix}.
e | <count> | NVENC engine count to parallelise hardware encoding across,
                  a whole number of 1 or more, overriding the built-in per-GPU
                  guess. Only affects the *Nvenc profiles.
Q | <level> | Constant-quality level to encode at, overriding the one the
                  chosen video profile hardcodes: -crf for the software profiles,
                  -cq for the *Nvenc ones. A whole number from 0 to 63 for the
                  AV1 software profiles, 0 to 51 for the x265 and *Nvenc ones.
                  Lower means better quality and a bigger file, and the
                  bitrate follows from it. Also turns OFF the
                  resolution bias and the softer level of clean 2160p films, so
                  the level given is the level used for every file. Only valid
                  for the constant-quality profiles - the av1Constrained* rows
                  target an average bitrate instead and have no quality level
                  to override.
m | <tier> | Resolution ceiling: scale every video down to at most this tier,
                  keeping its aspect ratio. A tier is named by its line count or
                  by a marketing name, in any case.
{tiers}
                  A source already at or below the tier is encoded at its own
                  size - -m never scales UP (-u does).
                  Default: no ceiling, every source keeps its resolution.
u | <tier> | Upscale: a video whose picture is SMALLER than this tier is
                  enlarged to fill it by a neural upscaler, keeping the shape
                  it is displayed at - an anamorphic DVD comes out with square
                  pixels. Not above -m.
{tiers}
                  Needs the upscaler installed under $upscaleHome (default
                  ~/vapoursynth), and is refused up front without a working
                  one. An interlaced source is skipped unless -D
                  deinterlaces it, a telecined one always, and
                  an HDR one is encoded at its own size. Default: off.
D | <auto\|tff\|bff> | Deinterlace the videos whose own frames measure as
                  interlaced, one frame for each frame, so none are added.
                  "auto" takes the field order those frames show, tff (top
                  field first) or bff (bottom first) the one you name, for a
                  picture that moves back and forth without it. Telecined film
                  is left as it is: that needs its original frames put back
                  together. Default: off, interlaced videos stay interlaced.
c |  | Crop the black bands off the picture. The source is measured
                  at moments spread across its whole running time, and only the
                  SMALLEST bands any of them found come off - so a film that
                  changes shape partway through, an IMAX sequence in a scope
                  feature, keeps every pixel of its widest scenes. The crop is
                  always symmetric: the same lines off the top and the bottom, the
                  same columns off each side. Off by default, and the -m ceiling
                  then applies to what is left.
F | <hdr\|essential\|mainline> | Which SVT-AV1 build to encode with, when several are installed
                  (docs/requirements.md).
                  hdr (SVT-AV1-HDR) is tuned for HDR pictures.
                  essential (SVT-AV1-Essential) makes smaller files at the
                  same quality, and starts a keyframe at every scene change,
                  so that seeking lands on it.
                  mainline is SVT-AV1 as it is released.
                  Default: hdr for HDR sources and essential for SDR ones, or
                  mainline where that build is missing. -F essential gives HDR
                  sources the scene keyframes in place of the HDR tuning.
                  The film grain is the same with each of them (-g). Refused
                  when no build of that kind can run the profile. Only valid
                  for the AV1 software profiles.
f | <1\|2> | Fast-decode level to encode with, trading a little compression
                  for a cheaper decode on weak playback hardware (2 is cheaper to
                  decode than 1). Off by default, and only valid for the AV1
                  software profiles - x265 and the *Nvenc ones have no such setting.
g | <level\|0\|scrub\|film\|off> | How much film grain to synthesise. By default the grain
                  each encode lost of its source is measured and given back,
                  scene by scene. A number from 1 to 50, in libsvtav1's scale,
                  sets one level for every file instead; film asks for the same
                  measuring but describes what it finds once for the whole
                  film, which skips the reading that finds the scenes'
                  boundaries - about twice as quick, at some loss of each
                  scene's own share of the grain; and off synthesises none.
                  0 does NOT mean none: it asks for the measurement, for the
                  profiles that synthesise none by default (av1Animation,
                  av1Fast and av1Constrained). Note this is lossy: the
                  source's grain is taken out before encoding - on the GPU
                  wherever a working card and filter are found, in the
                  encoder otherwise - so the source's real grain is not in
                  the output either way.
                  av1Nvenc defaults to scrub: the grain is taken out on the
                  GPU before the encode, for smaller files, and what was lost
                  is given back. 0 encodes without scrubbing and gives back
                  what was lost; off adds no grain.
                  It takes no level, and on a software profile asks for what
                  0 asks: there the GPU or the encoder does the taking out,
                  whichever this machine answers for. Only valid for the AV1
                  profiles.
t | [percent] | Test each source before encoding it, and convert only the ones
                  with room to save. A file is measured against the bitrate its
                  codec, frame size, frame rate and grain make ADEQUATE: one below
                  that is already starved and is skipped (re-encoding it can only
                  make it worse), and one above it is converted only if the encode
                  this run would produce is still adequate after giving up
                  <percent> of the source's video bitrate, a whole number from
                  0 to 99. Default 50, i.e. convert only what can be halved; a
                  smaller number is a looser run (-t 30 converts anything that
                  can save 30%), and -t 0 keeps only the
                  starved-source check. Audio is left out of the comparison.
                  Off by default: every source is converted.
k |  | Keep every track but the video exactly as the source has it:
                  the audio is not re-encoded, and the finished video is
                  combined with the source's audio, subtitles, attachments,
                  chapters and tags by mkvmerge, which carries over every
                  track's name, language and flags the way it found them.
                  Needs mkvmerge. Not with -a, -b or -d, which say how the
                  audio is re-encoded.
A |  | Let language models help (docs/models.md): pick the profile
                  per file (-p auto) unless -p names one, and add chapters to
                  every video that has none, worked out from what is said, or
                  make the titles of those it has better.
                  The first text subtitle that is the film's dialogue - not a
                  commentary, SDH or forced one - is read for it; a video with
                  none is transcribed from its first soundtrack that is not a
                  commentary, audio description or isolated score, and that
                  transcript is added to the output as a subtitle as well.
                  The chapters are made beside the video encode. The other
                  steps that ask a model do so too. Without -A none is asked.
P | <text> | With -A: your own instructions for the chapters made from
                  what is said: where they start and how they are titled, e.g.
                  "a chapter per scene, titled with where it takes place". The
                  model then reasons at medium effort and may search the web
                  where it can. Not used for picking the profile or a track's
                  role.
""".replace("{downmixes}", ", ".join(enums.AUDIO_DOWNMIXES)).replace(
    "{downmix}", enums.DEFAULT_AUDIO_DOWNMIX) + redo.option(REDO_PARTS).replace(" " * 20, " " * 18) + "\n"

OPT_LONG = ("h:help j:cores p:profile a:audio-profile b:audio-bitrate "
            "d:downmix e:nvenc-engines Q:quality m:max-resolution "
            "u:upscale D:deinterlace c:crop F:svt-fork f:fast-decode g:grain t:test k:keep-tracks "
            "P:prompt R:redo")

USAGE_TAIL = r"""

Dependencies:
    ffmpeg (with libsvtav1/libx265/libopus) and ffprobe. Hardware
    acceleration additionally uses
    nvidia-smi (NVENC engine count), a VAAPI-capable Intel iGPU, or on macOS
    VideoToolbox; all are optional and detected at runtime. Keeping Dolby Vision
    needs an ffmpeg whose
    libx265/libsvtav1 offer -dolbyvision (ffmpeg 7.1 and newer), which is also
    detected at runtime - an older build just converts without it. A dual-layer
    Dolby Vision profile 7 source is normalised to single-layer profile 8.1 before
    it is encoded, which additionally needs dovi_tool and mkvmerge (mkvtoolnix),
    both optional too: without them such a file is encoded as plain HDR10.
    Keeping HDR10+ on the HEVC profiles needs hdr10plus_tool and mkvmerge: the
    source's dynamic metadata is read out before the encode and written back
    after it, with any ffmpeg. Without them, and on the AV1 profiles, such a
    file is encoded as plain HDR10, with a warning when a tool is missing. The
    finished file's Dolby Vision level - the capability claim a player checks
    before it decodes anything - is corrected if it overstates the video.

    -u needs an NVIDIA GPU and a Python environment of its own under
    $upscaleHome (default ~/vapoursynth): venv/ with VapourSynth,
    vapoursynth-bestsource, TensorRT, onnx and onnxconverter-common,
    plugins/libvstrt.so (vs-mlrt's TensorRT plugin) and the network in
    models/ ($upscaleModel names another). The engines TensorRT builds for each
    frame size are kept in engines/ there.

    Taking film grain out on the GPU - -g scrub, and the software AV1
    profiles' own denoise wherever a card answers for it - needs an NVIDIA
    GPU and the CUDA toolkit's nvcc, on PATH or under /usr/local/cuda, to
    build the filter the first time. Without one the encoder takes the grain
    out itself, as it always has.

    Which ffmpeg build a run uses is described in docs/requirements.md."""

SVT_PSY_PARAMS = 'tune=0:enable-variance-boost=1:variance-boost-strength=2:variance-octile=6:qp-scale-compress-strength=1:enable-dlf=2:sharpness=1:enable-qm=1:qm-min=0:qm-max=15:keyint=10s:irefresh-type=2'

SVT_PSY_PARAMS_ANIMATION = 'tune=0:enable-variance-boost=1:variance-boost-strength=1:variance-octile=6:qp-scale-compress-strength=1:enable-dlf=2:sharpness=2:enable-qm=1:qm-min=8:qm-max=15:keyint=10s:irefresh-type=2'

VIDEO_PROFILES = f"""
x265BluRay|-c:v libx265 -crf 20 -preset slow -x265-params profile=main10
x265Fast|-c:v libx265 -crf 24 -preset medium -x265-params profile=main10
av1BluRay|-c:v libsvtav1 -crf 24 -preset 5 -svtav1-params {SVT_PSY_PARAMS}
av1Animation|-c:v libsvtav1 -crf 30 -preset 5 -svtav1-params {SVT_PSY_PARAMS_ANIMATION}
av1Fast|-c:v libsvtav1 -crf 30 -preset 8 -svtav1-params {SVT_PSY_PARAMS}
av1Constrained|-c:v libsvtav1 -b:v 3000k -qmin 30 -preset 8 -svtav1-params {SVT_PSY_PARAMS}
av1ConstrainedGood|-c:v libsvtav1 -b:v 1000k -qmin 28 -preset 5 -svtav1-params {SVT_PSY_PARAMS}
av1ConstrainedBad|-c:v libsvtav1 -b:v 600k -qmin 35 -preset 4 -svtav1-params {SVT_PSY_PARAMS}
av1ConstrainedBluRay|-c:v libsvtav1 -b:v 25000k -qmin 26 -preset 5 -svtav1-params {SVT_PSY_PARAMS}
hevcNvenc|-c:v hevc_nvenc -preset p7 -tune uhq -rc vbr -cq 24 -b:v 0 -profile:v main10 -spatial-aq 1 -aq-strength 8 -temporal-aq 1 -b_ref_mode middle -g 240 -forced-idr 1 -split_encode_mode disabled
av1Nvenc|-c:v av1_nvenc -preset p7 -tune uhq -rc vbr -cq 28 -b:v 0 -spatial-aq 1 -aq-strength 8 -temporal-aq 1 -b_ref_mode middle -g 240 -forced-idr 1 -split_encode_mode disabled
"""

# The libsvtav1 key only SVT-AV1-HDR has - not mainline SVT-AV1, and not
# SVT-AV1-PSY either, whose keys it inherited - so a build that parses it without
# complaint is linked against SVT-AV1-HDR. The value is the fork's documented
# "useful" setting, and the probe encode is all it is used for.
SVT_AV1_HDR_PROBE = "-c:v libsvtav1 -svtav1-params cdef-scaling=10"

# The libsvtav1 key only SVT-AV1-Essential has - neither mainline SVT-AV1 nor
# SVT-AV1-HDR has it - so a build that parses it without complaint is linked
# against SVT-AV1-Essential.
SVT_AV1_ESSENTIAL_PROBE = "-c:v libsvtav1 -svtav1-params distortion-bias-preset=0"

# The -p spelling that opts in to per-file vision profile selection.
AUTO_PROFILE = aivideoprofile.AUTO_PROFILE

AUDIO_PROFILES = """
opus|-c:a libopus
opusCustom|-c:a libopus
aac|-c:a aac
passthrough|-c:a copy
"""

# VBV (HRD) settings merged into -x265-params when an x265 encode carries a Dolby
# Vision RPU: x265 refuses to code one without them. The ceiling is the HEVC level
# 5.1 High tier one UHD Blu-ray Dolby Vision itself uses - far above anything the
# CRF presets produce, so it satisfies the requirement without ever binding.
DOLBY_VISION_VBV = "vbv-maxrate=160000:vbv-bufsize=160000"

# Opus bitrate for a track whose channel count is in neither the shared table nor
# its stereo fallback.
DEFAULT_AUDIO_BITRATE = "120"

# The NVENC tuning the *Nvenc rows ask for, and what to use when the build cannot:
# uhq enables lookahead and the temporal filter by itself, and needs HEVC or AV1 on
# Turing+ AND an ffmpeg built against an SDK that exposes it.
NVENC_TUNE_WANTED = "uhq"
NVENC_TUNE_FALLBACK = "hq"

# What -t asks a conversion to save, as a share of the source's video bitrate.
DEFAULT_BITRATE_SAVING = "50"

# The chunking table is calibrated for this many threads and scaled to the
# machine's own count.
REFERENCE_CORES = 32

# Constant-quality levels are per coded pixel, so smaller frames magnified to
# fill the same screen need a lower CRF/CQ while larger frames tolerate a higher
# one. Anchored at 1080p (1920 wide = 0), moving 3.5 levels per doubling of
# effective width, and clamped to [-6, +2] so SD gets real protection down to
# small web video while 4K/8K never climb into blocking. A signed number to ADD,
# so positive is softer and smaller; unreadable sizes get 0 rather than a guess.
QUALITY_BIAS_REFERENCE_WIDTH = 1920
QUALITY_BIAS_PER_DOUBLING = 3.5
QUALITY_BIAS_MIN = -6
QUALITY_BIAS_MAX = 2

# How many chunks one file of each tier is cut into on a REFERENCE_CORES machine.
# Driven by resolution rather than length: the smaller the frames, the less work a
# single encoder spreads across cores. A 2160p frame already saturates the CPU and
# is left whole. "unknown" gets the middle rung, which is safe in both directions.
CHUNK_COUNT_TABLE = """
4320p   1
2160p   1
1440p   2
1080p   3
720p    4
SD      6
unknown 3
"""

# Plausible peak RAM (GiB) per parallel 10-bit SVT-AV1 Random Access worker at
# each encoded resolution tier (picture/reference/lookahead buffers plus the
# ffmpeg decode/filter pipeline). Used to decide whether to enable
# SVT-AV1-Essential's low-memory=1 when available host RAM is tight.
SVT_AV1_WORKER_GIB = {
    "4320p": 32.0,
    "2160p": 18.0,
    "1440p": 7.0,
    "1080p": 3.5,
    "720p": 1.5,
    "SD": 1.0,
    resolutions.UNKNOWN_TIER: 3.5,
}
SVT_AV1_RAM_HEADROOM = 0.80


class Chunk(NamedTuple):
    """One time-range of a source for one encoder, ``number`` from 0 out of ``total``:
    ``span`` seconds from ``start``, and to the end of the stream for the ``final``
    one."""

    relative: str
    number: int
    start: str
    span: str
    final: bool
    total: int

    @property
    def label(self) -> str:
        return "%s (chunk %d of %d)" % (self.relative, self.number + 1, self.total)


_ENCODER = re.compile(r"-c:v\s+(\S+)")
_LEVEL = re.compile(r"(-crf|-cq)\s+([0-9]+)")


# Where the help text of every option starts.
_HELP_COLUMN = 18


def _one_of(names: list[str]) -> str:
    """The names an option takes, as help lines of their own."""
    indent = " " * _HELP_COLUMN
    return textwrap.fill("One of: %s." % ", ".join(names), width=80,
                         initial_indent=indent, subsequent_indent=indent,
                         break_long_words=False, break_on_hyphens=False)


def _profile_names(table: str, path: str) -> list[str]:
    """The profiles -h lists: the built-ins and those in the user's file at
    ``path``. A file that cannot be read adds none, so -h always answers; a
    run refuses such a file, naming its faulty line."""
    try:
        table = _profiles_over(table, path)
    except (UserProfileError, OSError, UnicodeDecodeError):
        pass
    return [name for name, _sep, _args in _rows(table)]


def _options() -> str:
    """The option block with the names each option takes filled in from the
    tables they are looked up in."""
    video = _profile_names(VIDEO_PROFILES, video_profile_file())
    audio = _profile_names(AUDIO_PROFILES, audio_profile_file())
    tiers = [spelling for tier in resolutions.TABLE
             for spelling in (tier.name, *tier.aliases)]
    return (OPT_SPEC
            .replace("{videoProfiles}", _one_of([AUTO_PROFILE, *video]))
            .replace("{audioProfiles}", _one_of(audio))
            .replace("{tiers}", _one_of(tiers)))


def spec(program: str) -> "clioptions.Spec":
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=_options(),
        long=OPT_LONG,
        vars="j:CORES p:videoProfile a:audioProfile b:customAudioBitrate "
             "d:audioDownmix "
             "e:nvencEnginesOverride Q:videoQuality f:videoFastDecode "
             "g:videoGrain m:maxVideoResolution u:upscaleResolution D:fieldOrder "
             "P:instructions F:svtFork R:redo",
        flags="optionalArg:t:^[0-9]+$",
        checks="d | enum:%s | channel layout"
               % "\\|".join(enums.AUDIO_DOWNMIXES),
        retired=(("s", "surround", "-d 7.1"),),
        column=_HELP_COLUMN,
        tail=USAGE_TAIL,
    ))


# --- the profile tables -------------------------------------------------------

def profile_args(table: str, wanted: str) -> str:
    """``profileArgs``: a named profile's ffmpeg arguments.

    Raises :class:`UnknownProfile`, which carries the known names, rather than
    answering with nothing: a typo in -p or -a has to stop the run before a file
    is touched, and the message that stops it is the list.
    """
    for name, _sep, args in _rows(table):
        if name == wanted:
            return args
    raise UnknownProfile(wanted, [name for name, _sep, _args in _rows(table)])


class UnknownProfile(Exception):
    def __init__(self, wanted: str, known: list) -> None:
        self.wanted, self.known = wanted, known

    def text(self) -> str:
        return ('Unknown profile "%s". Known profiles:\n' % self.wanted
                + "".join("    %s\n" % name for name in self.known))


def _rows(table: str) -> list:
    return [line.partition("|") for line in table.split("\n") if line.strip()]


def encoder_of(args: str) -> str:
    """The video encoder an argument string names, e.g. libsvtav1 or
    hevc_nvenc - the *nvenc* suffix being what flags a hardware encode."""
    found = _ENCODER.search(args)
    return found.group(1) if found else ""


# --- the user's profile files -------------------------------------------------

def video_profile_file() -> str:
    """Where the user's video-profiles file is, whether or not there is one."""
    return os.path.join(settings.config_home(), "video-profiles")


def audio_profile_file() -> str:
    """Where the user's audio-profiles file is, whether or not there is one."""
    return os.path.join(settings.config_home(), "audio-profiles")


class UserProfileError(Exception):
    """The user's profile file cannot be used as it stands."""

    def __init__(self, path: str, number: int) -> None:
        super().__init__()
        self.path, self.number = path, number

    def text(self) -> str:
        return ('%s, line %d: not a name|arguments line' % (self.path,
                                                            self.number))


def user_rows(path: str) -> list:
    """The rows in a profile file at ``path``: name|arguments per line,
    '#' comments and blank lines ignored, and the later of two rows with
    one name the one that stands. No file at all, no rows; a line that is
    not a row is a :class:`UserProfileError` naming the file and the line,
    so the run refuses it before a source is touched."""
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.readlines()
    except FileNotFoundError:
        return []
    rows: dict = {}
    for number, line in enumerate(lines, 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        name, sep, args = text.partition("|")
        if not sep or not name.strip() or not args.strip():
            raise UserProfileError(path, number)
        rows[name.strip()] = args.strip()
    return list(rows.items())


def user_video_profile_names() -> list:
    """The names the user's video-profiles file defines, built-in or not."""
    return [name for name, _args in user_rows(video_profile_file())]


def user_audio_profile_names() -> list:
    """The names the user's audio-profiles file defines, built-in or not."""
    return [name for name, _args in user_rows(audio_profile_file())]


def _profiles_over(table: str, path: str) -> str:
    """The table with the user's file at ``path`` over it: a user row with
    one of the table's names replaces that row, and one with a new name is
    added after the built-ins, in the file's order - so a refusal that lists
    the known profiles lists the user's too, and the built-ins keep theirs."""
    overrides = dict(user_rows(path))
    rows = [(name, overrides.pop(name, args))
            for name, _sep, args in _rows(table)]
    rows.extend(overrides.items())
    return "\n".join("%s|%s" % (name, args) for name, args in rows)


def video_profiles() -> str:
    """The video profiles as this host has them: the built-ins with the
    user's video-profiles file over them."""
    return _profiles_over(VIDEO_PROFILES, video_profile_file())


def resolve_video_profile(wanted: str) -> tuple[str, bool]:
    """Resolve ``-p <wanted>`` to ``(ffmpeg_args, is_auto)``.

    ``auto`` is accepted as the explicit opt-in to per-file vision profile
    selection and resolves against :data:`aivideoprofile.DEFAULT_PROFILE` for
    startup validation and ffmpeg capability probing. Every other name is
    looked up strictly in :func:`video_profiles`.
    """
    if wanted == AUTO_PROFILE:
        return profile_args(video_profiles(), aivideoprofile.DEFAULT_PROFILE), True
    return profile_args(video_profiles(), wanted), False


def audio_profiles() -> str:
    """The audio profiles as this host has them: the built-ins with the
    user's audio-profiles file over them."""
    return _profiles_over(AUDIO_PROFILES, audio_profile_file())


# --- the quality level --------------------------------------------------------

def video_quality_flag(args: str) -> str:
    """``videoQualityFlag``: the flag this argument string sets its constant
    quality with, or "" when it does not encode at a constant quality at all.

    The same knob under two names: -crf for the software encoders, -cq for the
    NVENC ones. The av1Constrained* rows have neither - they target an average
    bitrate, so there is no level for -Q to override.
    """
    padded = " %s " % args
    if " -crf " in padded:
        return "-crf"
    if " -cq " in padded:
        return "-cq"
    return ""


def video_quality_max(args: str) -> int:
    """``videoQualityMax``: the top of that encoder's scale. SVT-AV1's CRF runs to
    63; x265's CRF and NVENC's CQ both stop at 51.

    Used both to reject an out-of-range -Q up front and to clamp the resolution
    bias, so the two cannot disagree about what the encoder will accept.
    """
    return 63 if "libsvtav1" in args else 51


def quality_bias_for(width, height, sar="") -> int:
    """``qualityBiasFor``: how far to move a profile's level for a frame this size.

    A continuous log2 curve over the frame's 16:9-equivalent display width,
    anchored at 1080p (1920px = 0) and clamped to [QUALITY_BIAS_MIN,
    QUALITY_BIAS_MAX]. Unreadable sizes return 0 rather than guessing.
    """
    effective = resolutions.effective_width(width, height, sar)
    if effective <= 0:
        return 0
    raw = QUALITY_BIAS_PER_DOUBLING * math.log2(
        effective / QUALITY_BIAS_REFERENCE_WIDTH)
    return max(QUALITY_BIAS_MIN, min(QUALITY_BIAS_MAX, round(raw)))


def quality_bias_spellings(max_resolution: str = "") -> str:
    """Reference points of the curve as "4320p +2, 2160p +2, ..., 1080p 0, ..."
    for the startup summary, generated from ``quality_bias_for`` so the run
    cannot describe a bias it will not apply - and without the tiers above a
    -m <max_resolution> ceiling, which no file of the run is encoded at."""
    cap = resolutions.ceiling(max_resolution) if max_resolution else None
    parts = []
    for tier in reversed(resolutions.TABLE):
        if cap and (tier.width > cap[0] or tier.height > cap[1]):
            continue
        bias = quality_bias_for(tier.width, tier.height)
        # +2 / -2 say "moved" where a bare 2 would read as the level itself; 0 is
        # written plainly, because "+0" only looks like a decision that was made.
        parts.append("%s %s" % (tier.name, bias if bias == 0 else "%+d" % bias))
    sd_top = quality_bias_for(1024, 576)
    parts.append("%s %+d..%+d" % (resolutions.SUB_TIER, sd_top, QUALITY_BIAS_MIN))
    parts.append("%s 0" % resolutions.UNKNOWN_TIER)
    return ", ".join(parts)


def apply_video_quality(args: str, width="", height="", given: bool = False,
                        quality: str = "", softer: int = 0, sar="") -> str:
    """``applyVideoQuality``: that argument string with its level settled.

    The -Q value when one was given, or the profile's own level moved by the
    resolution bias and by ``softer`` when it was not. The two dimensions are the size the file is
    ENCODED at, not the size it arrived at: with -m in play those differ, and it is
    the encoded frame that decides whether a level is generous or mean. A profile
    with no quality flag comes back untouched.
    """
    flag = video_quality_flag(args)
    if not flag:
        return args
    if given:
        level = quality
    else:
        found = _LEVEL.search(args)
        # No number to move: leave the arguments exactly as the profile wrote
        # them rather than inventing a level for it.
        if not found:
            return args
        level = str(min(max(int(found.group(2))
                            + quality_bias_for(width, height, sar)
                            + softer, 0), video_quality_max(args)))
    return re.sub(r"%s [0-9]+" % re.escape(flag), "%s %s" % (flag, level), args,
                  count=1)


def apply_nvenc_tune(args: str, tune: str = NVENC_TUNE_WANTED) -> str:
    """``applyNvencTune``: that argument string with its -tune replaced by the
    tuning this build actually accepts.

    A no-op for a software profile, for a row with no -tune, and whenever the
    wanted tuning is the resolved one - so it is safe to apply to everything.
    """
    if " -tune " not in " %s " % args or tune == NVENC_TUNE_WANTED:
        return args
    return args.replace(" -tune %s " % NVENC_TUNE_WANTED, " -tune %s " % tune)


# --- the chunk plan -----------------------------------------------------------

def chunk_count_for(width, height, cores: int) -> int:
    """``chunkCountFor``: how many chunks a video of this pixel size is cut into on
    THIS machine - its tier's row, scaled linearly from the reference core count."""
    tier = resolutions.tier_of(width, height)
    base = None
    for row in CHUNK_COUNT_TABLE.split("\n"):
        fields = row.split()
        if len(fields) != 2:
            continue
        # The unknown rung doubles as the fallback for a tier this table has no
        # row for, so a ladder that grows one cannot quietly stop chunking here.
        if fields[0] == tier or (fields[0] == resolutions.UNKNOWN_TIER
                                 and base is None):
            base = int(fields[1])
    if base is None:
        return 1
    return max(1, int(base * cores / REFERENCE_CORES + 0.5))


def equal_boundaries(duration, count: int) -> list:
    """``equalBoundaries``: the count-1 interior cut points that split a file into
    equal chunks, and nothing at all for fewer than two.

    Equal-length is where the cuts start from, not where they end up: the seam
    is exact at any boundary, because every chunk opens with a keyframe, but a
    keyframe mid-shot is wasted, so each one is then moved onto the nearest
    change of picture (`medialib/lib/scenecuts.py`).
    """
    from medialib.lib import formatting
    total = formatting.awk_number(duration)
    if count < 2:
        return []
    segment = total / count
    return ["%.3f" % (step * segment) for step in range(1, count)]


def nvenc_engines_for(gpu_name: str) -> int:
    """``nvencEnginesFor``: a best-effort count of independent NVENC engines.

    The real count needs the Video Codec SDK, so it is guessed from the model and
    can always be overridden with -e. An extra parallel session on a one-engine
    card time-slices; it is not an error.
    """
    return 3 if "5090" in (gpu_name or "") else 2


# Hardware encodes keep one chunk per NVENC engine on shorter files (under ~20
# minutes) so upfront scene-cut probing stays minimal, and subdivide up to
# NVENC_CHUNKS_PER_ENGINE per engine on longer files so per-chunk grain
# measurement overlaps the encode and trims end-of-file tail latency.
NVENC_CHUNKS_PER_ENGINE = batchplan.VIDEO_CHUNKS_PER_ENGINE
NVENC_MIN_CHUNK_SECONDS = batchplan.VIDEO_SUBDIVIDE_CHUNK_SECONDS
NVENC_SUBDIVIDE_MIN_SECONDS = batchplan.VIDEO_SUBDIVIDE_MIN_SECONDS


def nvenc_chunk_count(engines: int, duration: float, *,
                      whole_batch: bool = False) -> int:
    """How many chunks a hardware encode of ``duration`` seconds is cut into
    for ``engines`` concurrent NVENC sessions."""
    return batchplan.video_chunk_count(engines, duration,
                                       whole_batch=whole_batch)


# --- the video argument string ------------------------------------------------
# Every profile is turned into a full output-argument string here rather than
# baked into the table, so one place guarantees 10-bit output and correct
# colour/HDR handling for every encoder, software or hardware.

def pix_fmt_for(args: str) -> str:
    """``pixFmtFor``: the 10-bit pixel format the encoder wants. 10-bit for every
    source, SDR or HDR, because it avoids banding at no meaningful cost."""
    if any(kind in args for kind in ("nvenc", "vaapi", "qsv")):
        return "p010le"
    return "yuv420p10le"


def merge_param(args: str, flag: str, fragment: str) -> str:
    """``mergeParam``: prepend a fragment to an existing colon-delimited
    "<flag> <value>" option, or append the flag when it is not there.

    Prepending rather than appending is what lets a caller inject a key the row
    also carries: duplicate keys in -svtav1-params have no defined precedence.
    """
    if flag + " " in args:
        return args.replace(flag + " ", "%s %s:" % (flag, fragment), 1)
    return "%s %s %s" % (args, flag, fragment)


def dolby_vision_args(args: str, mode: str) -> str:
    """``dolbyVisionArgs``: the encoder's Dolby Vision switch.

    ``mode`` is "1" to carry the source's RPU through, "0" to strip it explicitly,
    or "" when the source is not Dolby Vision at all and ffmpeg's own "auto"
    default is right. 0 is not the same as empty: auto would turn DV on by itself
    for a DV source and fail an encode already known not to work.

    Only added for an encoder that has the switch, so hardware arguments come back
    untouched. libx265 additionally refuses to code an RPU without VBV settings.
    """
    if not mode:
        return args
    encoder = encoder_of(args)
    if any(kind in encoder for kind in ("nvenc", "vaapi", "qsv")):
        return args
    if mode == "1":
        if encoder == "libx265":
            args = merge_param(args, "-x265-params", DOLBY_VISION_VBV)
        return args + " -dolbyvision 1"
    return args + " -dolbyvision 0"


def cropped_size(width, height, crop: str) -> tuple:
    """The frame size left after a ``w:h:x:y`` crop, or the size as it came for a
    file with no crop.

    One place answers it, because three decisions read the same number - what the
    scale filter is aimed at, which tier biases the quality level, and how many
    chunks the file is cut into - and a crop that only reached some of them would
    encode a frame nobody sized for.
    """
    fields = crop.split(":") if crop else []
    if len(fields) != 4 or not all(field.isdigit() for field in fields):
        return width, height
    return fields[0], fields[1]


# The HDR10 picture of a Dolby Vision only source: its RPU applied by libplacebo,
# to BT.2020 PQ. The tone mapping is off, because by default libplacebo fits the
# picture to the brightness it measures, and the grade would not survive that.
DOLBY_VISION_TO_HDR10 = (
    "libplacebo=apply_dolbyvision=1:colorspace=bt2020nc:color_primaries=bt2020"
    ":color_trc=smpte2084:range=tv:format=yuv420p10le"
    ":tonemapping=clip:peak_detect=0")
HDR10_COLOR_ARGS = (" -color_primaries bt2020 -color_trc smpte2084"
                    " -colorspace bt2020nc -color_range tv")


def deinterlace_filter(order: str) -> str:
    """The filter that makes one whole frame of each interlaced one, whose first
    field is the ``order``'s: "tff" or "bff"; "" for no order. Every frame, since the
    file's own flags are often wrong."""
    return "bwdif=mode=send_frame:parity=%s:deint=all" % order if order else ""


def video_filter_args(width, height, ceiling: str, crop: str = "",
                      to_hdr10: bool = False, deinterlace: str = "") -> str:
    """``videoFilterArgs``: the filter chain a file is encoded through - the
    deinterlacing for a field order, which a crop would turn around, then the
    measured crop, then the conversion of a Dolby Vision only picture to HDR10
    (``to_hdr10``), then the -m downscale - or nothing when it needs none.

    In that order, because the ceiling is a ceiling on the PICTURE: a scope film
    stored in a 16:9 frame is 1080p once its bands are off, and scaling first
    would spend the tier's pixels on black. Both sizes are computed here as fixed
    numbers rather than left to a min(iw,1920) expression, so every chunk of one
    file encodes to the same size.
    """
    chain = [deinterlace_filter(deinterlace)] if deinterlace else []
    if crop:
        chain.append("crop=" + crop)
    if to_hdr10:
        chain.append(DOLBY_VISION_TO_HDR10)
    width, height = cropped_size(width, height, crop)
    if ceiling:
        capped_width, capped_height = resolutions.capped(width, height, ceiling)
        if (capped_width, capped_height) != (width, height):
            chain.append("scale=%s:%s" % (capped_width, capped_height))
    if not chain:
        return ""
    return " -vf " + ",".join(chain)


def with_first_filter(args: str, chain: str) -> str:
    """The video arguments with ``chain`` ahead of every filter the file already
    has. One -vf only: ffmpeg keeps the last of several."""
    if " -vf " in args:
        return args.replace(" -vf ", " -vf %s," % chain, 1)
    return "%s -vf %s" % (args, chain)


def without_filters(args: str) -> tuple[str, str]:
    """The filter chain in the video arguments ("" for none), and the arguments
    without it."""
    head, found, rest = args.partition(" -vf ")
    if not found:
        return "", args
    chain, _space, tail = rest.partition(" ")
    return chain, ("%s %s" % (head, tail)).strip()


def measures_noise(settings) -> bool:
    """Whether how much grain a source has is asked before its encode: only where
    something is to take it out."""
    return settings.grain_probe_wanted and (
        settings.encoder != "av1_nvenc" or bool(settings.scrub_binary))


def encode_decode_args(settings) -> list:
    """The hardware decode flags of the file's own encode. NVDEC only there: an
    encode on NVENC holds its share of the card, and the probes do not. Where
    the run's READS were promoted onto the card per file, the encoder's input
    still reads on the machine's own rung (``decode_machine_accel``): a read
    that fails falls back and measures again, an encode that dies on a decoder
    failing mid-film loses the film."""
    rung = (settings.decode_accel if settings.decode_machine_accel is None
            else settings.decode_machine_accel)
    return ["-hwaccel", "cuda"] if settings.nvdec else rung.split()


def decode_rungs(settings) -> tuple[str, ...]:
    """Every usable hardware decode rung for parallel reads on this file,
    best rung first (e.g. NVDEC then Intel VAAPI when both exist)."""
    from medialib.lib import decodepool
    return decodepool.rungs_for(settings.decode_accel,
                                settings.decode_machine_accel or "")


def scrubs_grain(settings) -> bool:
    """Whether the file's grain is taken out on the GPU ahead of its encoder.

    Skipped when upscaling or carrying a Dolby Vision RPU through the encode:
    the rawvideo Matroska pipe around grainscrub cannot carry per-frame
    AV_FRAME_DATA_DOVI_METADATA, so the encoder must decode and denoise
    in-process to keep the RPU.
    """
    return (bool(settings.scrub_binary) and not settings.upscale_size
            and settings.dolby_vision_mode != "1"
            and int(settings.grain_level or 0) > 0)


def with_chunk_end(args: str, span: str, ahead: str = "") -> str:
    """``withChunkEnd``: the video arguments of a chunk that stops ``span``
    seconds after its cut, as the first filter of the file's chain. "" for a
    chunk that runs to the end.

    Not -t, because -t counts from the chunk's first FRAME, while -ss drops
    frames by the seek point: every chunk after the first then reaches past the
    next cut by up to a frame, and so does the first when the video starts after
    the container (an AAC track's priming leaves it a few ms late). Each such
    frame is encoded twice and the joined video runs a frame long per seam.
    trim's end is measured from the seek point like -ss, so the chunks tile the
    source exactly. First in the chain, so it drops frames before they are
    cropped or scaled.

    ``ahead`` is how many seconds before its cut the chunk was sought to, ""
    for none: those frames are dropped too, and the times count from the cut
    again.
    """
    from medialib.lib import formatting
    if not ahead:
        return with_first_filter(args, "trim=end=" + span) if span else args
    end = ":end=%.3f" % (formatting.awk_number(ahead)
                         + formatting.awk_number(span)) if span else ""
    return with_first_filter(args, "trim=start=%s%s,setpts=PTS-%s/TB"
                             % (ahead, end, ahead))


# The sources this command converts, by lower-cased extension.
SOURCE_EXTENSIONS = enums.VIDEO_EXTENSIONS


def output_stem_for(relative: str, input_dir: str) -> str:
    """A source's output name relative to the output folder, without the
    extension every output shares.

    Normally the source's own stem; but when another source in the same folder
    shares it - a.mkv and a.mp4 would both become a.mkv - the source extension
    is folded into the name so neither conversion lands on the other's output,
    or mistakes it for its own finished one. Read off the input folder, so it
    is stable across reruns and the resume check keeps finding what it made.
    """
    stem, extension = os.path.splitext(relative)
    if not extension:
        return stem
    folder, own = os.path.split(stem)
    sharing = 0
    try:
        with os.scandir(os.path.join(input_dir, folder)) as entries:
            for entry in entries:
                if (enums.lower_extension_of(entry.name) in SOURCE_EXTENSIONS
                        and os.path.splitext(entry.name)[0] == own):
                    sharing += 1
    except OSError:
        pass
    if sharing > 1:
        return "%s-%s" % (stem, extension[1:])
    return stem


def output_path_of(relative: str, input_dir: str, output_dir: str) -> str:
    """Where a source's finished conversion goes: the mirrored path, as
    Matroska, under :func:`output_stem_for`'s name."""
    return os.path.join(output_dir,
                        output_stem_for(relative, input_dir) + ".mkv")


def video_only_path_for(relative: str, output_dir: str,
                        input_dir: str = "") -> str:
    """``videoOnlyPathFor``: where the failsafe copy of a finished video encode
    lands - the normal output path with a marker before the extension.

    Marked so the incomplete file is obvious, is never mistaken for a finished
    one, and leaves the real output path free for a later rerun. Given the
    input folder, two sources sharing a stem are kept apart the way their
    outputs are.
    """
    stem = (output_stem_for(relative, input_dir) if input_dir
            else os.path.splitext(relative)[0])
    return "%s/%s (video only).mkv" % (output_dir, stem)


def video_source_for(relative: str, input_dir: str,
                     prepared: str = "") -> str:
    """``videoSourceFor``: the file this conversion's VIDEO is read from - the
    source, or the Dolby Vision profile 8.1 intermediate prepared for it.

    Only the video pass goes through here: the audio, subtitles, attachments,
    chapters and metadata are always taken from the ORIGINAL, which is the only
    file that still has them.
    """
    return prepared or os.path.join(input_dir, relative)


def warn_source_geometry(relative: str, verdict: str, sar: str, log=log) -> None:
    """``warnSourceGeometry``: report an interlaced or anamorphic source, once,
    and change nothing about the encode.

    Deliberately a warning and not a filter: deinterlacing picks a field order, a
    cadence and an output frame rate, un-squeezing picks a target pixel grid, and
    each is a judgement about what the source IS that some material defeats and
    nothing can undo afterwards.
    """
    if verdict not in ("", "unknown", "N/A", "progressive"):
        log("WARNING: %s is interlaced (measured from its own frames) - "
            "encoding it as-is, without deinterlacing (-D)." % relative)
    # 0:1 is ffprobe for "no pixel aspect recorded", which is not the same claim
    # as a non-square one and is not worth a warning.
    if sar not in ("", "unknown", "N/A", "0:1", "1:1"):
        log("WARNING: %s has non-square pixels (sample aspect ratio %s) - "
            "encoding it as-is, at its coded size." % (relative, sar))


# --- the arguments for one file -----------------------------------------------

def svt_av1_hdr_args(args: str) -> str:
    """``svtAv1HdrArgs``: a libsvtav1 row as SVT-AV1-HDR is given it.

    The row minus the one key that overrules a deliberate SVT-AV1-HDR default:
    qm-min=0 undoes the fork's minimum quantisation matrix of 6, chosen there for
    more consistent quality. The rest of the row is either the fork's own default
    already or a tuning of ours worth keeping. Nothing is ADDED for HDR: the fork
    switches a PQ source to its PQ variance-boost curve by itself, from the
    transfer the colour signalling already hands it.
    """
    return args.replace("qm-min=0:", "").replace(":qm-min=0", "")


def svt_av1_essential_args(args: str) -> str:
    """A libsvtav1 row as SVT-AV1-Essential is given it.

    Drops ``qm-min=0`` so Essential keeps its own tuned minimum quantisation
    matrix default (``qm-min=2``).
    """
    return args.replace("qm-min=0:", "").replace(":qm-min=0", "")


def svt_av1_low_memory_needed(width, height, cores: int,
                              available_bytes: int | None = None) -> bool:
    """Whether parallel SVT-AV1 workers at ``width`` x ``height`` would exceed
    the safe share of truly available host RAM, warranting ``low-memory=1``.

    Returns False when available RAM cannot be probed (``0``), so an unreadable
    probe never throttles an encode unnecessarily.
    """
    available = (hostmem.available_ram_bytes()
                 if available_bytes is None else available_bytes)
    if available <= 0:
        return False
    tier = resolutions.tier_of(width, height)
    per_worker = SVT_AV1_WORKER_GIB.get(
        tier, SVT_AV1_WORKER_GIB[resolutions.UNKNOWN_TIER])
    workers = chunk_count_for(width, height, cores)
    needed = workers * per_worker * (1024 ** 3)
    return needed > available * SVT_AV1_RAM_HEADROOM


def video_ffmpeg(settings) -> str:
    """The ffmpeg a file's video encode runs: the SVT-AV1 build chosen for
    that file, or the run's own, reached by name on PATH."""
    return settings.svt_ffmpeg or "ffmpeg"


def build_video_args(base: str, path: str, settings) -> str:
    """``buildVideoArgs``: the COMPLETE video output-argument string for a file.

    The profile's own arguments, plus the 10-bit pixel format, the colour
    signalling, and - for an HDR source that carries it - the mastering-display and
    content-light metadata merged in the way each encoder wants it. Plus the Dolby
    Vision switch for the file, the settled quality level, the NVENC tuning this
    build accepts and, for the AV1 software encoders, the file's grain level and
    the -f fast-decode level.

    Every consumer assembles its arguments through here, so this is the one place
    any of those per-run or per-file decisions is applied.
    """
    # The source's coded size, read ONCE and used for both decisions that depend
    # on it: the -m downscale filter, and the resolution bias on the quality
    # level. Reading it once is what keeps the bias describing the frame the scale
    # filter actually produces rather than the one that arrived. The bias is taken
    # from the CROPPED frame for the same reason: black bands cost an encoder
    # nothing, so they must not decide how hard the picture beside them is coded.
    width, height, _order, sar = videosource.video_dimensions(path)
    crop_width, crop_height = cropped_size(width, height, settings.crop)
    enc_width, enc_height = resolutions.capped(crop_width, crop_height,
                                               settings.max_resolution)
    # An upscaled file is encoded at the size it was enlarged to, with square
    # pixels, and it is that frame the bias has to describe.
    if settings.upscale_size:
        enc_width, enc_height = settings.upscale_size.split("x")
        sar = ""

    base = apply_video_quality(base, enc_width, enc_height,
                               settings.quality_given, settings.quality,
                               settings.softer, sar=sar)
    base = apply_nvenc_tune(base, settings.nvenc_tune)
    encoder = encoder_of(base)
    if encoder == "libsvtav1" and settings.svt_av1_hdr:
        base = svt_av1_hdr_args(base)
    elif encoder == "libsvtav1" and settings.svt_av1_essential:
        base = svt_av1_essential_args(base)

    # The libsvtav1 settings the profile row deliberately leaves out, merged
    # in here rather than written into the row so the row cannot carry a stale
    # value that would duplicate the injected key.
    if encoder == "libsvtav1":
        extra = ""
        # film-grain-accompanies-denoise: asking for synthesis without the denoise
        # would store the source's grain AND re-generate more on top of it -
        # except where the GPU filter runs ahead of the encode and has already
        # taken the source's grain out, which is when the denoise is the GPU's
        # and the encoder's cores are left to the coding itself.
        if int(settings.grain_level or 0) > 0:
            extra += "film-grain=%s%s:" % (
                settings.grain_level,
                "" if scrubs_grain(settings) else ":film-grain-denoise=1")
        if settings.fast_decode:
            extra += "fast-decode=%s:" % settings.fast_decode
        if (settings.svt_av1_essential
                and svt_av1_low_memory_needed(enc_width, enc_height,
                                              settings.cores)):
            extra += "low-memory=1:"
        if extra:
            base = merge_param(base, "-svtav1-params", extra.rstrip(":"))

    color_args = (HDR10_COLOR_ARGS if settings.dolby_vision_to_hdr10
                  else videosource.video_color_args(path))
    # SVT-AV1-Essential defaults luminance-qp-bias to 10 (for SDR) and only
    # auto-disables it on HDR via its standalone FFMS2 reader, not through
    # libsvtav1 in ffmpeg. Turn it off explicitly on PQ/HLG sources.
    if (encoder == "libsvtav1" and settings.svt_av1_essential
            and (" -color_trc smpte2084" in color_args
                 or " -color_trc arib-std-b67" in color_args)):
        base = merge_param(base, "-svtav1-params", "luminance-qp-bias=0")
    metadata = videosource.hdr_master_display(path)
    if metadata:
        display, _space, light = metadata.rpartition(" ")
        if encoder == "libx265":
            # hdr-opt is x265's PQ-SPECIFIC block-level optimisation: it reasons
            # about where the PQ curve puts its steps, so it belongs to a
            # smpte2084 source and not to an HLG one carrying the same static
            # metadata. The metadata itself goes on either way.
            fragment = ("repeat-headers=1:master-display=%s:max-cll=%s"
                        % (display, light))
            if " -color_trc smpte2084" in color_args:
                fragment = "hdr-opt=1:" + fragment
            base = merge_param(base, "-x265-params", fragment)
        elif encoder == "libsvtav1":
            base = merge_param(base, "-svtav1-params",
                               "mastering-display=%s:content-light=%s"
                               % (videosource.svt_master_display(display),
                                  light))
        elif "nvenc" in encoder and settings.nvenc_master_display:
            base += " -master_display %s -max_cll %s" % (display, light)

    base = dolby_vision_args(base, settings.dolby_vision_mode)
    # The upscaler has cropped and sized the frames already, so the only filter
    # left for ffmpeg is the one putting the new picture's signalling on them.
    if settings.upscale_size:
        color_args = videosource.upscaled_color_args(color_args)
        return "%s -pix_fmt %s%s -vf %s" % (
            base, pix_fmt_for(base), color_args,
            videosource.color_setparams(color_args))
    return "%s -pix_fmt %s%s%s" % (base, pix_fmt_for(base), color_args,
                                   video_filter_args(width, height,
                                                     settings.max_resolution,
                                                     settings.crop,
                                                     settings.dolby_vision_to_hdr10,
                                                     settings.deinterlace))


# How far short of its source an encode may measure and still be the WHOLE of it.
#
# Two containers' stated durations, compared: neither is a count of the frames,
# and they disagree by milliseconds for reasons that have nothing to do with what
# was lost. A re-join ends with its last chunk, rounded to that one's own
# timebase; a muxed output states whichever stream ends LAST, and an Opus track
# drops the priming an AAC one carried, so it ends a few milliseconds before the
# source's audio did. Neither comes near a second. What this is here to catch
# does: an encode that died stops where it was, and an output whose mux was killed
# stops wherever the kill landed.
#
# A second, not durationcheck's larger "one second or one percent". The percent
# is for an audio source that only ESTIMATES its length; a video source states
# its own, and one percent of a film is over a minute - room for a mux killed
# near its end to pass for finished. Nothing this tool completed needs it: the
# intermediate has to clear this bar before it is muxed at all, and the mux copies
# that video stream into an output at least as long.
LENGTH_SLACK_SECONDS = 1.0


def video_intermediate_complete(directory: str, source_duration) -> bool:
    """``videoIntermediateComplete``: is the video-only intermediate a COMPLETE
    encode of the source?

    A missing, empty or short video.mkv means the video pass itself failed, and
    half a video is not worth keeping. Short by more than
    ``LENGTH_SLACK_SECONDS``, that is: less than that is the rounding between two
    containers' durations.

    It says nothing about a hole in the middle: a re-join puts every chunk at its
    own time, so one that is missing or short leaves the length as it was. The
    chunks are checked one by one before they are joined, and a set that is not
    whole is never made into a video.mkv.
    """
    from medialib.lib import formatting
    path = os.path.join(directory, "video.mkv")
    try:
        if os.path.getsize(path) <= 0:
            return False
    except OSError:
        return False
    out = formatting.awk_number(videosource._probe([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nk=1:nw=1", path]).strip() or 0)
    return out > 0 and out >= (formatting.awk_number(source_duration)
                               - LENGTH_SLACK_SECONDS)


def sum_encode_progress(directory: str) -> tuple:
    """``sumEncodeProgress``: how far this file's video encode has got, as
    (frames, microseconds, bytes written).

    Every parallel job writes an ffmpeg -progress file, each key re-appended on
    every update, so the LAST occurrence per file is that chunk's position and the
    per-file totals sum to the file's. The bytes are video only: every job writes
    a video-only intermediate.
    """
    frames = micros = written = 0
    try:
        names = sorted(name for name in os.listdir(directory)
                       if name.startswith("prog."))
    except OSError:
        return 0, 0, 0
    for name in names:
        one_frames = one_micros = one_written = 0
        try:
            with open(os.path.join(directory, name)) as handle:
                for line in handle:
                    key, _sep, value = line.strip().partition("=")
                    if key == "frame":
                        one_frames = _as_int(value)
                    elif key == "out_time_us":
                        one_micros = _as_int(value)
                    elif key == "total_size":
                        one_written = _as_int(value)
        except OSError:
            continue
        frames += one_frames
        micros += one_micros
        written += one_written
    return frames, micros, written


def kept_progress_path(directory: str) -> str:
    """The file that says how much of a film an earlier run encoded, in the words of
    ffmpeg's progress files."""
    return os.path.join(directory, "kept.progress")


def _kept_progress(directory: str) -> tuple:
    """That file's (microseconds, bytes)."""
    said = {}
    try:
        with open(kept_progress_path(directory), encoding="ascii") as handle:
            for line in handle:
                key, _sep, value = line.strip().partition("=")
                said[key] = _as_int(value)
    except OSError:
        pass
    return said.get("out_time_us", 0), said.get("total_size", 0)


def _as_int(value: str) -> int:
    """A numeric read: a field it cannot parse is 0."""
    try:
        return int(float(value))
    except ValueError:
        return 0


# --- the bitrate test (-t) ----------------------------------------------------
# The MODEL - what a video stream needs to look adequate, and what a measured
# bitrate says about it - is medialib/lib/videobitrate.py. What is here is the
# DECISION this run takes with the model's answers, which depends on the run's own
# state: the codec its profile encodes to, whether it synthesises grain, whether it
# encodes on NVENC, how far -m lowers the frame, and how much -t insists on saving.
#
# Three questions, and a file has to get past all of them: is the source at least
# adequate for what it is (a starved one cannot be improved by encoding it again,
# only degraded a generation further); what would this run's output need to be
# adequate in turn; and does that still fit in the source's bitrate less the saving.
#
# The audio is deliberately no part of it: it is re-encoded on its own terms and is
# a rounding error against a film's video bitrate.

def conversion_worthwhile(relative: str, width, height, enc_width, enc_height,
                          grain, settings, log=log) -> bool:
    """``conversionWorthwhile``: the -t decision for ONE file.

    Each answer is reported, so a skipped file says what it was measured at and
    what it was measured against. A source whose bitrate or size could not be read
    is CONVERTED, with a warning: the test exists to avoid pointless work, and
    refusing a file over a missing measurement would lose a conversion that may
    well be worth doing.
    """
    from medialib.lib import formatting
    stats = videobitrate.video_bitrate_stats(
        os.path.join(settings.input_dir, relative)).split()
    codec, fps, kbps, origin = (stats + ["", "", "", ""])[:4]

    if not kbps or not width or not height:
        log("Bitrate test: could not measure the source video bitrate, "
            "converting anyway: %s" % relative)
        return True

    in_tier = resolutions.tier_of(width, height)
    in_adequate = videobitrate.adequate_video_bitrate(
        codec, width, height, fps, grain, "0", "0")
    verdict = videobitrate.bitrate_verdict(kbps, in_adequate)
    if verdict == "unknown":
        log("Bitrate test: could not judge the source (%s %s at %s kbit/s), "
            "converting anyway: %s"
            % (codec or "unknown codec", in_tier, kbps, relative))
        return True
    if verdict == "starved":
        log("Bitrate test: %s %s at %s kbit/s (%s) is already starved - about "
            "%s kbit/s would be adequate, so re-encoding can only make it "
            "worse. Skipping: %s"
            % (codec or "unknown codec", in_tier, kbps, origin, in_adequate,
               relative))
        return False

    # The output side: the profile's codec at the size this file is ENCODED at
    # (which -m may have lowered), at the same frame rate, with grain synthesised
    # whenever this run synthesises any.
    out_codec = codecs.encoder_codec(settings.encoder)
    out_synth = ("1" if int(settings.grain_level or 0) > 0
                 else "0")
    out_tier = resolutions.tier_of(enc_width, enc_height)
    out_adequate = videobitrate.adequate_video_bitrate(
        out_codec, enc_width, enc_height, fps, grain, out_synth,
        "1" if settings.hardware_encode else "0")
    if not out_adequate:
        log("Bitrate test: could not judge the output size, converting "
            "anyway: %s" % relative)
        return True

    # What is left of the source's bitrate once the demanded saving is taken off
    # it: the budget the output encode has to be adequate within.
    budget = "%.0f" % (formatting.awk_number(kbps)
                       * (100 - int(settings.required_saving)) / 100)
    if formatting.awk_number(out_adequate) > formatting.awk_number(budget):
        log("Bitrate test: %s %s at %s kbit/s (%s) is %s for what it is, but "
            "%s %s needs about %s kbit/s and only %s would be left after "
            "saving %s%%. Skipping: %s"
            % (codec or "unknown codec", in_tier, kbps, origin, verdict,
               out_codec or "the output codec", out_tier, out_adequate, budget,
               settings.required_saving, relative))
        return False

    log("Bitrate test: %s %s at %s kbit/s (%s) is %s - adequate is about %s "
        "kbit/s and %s %s needs about %s, so %s%% can be saved and it stays "
        "adequate. Converting: %s"
        % (codec or "unknown codec", in_tier, kbps, origin, verdict,
           in_adequate, out_codec or "the output codec", out_tier, out_adequate,
           settings.required_saving, relative))
    return True


# --- the run's own settings ---------------------------------------------------

class Settings:
    """What this run decided once, at startup, and every file is encoded with.

    The parallel chunk workers build their own argument strings in their own
    processes and have to agree with the rest of the file, so each of these
    travels to them as one object, which is what a worker is handed.
    """

    def __init__(self, **values) -> None:
        self.input_dir = ""
        self.output_dir = ""
        self.cores = 1
        self.video_profile = "av1BluRay"
        # -p auto: a vision model classifies each file from sampled frames and
        # picks av1BluRay or av1Animation on its own copy of Settings.
        self.auto_video_profile = False
        self.audio_profile = "opus"
        self.custom_audio_bitrate = ""
        # -d: the widest layout a track is re-encoded in.
        self.downmix = enums.DEFAULT_AUDIO_DOWNMIX
        self.downmix_given = False
        self.encoder = ""
        self.quality = ""
        self.quality_given = False
        self.max_resolution = ""
        self.crop_wanted = False
        self.fast_decode = ""
        self.grain_option = ""
        self.grain_level = "0"
        # How many levels softer a film is encoded whose noise is mostly left in
        # (finetexture.py).
        self.softer = 0
        # The filter that takes the grain out on the GPU (grainscrub.py):
        # settled at startup for -g scrub on av1Nvenc, and for every software
        # AV1 profile whose card answers for the step.
        self.scrub_binary = ""
        self.grain_probe_wanted = False
        # -g film: what the encode lost is described once for the whole film
        # instead of scene by scene, and the reading that finds where the
        # scenes begin is not done at all.
        self.grain_whole_film = False
        self.required_saving = DEFAULT_BITRATE_SAVING
        self.test_source_bitrate = False
        # -k: the audio left alone, and every track but the video taken from
        # the source by mkvmerge rather than remapped by ffmpeg.
        self.keep_tracks = False
        # -A: chapters worked out by a language model for a video with none.
        self.ai_chapters = False
        # -R: the chapters of a source or a finished output made again.
        self.redo = redo.NOTHING
        self.hardware_encode = False
        self.nvenc_engines = 1
        # >1 when the upfront batch planner decides to encode whole short clips
        # in parallel (no chunking) across this many concurrent workers.
        self.whole_file_parallel = 0
        self.nvenc_tune = NVENC_TUNE_WANTED
        self.nvenc_master_display = False
        self.decode_accel = ""
        # The machine's own decode rung (iGPU, VideoToolbox, software), kept
        # beside decode_accel: the RUN's reads may be promoted onto the NVIDIA
        # card per file, and the encoder's own input stays on this rung
        # whatever the promotion says (encode_decode_args). None until
        # startup settles it (distinguishing an unset Settings from software "").
        self.decode_machine_accel: str | None = None
        # Per file: whether its NVENC encode is decoded on the same card.
        self.nvdec = False
        self.dv_encoder_support = False
        # Whether the chosen ffmpeg's libsvtav1 is SVT-AV1-HDR or
        # SVT-AV1-Essential.
        self.svt_av1_hdr = False
        self.svt_av1_essential = False
        # Why the run's SVT-AV1 build is the one it is: "" when there was no
        # other to choose.
        self.svt_build_note = ""
        # The builds that could have run the profile but were not taken, and
        # where each lives: "" when there were none. Only -v names them.
        self.svt_builds_passed = ""
        # -F: the build kind every file is pinned to ("" for the per-file
        # choice), every build that can run the profile (binary ->
        # SvtBuildFacts, in ladder order), and the binary THIS file's video is
        # encoded with when it is not the run's own ("": "ffmpeg" on PATH).
        self.svt_fork = ""
        self.svt_builds: dict = {}
        self.svt_ffmpeg = ""
        # Per file, not per run: the Dolby Vision decision this file was given,
        # whether its picture is converted to HDR10 (a Dolby Vision only source),
        # the profile 8.1 intermediate prepared for it, if any, and the crop -c
        # measured on it, as ffmpeg's crop filter takes it.
        self.dolby_vision_mode = ""
        self.dolby_vision_to_hdr10 = False
        self.dolby_vision_source = ""
        self.crop = ""
        # -D: what was asked for, and the field order this file is deinterlaced
        # with, "" for one that is not.
        self.deinterlace_wanted = ""
        self.deinterlace = ""
        # -u: the tier to enlarge to and the upscaler proven to work, for the
        # run; and per file, the "WxH" this one is enlarged to ("" for a file
        # that is not), the engine for its frame size, its bestsource index, the
        # "left,right,top,bottom" crop the upscaler cuts, the matrix and range it
        # is decoded with, and the "num/den" rate its frames are read at.
        self.upscale_resolution = ""
        self.upscale_stack: upscale.Stack | None = None
        self.upscale_script = ""
        self.upscale_size = ""
        self.upscale_engine = ""
        self.upscale_index = ""
        self.upscale_crop = "0,0,0,0"
        self.upscale_matrix = ""
        self.upscale_range = "limited"
        self.upscale_fps = ""
        # When the video shows its first frame, or None when that was not read.
        self.first_frame: float | None = None
        # The same of each chunk, None where it is not known.
        self.chunk_starts: list[float | None] = []
        self.__dict__.update(values)


# --- the live status row ------------------------------------------------------

def video_status_text(directory: str, total_seconds, label: str, start: int,
                      paused_at_start: int = 0, cols: int = 80,
                      margin: int = 1, paused: bool = False,
                      paused_now: int = 0, now: int = 0,
                      position: str = "") -> str:
    """``videoStatusText``: ONE line for a file's video pass, in place of ffmpeg's
    per-process banners - one set per parallel chunk.

    It reports how far through the file is, the wall-clock spent and left, the
    size the video stream is heading for - the bytes written so far scaled up to
    the whole duration, so audio, subtitles and muxing are not in it - with the
    bitrate that size works out to, and the two figures that say how FAST it is
    going: frames per second, and the real-time speed-up. They are aggregates
    across the parallel chunks, which is what makes them comparable between a
    chunked and an unchunked file.

    A PAUSED file keeps the very same row with the clock standing still: the
    seconds a run spends paused are subtracted, so everything the row says goes on
    describing how fast this file is being ENCODED rather than how long somebody
    left it stopped.

    <position>, the file's "[3/12] " place in the run, is kept whole.

    The file NAME is what gives way when the row does not fit: the numbers are the
    point of it, so they are measured first and the name gets the columns left.
    Once the name is down to its floor, the size figure goes next - an 80-column
    terminal has no room for it.
    """
    from medialib.lib import formatting, statusline
    # The two spellings are the same WIDTH, so pausing does not shift the rest of
    # the row sideways.
    prefix = ("  paused   " if paused else "  encoding ") + position
    minimum_label = 12

    frames, micros, written = sum_encode_progress(directory)
    kept, kept_bytes = _kept_progress(directory)
    elapsed = max(0, now - start - max(0, paused_now - paused_at_start))
    total = formatting.awk_number(total_seconds)

    percent, new = (0.0 if total <= 0 else min(done / (total * 1000000) * 100, 100)
                    for done in (micros + kept, micros))
    if new > 0.5:
        eta = formatting.fmt_clock("%d" % (elapsed * (100 - percent) / new))
    else:
        eta = "--:--"
    # Withheld for as long as the ETA is, and as rough as it is early on: the
    # opening of a film - titles, black - is cheaper than what follows. The
    # bitrate is the same projection said another way: those bytes over the
    # seconds they stand for.
    if new > 0.5 and written > 0:
        size = "size ~%s  %.1f Mbps" % (
            formatting.fmt_bytes((written + kept_bytes) * total * 1000000 /
                                 (micros + kept)),
            # Bytes x 8 over microseconds IS megabits per second: the two
            # 10^6 factors cancel.
            (written + kept_bytes) * 8 / (micros + kept))
    else:
        size = "size --"
    fps = 0.0 if elapsed <= 0 else frames / elapsed
    speed = formatting.fmt_ratio(
        "%.6f" % (micros / 1000000 / elapsed) if elapsed > 0 else "0")

    sized = (": %.1f%%  elapsed %s  ETA %s  %s  %.1f fps  %sx realtime"
             % (percent, formatting.fmt_clock(elapsed), eta, size, fps,
                speed))
    fields = (": %.1f%%  elapsed %s  ETA %s  %.1f fps  %sx realtime"
              % (percent, formatting.fmt_clock(elapsed), eta, fps, speed))
    if cols - margin - len(prefix) - len(sized) >= minimum_label:
        fields = sized
    # What is left of the row once the prefix, the reserved end column and the
    # fields have had theirs. The prefix is MEASURED rather than counted: written
    # out as a literal and as its own width, the two would drift apart the first
    # time it was reworded.
    budget = max(minimum_label, cols - margin - len(prefix) - len(fields))
    return prefix + statusline.shorten_path(str(budget), label) + fields


def audio_track_args(channels: str, settings, layout: str = "") -> tuple:
    """What ONE audio track is encoded with: (extra arguments, bitrate).

    :func:`channellayout.opus_within` settles the channels the encode carries
    under the run's -d, and the track is priced at the count it comes out at.
    <layout> is the track's own, and matters only where more than two channels
    are kept. A count that could not be read is left as it is rather than
    guessed at, and falls back to the stereo bitrate the way the lookup already
    does.
    """
    audio_args = profile_args(audio_profiles(), settings.audio_profile)
    if channels.isdigit() and int(channels) > 0:
        held = channellayout.opus_within(
            int(channels), layout, enums.AUDIO_DOWNMIXES[settings.downmix])
        audio_args = " ".join([*held.args, audio_args])
        channels = str(held.channels)
    if settings.custom_audio_bitrate:
        return audio_args, settings.custom_audio_bitrate
    bitrate = (bitrates.audio_bitrate(channels, "normal")
               or bitrates.audio_bitrate("2", "normal")
               or DEFAULT_AUDIO_BITRATE)
    return audio_args, bitrate
