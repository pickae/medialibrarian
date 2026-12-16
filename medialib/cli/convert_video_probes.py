"""What this ffmpeg build and this machine can do, for convert-video.

Does this encoder take that argument, does this GPU open, which render node
is the Intel one: each is answered by running the tool once on nothing and
reading its status, once at startup or per file where the answer depends on
the file.
"""

import os
import re
import shutil
import subprocess
from typing import NamedTuple

from medialib.cli import convert_video as rules
from medialib.cli import convert_video_source as videosource
from medialib.lib import enums

# The sysfs PCI vendor id of the iGPU maker this script decodes with. Matching on
# it is what keeps a mixed Intel-plus-NVIDIA box from mistaking the NVIDIA node for
# the iGPU.
INTEL_PCI_VENDOR = "0x8086"


# What a one-frame NVENC test encode takes of the card, in MiB.
PROBE_MIB = 256


def _run_on_card(argv: list):
    """:func:`_run` in the card's turn for NVENC (:mod:`medialib.lib.gpu`): a
    full card would fail the test and pass for no NVENC at all."""
    from medialib.lib import gpu, modelserver
    from medialib.lib.runlog import log
    try:
        with modelserver.card_turn(gpu.NVENC, PROBE_MIB, log):
            return _run(argv)
    except gpu.TurnAborted:
        return _run(["false"])


def _run(argv: list, capture: bool = False):
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE if capture
                              else subprocess.DEVNULL)
    except OSError:
        class Failed:
            returncode = 127
            stderr = b""
        return Failed()


def _has_tool(name: str) -> bool:
    return shutil.which(name) is not None


def _sources(root: str) -> list:
    found = []
    for parent, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            if enums.lower_extension_of(name) in rules.SOURCE_EXTENSIONS:
                found.append(os.path.relpath(os.path.join(parent, name), root))
    return found


def svt_chatter(line: str) -> bool:
    """True for a line libsvtav1 wrote about itself rather than about a failure -
    its banner, the configuration it resolved and its warnings. Its errors are left
    alone: they are the only thing it says that a caller needs."""
    return line.startswith(("Svt[info]:", "Svt[warn]:"))


# --- what this build and this machine can do ----------------------------------

def _first_stderr_line(stderr: bytes) -> str:
    """The first line of stderr with anything on it, "" when the tool was
    silent - the line a failure is reported by, since a build that refuses
    an encode says so once, and says it there."""
    for line in stderr.decode("utf-8", "replace").splitlines():
        if line.strip():
            return line.strip()
    return ""


def ffmpeg_takes_args(binary: str, args: str) -> tuple:
    """The one-frame encode the build check is made of: ``(true, "")`` when the
    build runs it AND does not report a parameter it had to ignore, and
    ``(false, the complaint)`` otherwise - the encoder's own words for what it
    lacked, so a caller can say why a build was passed over rather than only
    that it was.

    Only one of the two ways a build can be too old is loud. An option ffmpeg
    itself does not know fails the encode; but a key inside -svtav1-params that the
    linked SVT-AV1 does not know is logged as "Error parsing option" and then
    IGNORED. A build that applies half the tuning looks exactly like one that
    applies all of it, which is why this reads the encoder's complaints rather than
    comparing version numbers.

    The frame is 10-bit, in the pixel format :func:`rules.pix_fmt_for` gives the
    real encode, unless ``args`` names one: a build that only takes 10-bit input
    (SVT-AV1-Essential's "-fast" builds) refuses an 8-bit frame outright, which
    would pass it over for a limit no real encode runs into.
    """
    words = args.split()
    if "-pix_fmt" not in words:
        words += ["-pix_fmt", rules.pix_fmt_for(args)]
    done = _run([binary, "-hide_banner", "-nostdin", "-loglevel", "warning",
                 "-f", "lavfi", "-i", "color=c=black:s=256x256:r=5:d=1"]
                + words + ["-frames:v", "1", "-f", "null", "-"],
                capture=True)
    if done.returncode != 0:
        return False, (_first_stderr_line(done.stderr or b"")
                       or "the one-frame encode failed")
    stderr = (done.stderr or b"").lower()
    if b"error parsing option" in stderr:
        for line in (done.stderr or b"").decode("utf-8", "replace").splitlines():
            if "error parsing option" in line.lower():
                return False, line.strip()
    return True, ""


def ffmpeg_takes_profile(binary: str, args: str) -> tuple:
    """Whether that build accepts every argument the selected profile asks for,
    as ``(true, "")`` or ``(false, the complaint)`` - the complaint being the
    encoder's own words for the argument it lacked.

    The tuning info is the one argument allowed to be negotiated rather than
    demanded: a row asks for uhq, and a build that does not know the value refuses
    the encode over it - but the run does not need uhq, it FALLS BACK to hq, so
    judging a build on the un-demoted row rejects it for a reason that never
    applies to the encode it would actually run. A build that passes only after
    that fallback still passes - the demotion is said at the run's own level -
    and comes back without a complaint.
    """
    ok, why = ffmpeg_takes_args(binary, args)
    if ok:
        return True, ""
    wanted = " -tune %s " % rules.NVENC_TUNE_WANTED
    if wanted in " %s " % args:
        ok, why = ffmpeg_takes_args(binary, args.replace(
            wanted, " -tune %s " % rules.NVENC_TUNE_FALLBACK))
        if ok:
            return True, ""
    return False, why


def svt_av1_hdr_works(binary: str) -> bool:
    """True when that build's libsvtav1 is SVT-AV1-HDR: it parses a key only the
    fork has. A build without libsvtav1 at all fails the encode, and a mainline
    one logs the key as unparsed - both answer False."""
    return ffmpeg_takes_args(binary, rules.SVT_AV1_HDR_PROBE)[0]


def svt_av1_essential_works(binary: str) -> bool:
    """True when that build's libsvtav1 is SVT-AV1-Essential: it parses a key
    only the Essential fork has."""
    return ffmpeg_takes_args(binary, rules.SVT_AV1_ESSENTIAL_PROBE)[0]


def svt_av1_auto_grain_works(binary: str) -> bool:
    """True when that build's libsvtav1 supports internal per-scene automatic
    film grain analysis (SVT-AV1-Essential v4.3.1+: film-grain=-1)."""
    return ffmpeg_takes_args(binary, rules.SVT_AV1_AUTO_GRAIN_PROBE)[0]


_SVT_AV1_BANNER = re.compile(
    rb"SVT \[version\]:\s*(\S+) Encoder Lib v(\d+)\.(\d+)\.(\d+)")


def svt_av1_banner(binary: str) -> tuple:
    """The name that build's libsvtav1 gives itself and the SVT-AV1 release it
    is built on, as ``(name, (major, minor, patch))``, or ``("", ())`` when it
    does not say - no libsvtav1, or a library too old to log its banner.

    Read from the banner the library itself logs, since ffmpeg's own version says
    nothing about it. The forks number their releases after the mainline one
    they are based on, so all of them compare; the commits a nightly carries
    past its release are left out, because they are not comparable across
    forks.
    """
    done = _run([binary, "-hide_banner", "-nostdin", "-loglevel", "info",
                 "-f", "lavfi", "-i", "color=c=black:s=256x256:r=5:d=1",
                 "-c:v", "libsvtav1", "-frames:v", "1", "-f", "null", "-"],
                capture=True)
    found = _SVT_AV1_BANNER.search(done.stderr or b"")
    if not found:
        return "", ()
    return (found.group(1).decode("ascii", "replace"),
            tuple(int(part) for part in found.groups()[1:]))


class SvtBuildFacts(NamedTuple):
    """What a candidate ffmpeg's libsvtav1 build is."""
    kind: str       # "tritium", "hdr", "essential", or "mainline"
    release: tuple  # (major, minor, patch) or ()
    auto_grain: bool


# SVT-AV1-Tritium is SVT-AV1-HDR with SVT-AV1-Essential's per-scene film grain
# analysis and scene detection merged in: for what SVT-AV1-HDR is chosen for
# it is SVT-AV1-HDR, and where the grain analysis counts too it outranks both.
_HDR_TIER = {"tritium": 2, "hdr": 2, "essential": 1, "mainline": 0}
_SDR_TIER = {"essential": 3, "tritium": 2, "hdr": 1, "mainline": 0}
_KIND_LABEL = {"tritium": "SVT-AV1-Tritium", "hdr": "SVT-AV1-HDR",
               "essential": "SVT-AV1-Essential", "mainline": "mainline"}
# The kinds that take SVT-AV1-HDR's keys, and so its arguments.
HDR_KINDS = ("tritium", "hdr")

# What a file (or a run) needs of an SVT-AV1 build, which decides how the
# builds are ranked for it:
#   GRAIN_TUNE      av1Grain keeping the source's grain - SVT-AV1-HDR's tune 6
#   PQ              a PQ source whose grain is pinned or off - SVT-AV1-HDR's
#                   PQ tuning
#   PQ_AUTO_GRAIN   a PQ source whose grain is to be estimated - an Essential
#                   build with per-scene film grain analysis, which carries the
#                   PQ curve too, wins over SVT-AV1-HDR's one level per file
#   SDR             the newest major.minor release, the fork breaking a tie
#                   there before a newer patch release does
USE_GRAIN_TUNE = "grain"
USE_PQ = "pq"
USE_PQ_AUTO_GRAIN = "pq_auto_grain"
USE_SDR = ""

# The values -F (--svt-fork) takes, as the build kinds they pin.
SVT_FORKS = ("tritium", "hdr", "essential", "mainline")


def svt_use(grain_tune: bool, pq: bool, grain_estimated: bool) -> str:
    """What a file needs of its SVT-AV1 build, as one of the ``USE_*``."""
    if grain_tune:
        return USE_GRAIN_TUNE
    if pq:
        return USE_PQ_AUTO_GRAIN if grain_estimated else USE_PQ
    return USE_SDR


def svt_build_key(facts: SvtBuildFacts, use: str) -> tuple:
    """How good a build is for ``use``: higher is better.

    Where a use needs what only some forks do, the fork comes first and the
    release only breaks a tie. For SDR the release comes first, but only its
    major.minor: a newer feature release is worth more than a better fork, a
    newer patch release is not, so it breaks a tie between builds of one kind.
    """
    if use in (USE_GRAIN_TUNE, USE_PQ):
        return (_HDR_TIER[facts.kind], facts.release)
    if use == USE_PQ_AUTO_GRAIN:
        # Per-scene grain analysis first, SVT-AV1-HDR's PQ tuning breaking
        # the tie between two builds that both have it.
        tier = ((3 + _HDR_TIER[facts.kind]) if facts.auto_grain
                else _HDR_TIER[facts.kind])
        return (tier, facts.release)
    return (facts.release[:2], _SDR_TIER[facts.kind], facts.release[2:])


def svt_build_for_file(builds: dict, use: str, fork_wanted: str = "") -> str:
    """The build among ``builds`` (binary -> :class:`SvtBuildFacts`, in ladder
    order) that is best for ``use``, a tie going to the earlier rung; only
    builds of the kind ``fork_wanted`` names when it names one. "" when none
    qualifies."""
    best, best_key = "", None
    for binary, facts in builds.items():
        if fork_wanted and facts.kind != fork_wanted:
            continue
        key = svt_build_key(facts, use)
        if best_key is None or key > best_key:
            best, best_key = binary, key
    return best


class SvtBuildRank:
    """The rank convert-video's ffmpeg ladder orders SVT-AV1 builds by.

    When the run uses what SVT-AV1-HDR excels at (PQ HDR sources, or av1Grain's
    film grain tune), SVT-AV1-HDR and SVT-AV1-Tritium rank first,
    SVT-AV1-Essential second (it has the PQ variance-boost curve too, but not
    tune 6), and mainline third, with release breaking ties - except that on a
    PQ source whose grain is to be estimated, per-scene automatic film grain
    analysis ranks first: SVT-AV1-Tritium, which has it on top of
    SVT-AV1-HDR's tuning, then an SVT-AV1-Essential build with it. Otherwise
    (SDR), the newer major.minor release wins; on the same one
    SVT-AV1-Essential ranks first (auto-FGS and SDR perceptual defaults), then
    SVT-AV1-Tritium, SVT-AV1-HDR and mainline, and only then the newer patch
    release. With ``fork_wanted`` (-F), a build of any other kind is not
    preferred at all. Each build's answers are kept, for the startup summary,
    for the per-file choice, and so the build that wins is not asked again.
    """

    def __init__(self, fork_use: str, use: str | None = None,
                 fork_wanted: str = "") -> None:
        # What the run would use SVT-AV1-HDR for, "" when nothing.
        self.fork_use = fork_use
        self.use = (USE_PQ if fork_use else USE_SDR) if use is None else use
        self.fork_wanted = fork_wanted
        self.seen: dict[str, SvtBuildFacts] = {}

    def facts(self, binary: str) -> SvtBuildFacts:
        """``SvtBuildFacts(kind, release, auto_grain)`` for that build."""
        if binary not in self.seen:
            name, release = svt_av1_banner(binary)
            if svt_av1_hdr_works(binary):
                # Tritium takes every SVT-AV1-HDR key; only its banner tells
                # the two apart.
                kind = "tritium" if name == "SVT-AV1-Tritium" else "hdr"
            elif svt_av1_essential_works(binary):
                kind = "essential"
            else:
                kind = "mainline"
            # Asked of every kind, not only Essential: a fork of SVT-AV1-HDR
            # that also took Essential's per-scene film grain analysis is
            # what a PQ source with estimated grain wants most.
            auto_grain = svt_av1_auto_grain_works(binary)
            self.seen[binary] = SvtBuildFacts(kind, release, auto_grain)
        return self.seen[binary]

    def __call__(self, binary: str) -> "tuple | bool":
        f = self.facts(binary)
        if self.fork_wanted and f.kind != self.fork_wanted:
            return False
        return svt_build_key(f, self.use)

    def note(self, chosen: str) -> str:
        """Why the chosen build won over another that was able to run the
        profile too, when that is not obvious; "" otherwise."""
        f = self.facts(chosen)
        if self.fork_wanted:
            return ("%s taken because -F %s asks for it"
                    % (_KIND_LABEL[f.kind], self.fork_wanted))
        others = [(b, other) for b, other in self.seen.items() if b != chosen]
        hdrs = [(b, other) for b, other in others if other.kind in HDR_KINDS]
        if self.use == USE_PQ_AUTO_GRAIN and f.kind in HDR_KINDS \
                and f.auto_grain:
            rivals = [(b, other) for b, other in others
                      if other.kind != f.kind]
            if not rivals:
                return ""
            return ("chosen over %s for PQ sources: their grain is estimated, "
                    "and this build has both SVT-AV1-HDR's PQ tuning and "
                    "per-scene film grain analysis"
                    % ", ".join("%s (%s)" % (_KIND_LABEL[other.kind], b)
                                for b, other in rivals))
        if self.use == USE_PQ_AUTO_GRAIN and f.kind == "essential" \
                and f.auto_grain and hdrs \
                and not any(other.auto_grain for _b, other in hdrs):
            other_bin, other = max(hdrs, key=lambda pair: pair[1].release)
            return ("passed over (%s, SVT-AV1 %s) for PQ sources: their grain "
                    "is estimated, and SVT-AV1-Essential's per-scene film "
                    "grain analysis does that better than one level per file, "
                    "with the same PQ variance-boost curve"
                    % (other_bin, _release_text(other.release)))
        if self.use == USE_SDR:
            # A build of another kind with a newer patch release lost on the
            # fork, which the reader would otherwise take for a mistake.
            newer = [(b, other) for b, other in others
                     if other.release > f.release]
            if newer:
                other_bin, other = max(newer,
                                       key=lambda pair: pair[1].release)
                return ("chosen over the newer %s SVT-AV1 %s in %s: a newer "
                        "patch release does not outrank %s on the same "
                        "SVT-AV1 %s, only a newer major or minor one does"
                        % (_KIND_LABEL[other.kind],
                           _release_text(other.release), other_bin,
                           _KIND_LABEL[f.kind],
                           _release_text(f.release[:2])))
        elif f.kind in HDR_KINDS:
            newer = [(b, other) for b, other in others
                     if other.kind not in HDR_KINDS
                     and other.release > f.release]
            if not newer:
                return ""
            other_bin, other = max(
                newer,
                key=lambda pair: (pair[1].release, _SDR_TIER[pair[1].kind]))
            return ("chosen over the newer %s SVT-AV1 %s in %s, "
                    "because this run uses %s"
                    % (_KIND_LABEL[other.kind], _release_text(other.release),
                       other_bin, self.fork_use))
        if not hdrs:
            return ""
        other_bin, other = max(hdrs, key=lambda pair: pair[1].release)
        if f.release[:2] > other.release[:2]:
            return ("passed over (%s, SVT-AV1 %s): this run uses neither its "
                    "PQ curve (no PQ source left to convert) nor av1Grain's "
                    "film grain tune, and this build's SVT-AV1 %s is newer"
                    % (other_bin, _release_text(other.release),
                       _release_text(f.release)))
        return ("passed over (%s, SVT-AV1 %s): this run uses neither its PQ "
                "curve (no PQ source left to convert) nor av1Grain's film "
                "grain tune, and %s is preferred for SDR"
                % (other_bin, _release_text(other.release),
                   _KIND_LABEL[f.kind]))


def _release_text(release: tuple) -> str:
    return ".".join(str(part) for part in release) if release else "of unknown release"


def pq_source_to_convert(settings) -> bool:
    """Whether any source this run still has to convert is PQ HDR - the one kind
    of file SVT-AV1-HDR encodes differently by itself.

    A source whose output already exists is passed over: it is usually finished,
    and a finished HDR file in the folder must not hold every new SDR one to the
    fork. Without an ffprobe on PATH to ask, the answer is yes.
    """
    if not _has_tool("ffprobe"):
        return True
    for relative in _sources(settings.input_dir):
        output = rules.output_path_of(relative, settings.input_dir,
                                      settings.output_dir)
        if os.path.isfile(output):
            continue
        source = os.path.join(settings.input_dir, relative)
        if videosource.video_color_space(source)[2] == "smpte2084":
            return True
    return False


def nvenc_works(encoder: str) -> bool:
    """True when a one-frame test encode succeeds: GPU present, driver up, that
    codec's NVENC block available."""
    return _run_on_card(
        ["ffmpeg", "-hide_banner", "-v", "error", "-f", "lavfi",
         "-i", "color=c=black:s=256x256:r=5:d=1", "-c:v", encoder,
         "-pix_fmt", "p010le", "-f", "null", "-"]).returncode == 0


def nvenc_tune_works(encoder: str, tune: str) -> bool:
    """True when that encoder will really accept that tuning info.

    Asked by encoding a frame rather than by reading the option's documented
    range, because the answer depends on the SDK the build was compiled against,
    the driver and the GPU generation at once - and only an actual encode has all
    three in play.
    """
    return _run_on_card(
        ["ffmpeg", "-hide_banner", "-v", "error", "-f", "lavfi",
         "-i", "color=c=black:s=256x256:r=5:d=1", "-c:v", encoder,
         "-pix_fmt", "p010le", "-preset", "p7", "-tune", tune,
         "-f", "null", "-"]).returncode == 0


def vaapi_works(node: str) -> bool:
    """True when a VA display can actually be opened on that node - the true gate
    for using it as a decode device.

    A functional probe rather than a guess from sysfs, so it reports what the
    machine can do right now. Only the DEVICE is exercised, not a particular
    filter, to avoid rejecting a working iGPU over an unrelated missing one.
    """
    return _run(["ffmpeg", "-hide_banner", "-v", "error", "-init_hw_device",
                 "vaapi=va:" + node, "-f", "lavfi",
                 "-i", "color=c=black:s=64x64:r=1:d=0.1", "-f", "null",
                 "-"]).returncode == 0


def videotoolbox_works() -> bool:
    """True when a VideoToolbox device can be opened - the macOS answer to the
    question :func:`vaapi_works` asks on Linux.

    Every Mac has the hardware, Intel and Apple Silicon alike, so what this is
    really testing is whether the ffmpeg on PATH was built with it: a
    Homebrew build is, and a static build fetched from elsewhere may not be.
    The probe is the same shape as the VAAPI one - open the device, decode
    nothing - so it rejects a build that cannot use the hardware without
    rejecting one that merely lacks some unrelated filter.
    """
    return _run(["ffmpeg", "-hide_banner", "-v", "error", "-init_hw_device",
                 "videotoolbox=vt", "-f", "lavfi",
                 "-i", "color=c=black:s=64x64:r=1:d=0.1", "-f", "null",
                 "-"]).returncode == 0


def intel_render_node() -> str:
    """The Intel render node to decode on, or "".

    The sysfs PCI vendor id is preferred. When the vendor files are absent (some
    virtualised hosts) it falls back to the first node a VA display can be opened
    on.
    """
    try:
        nodes = sorted(name for name in os.listdir("/dev/dri")
                       if name.startswith("renderD"))
    except OSError:
        return ""

    def vendor_of(name):
        try:
            with open("/sys/class/drm/%s/device/vendor" % name) as handle:
                return handle.read().strip()
        except OSError:
            return ""

    return pick_render_node(nodes, vendor_of, vaapi_works)


def pick_render_node(nodes: list, vendor_of, works) -> str:
    """The node out of <nodes> (``renderD*`` names, in order) to decode on, or "".

    An Intel node a VA display opens on comes first. Only then a node with no
    vendor to read, the first one that opens; a node whose vendor is known and is
    not Intel is never taken, whatever VA-API driver may open on it.
    """
    for name in nodes:
        node = "/dev/dri/" + name
        if vendor_of(name) == INTEL_PCI_VENDOR and works(node):
            return node
    for name in nodes:
        node = "/dev/dri/" + name
        if vendor_of(name):
            continue
        if works(node):
            return node
    return ""


def encoder_takes_master_display(encoder: str) -> bool:
    """Whether this nvenc build has the HDR static-metadata options; an older one
    keeps colour signalling only."""
    try:
        done = subprocess.run(["ffmpeg", "-hide_banner", "-h",
                               "encoder=" + encoder],
                              stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return b"-master_display" in done.stdout


def encoder_takes_dolby_vision(encoder: str) -> bool:
    """Whether the SELECTED encoder can accept a source's RPU and write it back.

    Asked of the encoder rather than assumed from an ffmpeg version: only one that
    exposes the option can do it (libx265 and libsvtav1 do; the NVENC encoders have
    no RPU support at all), and an ffmpeg too old to offer it then simply behaves
    as it did before rather than erroring on an unknown argument.
    """
    try:
        done = subprocess.run(["ffmpeg", "-hide_banner", "-h",
                               "encoder=" + encoder],
                              stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return b"-dolbyvision" in done.stdout
