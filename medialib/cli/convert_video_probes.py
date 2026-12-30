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

# The flags that put decoding on the NVIDIA card's own units.
NVDEC_DECODE = "-hwaccel cuda"


def decode_ladder(path: str, below: str = "") -> str:
    """The decode flags for reading THIS file's pictures: the top of the
    machine's ladder is the NVIDIA card's decode units, asked of the card for
    this very file - which codecs, bit depths and sizes it takes differ by
    generation - and ``below`` is the rung beneath it, whatever the caller
    settled on for the machine (the iGPU's VAAPI, macOS VideoToolbox) or ""
    for the CPU.

    Preference only: wherever a read on the chosen decoder comes up short,
    the callers that measure things read them again without any hardware
    flags at all - the CPU's decoder being the one rung that cannot fail to
    answer - so a file the card cannot take costs time at worst, never
    correctness."""
    from medialib.lib import gpu
    if gpu.card_mib() is not None and nvdec_decodes(path):
        return NVDEC_DECODE
    return below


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


_SVT_AV1_BANNER = re.compile(
    rb"SVT \[version\]:\s*\S+ Encoder Lib v(\d+)\.(\d+)\.(\d+)")


def svt_av1_release(binary: str) -> tuple:
    """The SVT-AV1 release that build's libsvtav1 is built on, as ``(major,
    minor, patch)``, or ``()`` when it does not say - no libsvtav1, or a library
    too old to log its banner.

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
    return tuple(int(part) for part in found.groups()) if found else ()


class SvtBuildFacts(NamedTuple):
    """What a candidate ffmpeg's libsvtav1 build is."""
    kind: str       # "hdr", "essential", or "mainline"
    release: tuple  # (major, minor, patch) or ()


# How the kinds rank for an HDR source and for an SDR one: the fork made for it
# first, and the one made for the other last.
_HDR_TIER = {"hdr": 2, "mainline": 1, "essential": 0}
_SDR_TIER = {"essential": 2, "mainline": 1, "hdr": 0}
_KIND_LABEL = {"hdr": "SVT-AV1-HDR", "essential": "SVT-AV1-Essential",
               "mainline": "mainline"}

# The values -F (--svt-fork) takes, as the build kinds they pin.
SVT_FORKS = ("hdr", "essential", "mainline")

# The transfers an HDR picture is stored with: PQ and HLG.
_HDR_TRANSFERS = ("smpte2084", "arib-std-b67")


def is_hdr(source: str) -> bool:
    """Whether the picture of ``source`` is encoded as HDR."""
    return videosource.encoded_transfer(source) in _HDR_TRANSFERS


def svt_build_key(facts: SvtBuildFacts, hdr: bool) -> tuple:
    """How good a build is for an HDR or an SDR source: higher is better. The
    release only decides between builds of one kind."""
    return ((_HDR_TIER if hdr else _SDR_TIER)[facts.kind], facts.release)


def svt_build_for_file(builds: dict, hdr: bool, fork_wanted: str = "") -> str:
    """The build among ``builds`` (binary -> :class:`SvtBuildFacts`, in ladder
    order) that is best for an HDR or an SDR source, a tie going to the earlier
    rung; only builds of the kind ``fork_wanted`` names when it names one. ""
    when none qualifies."""
    best, best_key = "", None
    for binary, facts in builds.items():
        if fork_wanted and facts.kind != fork_wanted:
            continue
        key = svt_build_key(facts, hdr)
        if best_key is None or key > best_key:
            best, best_key = binary, key
    return best


class SvtBuildRank:
    """The rank convert-video's ffmpeg ladder orders SVT-AV1 builds by: that of
    :func:`svt_build_key`, for a run with HDR sources or for one without.

    With ``fork_wanted`` (-F), a build of any other kind is not preferred at
    all. Each build's answers are kept, for the startup summary, for the
    per-file choice, and so the build that wins is not asked again.
    """

    def __init__(self, hdr: bool, fork_wanted: str = "") -> None:
        self.hdr = hdr
        self.fork_wanted = fork_wanted
        self.seen: dict[str, SvtBuildFacts] = {}

    def facts(self, binary: str) -> SvtBuildFacts:
        """``SvtBuildFacts(kind, release)`` for that build."""
        if binary not in self.seen:
            release = svt_av1_release(binary)
            if svt_av1_hdr_works(binary):
                kind = "hdr"
            elif svt_av1_essential_works(binary):
                kind = "essential"
            else:
                kind = "mainline"
            self.seen[binary] = SvtBuildFacts(kind, release)
        return self.seen[binary]

    def __call__(self, binary: str) -> "tuple | bool":
        f = self.facts(binary)
        if self.fork_wanted and f.kind != self.fork_wanted:
            return False
        return svt_build_key(f, self.hdr)

    def note(self, chosen: str) -> str:
        """Why the chosen build won over the others that can run the profile;
        "" when there are none - nothing was chosen between, and the startup
        summary says so instead. The builds passed over are NOT in it: they
        are what :func:`passed_over` adds under -v, the choice itself being
        said without it."""
        f = self.facts(chosen)
        if self.fork_wanted:
            return ("%s taken because -F %s asks for it"
                    % (_KIND_LABEL[f.kind], self.fork_wanted))
        if not self._others(chosen):
            return ""
        return ("%s %s, the best one here for %s sources"
                % (_KIND_LABEL[f.kind], _release_text(f.release),
                   "HDR" if self.hdr else "SDR"))

    def passed_over(self, chosen: str) -> str:
        """The builds that can run the profile but were not taken, and where
        each lives; "" when there are none."""
        return ", ".join(self._others(chosen))

    def _others(self, chosen: str) -> list:
        return ["%s %s in %s" % (_KIND_LABEL[other.kind],
                                 _release_text(other.release), binary)
                for binary, other in self.seen.items() if binary != chosen]


def _release_text(release: tuple) -> str:
    return ".".join(str(part) for part in release) if release else "of unknown release"


def hdr_source_to_convert(settings) -> bool:
    """Whether any source this run still has to convert is HDR, which is what
    SVT-AV1-HDR is preferred for.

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
        if is_hdr(source):
            return True
    return False


def nvenc_works(encoder: str) -> bool:
    """True when a one-frame test encode succeeds: GPU present, driver up, that
    codec's NVENC block available."""
    return _run_on_card(
        ["ffmpeg", "-hide_banner", "-v", "error", "-f", "lavfi",
         "-i", "color=c=black:s=256x256:r=5:d=1", "-c:v", encoder,
         "-pix_fmt", "p010le", "-f", "null", "-"]).returncode == 0


def nvdec_decodes(path: str) -> bool:
    """True when the NVIDIA card's own decode units (NVDEC) decode this file: which
    codecs, bit depths and sizes they take differs by GPU generation. Asked with the
    frame kept on the card, as ffmpeg otherwise decodes in software without a word.

    One unit is enough for all of a card's encoders: it decodes 2160p several times
    faster than the encoders take it.
    """
    return _run_on_card(
        ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-hwaccel", "cuda",
         "-hwaccel_output_format", "cuda", "-i", path, "-map", "0:v:0",
         "-vf", "scale_cuda=64:64", "-frames:v", "1", "-f", "null", "-"]
    ).returncode == 0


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
