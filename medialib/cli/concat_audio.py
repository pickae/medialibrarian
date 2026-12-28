"""concat-audio: one audiobook file per input sub-folder, with chapters and a cover.

A sub-folder's tracks are gathered recursively and joined into one file, and the
result gets the two things a book needs: chapter marks, and a cover image. Which
of the formats a sub-folder holds decides how the join is done, and a folder
holding two of them is refused rather than mangled - mp3, opus, aac, m4a and
flac streams cannot be concatenated with each other. So is one whose files
differ in channel layout or sample rate.

The chapters come from a cue sheet when the folder holds one audio file and a cue
that describes it, and from the individual files otherwise - one chapter per
file, or the file's own chapters where it carries them. The cover comes from
an image in the folder, else a booklet PDF's first page, else the artwork embedded
in the audio, else a catalogue search online, else a language model that
searches the web for it; a cover found online is kept in the folder too.

The concatenation runs several sub-folders at once, and each book is built
whole in RAM - the join, the chapters and the cover - so the output disk sees
nothing until the book is finished. Finished books are then written out one at
a time: a disk handed several large writes at once only seeks between them.
How many build at once depends on where the input is read from: an input in RAM
costs no drive anything, so every thread takes one; an input on disk is read by
two, which a mechanical drive still streams rather than seeks.
"""

import os
import re
import shutil
import sys
import tempfile

from medialib import commands
from medialib.cli import concat_audio_chapters
from medialib.launch import launch
from medialib.lib import (
    aibooktags,
    aicontents,
    aicover,
    audiostitch,
    bookformat,
    chapterimprove,
    chapterphases,
    chapters,
    cleannamescollectively,
    cleannamesindividually,
    clioptions,
    console,
    cuechapters,
    durationcheck,
    enums,
    ffmpegselect,
    formatting,
    imagesizes,
    instructions,
    llmclient,
    llmroster,
    mobilenames,
    modelmeter,
    onlinecover,
    ramscratch,
    redo,
    runcontext,
    runlog,
    safety,
    thumbnails,
    toolcapture,
    tooldeps,
    workerpool,
)
from medialib.lib.runlog import log
from medialib.lib.versionsort import version_key

USAGE_HEAD = """Usage:
    {program} [options] <inputDir> <outputDir>

    Options
    -------"""

# The spec is DATA, and the page it renders is compared byte for byte against the
# recorded contract under tests/data/cliContract.
OPT_COLUMN = 12

REDO_PARTS = (redo.OUTPUT,)

# When the run started that this one joins a folder of books for, in
# nanoseconds.
SINCE_VARIABLE = "BOOKS_JOINED_SINCE"

OPT_SPEC = """
p |  | opt-in input pretreatment (in-place): renames folders/files in
            <inputDir> before concatenation.
u |  | uniform: even out a subfolder whose files differ in channel
            layout or sample rate, to the most channels and the
            highest rate among them, instead of refusing it. Opus is
            widened without encoding it again; of MP3 and M4A only the
            files that differ are encoded.
k |  | keep the output names as they are; by default they are made
            safe for Android and iOS (no : ? * " < > | and the like).
O | <phases> | with -A: join nothing, and only work on the chapters of
            books that are joined already, comma-separated:
            add-chapters gives chapters to those that have none,
            from a transcript; improve-chapters makes the titles of
            those that have some better. <inputDir> is left as it is:
            a book whose chapters change is copied into <outputDir>
            with the new ones.
P | <text> | With -A: your own instructions for the chapter titles, e.g.
            "leave out the subtitles", for the tags looked up for the
            joined file, e.g. "the year of the first edition", and for
            which cover is preferred where one is looked for. Which
            file starts a chapter stays as it is, and so does a tag
            that is already filled. Where a book's files only number
            its chapters, only an answer with one title for every
            chapter is taken.
h |  | print this help page.
{redo}
""".format(redo=redo.option(REDO_PARTS).replace(" " * 20, " " * 12))

USAGE_TAIL = """
    
    Default behavior
    ----------------
    requires per desired output file one subfolder in input
    each subfolder respectively needs to have only one of mp3, opus, aac,
    m4a (incl. xHE-AAC) or flac audio
    and its files need to have the same channel layout and sample rate;
    one that mixes them is left out and the run ends with an error,
    unless -u evens it out
    those can be in various recursive folders
    the naming of those files and subfolders should reflect the desired order

    Chapters
    --------
    priority: retrieve chapters from a cue file
      * one cue sheet in the folder (recursively): always used
      * several: prefer the cue next to the audio file sharing its name,
        else fall back to the largest cue sheet
    fallback: concat files and build chapters from individual files - a
              file's own chapters kept, shifted to where it starts

    Thumbnail
    ---------
    embed cover from image file(s) in input folder
    fallback: extract from pdf documents instead
    fallback: extract from audio files themselves
    fallback: look online, by what the book probably is - a podcast, an
              audiobook - and only for an answer with the same title
    fallback: ask a language model that can search the web for it
              (Claude, or one behind a harness); one that sees pictures
              is shown what it found, and picks - see docs/models.md
    a cover found online is also kept in the input folder as cover.<ext>

    Dependencies
    ------------
    ffmpeg, imagemagick, wc, mutagen. Optional: mkvtoolnix (takes an Opus
    source's cover out; without it ffmpeg does),
    pdftoppm (renders a booklet PDF's first page as the cover; without it the
    embedded cover art is used instead), flock (numbers the progress lines)"""

OPT_VARS = "p:pretreat u:uniform k:keepNames O:onlyPhases P:instructions R:redo"
OPT_LONG = "p:pretreat u:uniform k:keep-names O:only P:prompt R:redo h:help"

IMAGE_SIZE_LIMIT = 700000
DPI = 300
JPG_QUALITY_LEVEL = 80

# The tier the embedded thumbnail is scaled down to. Above the table's default on
# purpose: this cover is the only picture an audiobook has, and a player showing
# it full-screen on a tablet is the case that decides the size.
THUMBNAIL_RESOLUTION_TIER = "quadHD"

# How many books build at once when the input is on a disk rather than in RAM.
# Two, not one: while one book is read the other is probed, given its cover or
# written out. Not more, because whether the disk is mechanical cannot be told
# reliably, and a mechanical one read by several at once spends its time seeking.
JOBS_FROM_DISK = 2

# How much bigger than its sources a book is reckoned when RAM is reserved for
# it: the cover it gains, and a FLAC re-encode that can come out a little larger.
BOOK_SIZE_MARGIN = 1.1

# The uses of a model a book may make, whose servers the run holds for its
# workers.
_LLM_TASKS = (llmroster.AUDIO_CONTENT, llmroster.CONTENTS_SEARCH,
              llmroster.CHAPTER_TITLES,
              llmroster.COVER_SEARCH, llmroster.COVER_LOOK,
              llmroster.BOOK_TAGS, llmroster.MUSIC_SEARCH)
BOOK_SIZE_SLACK = 64 * 1024 * 1024

# The longest extension a joined book is given (".flac"), kept free when its
# name is shortened to fit a phone's limit.
_EXTENSION_BYTES = 5

# The join, per format: which extension the sources have, which container comes
# out, and how the two are joined. mp3 and opus are already container-framed, so
# their streams are copied verbatim and the total duration comes out right. FLAC
# is different: copying its frames leaves the FIRST file's STREAMINFO in place,
# so the result reports only the first segment's length and players hide every
# chapter past it. Re-encoding recomputes the header, and FLAC being lossless
# that costs CPU rather than quality.
#
# m4a is MP4-framed AAC, so it demuxes like mp3 and opus rather than taking the
# raw path .aac needs - but with only its audio mapped: these files usually carry
# their cover as a second (mjpeg) stream, and the m4b muxer refuses to write one.
# The profile inside is not this script's business; xHE-AAC copies through the
# same way AAC-LC does, which matters because it cannot go any other way - ADTS
# has no spelling for it, so converting an xHE-AAC .m4a to .aac fails outright.
FORMATS = {
    "mp3": ("mp3", "mp3", "demuxer", "copy"),
    "opus": ("opus", "opus", "demuxer", "copy"),
    "flac": ("flac", "flac", "demuxer", "flac"),
    # To FLAC: a WAV holds neither chapters nor a cover, and no more than 4 GB.
    "wav": ("wav", "flac", "demuxer", "flac"),
    "aac": ("aac", "m4b", "rawRemux", "copy"),
    "m4a": ("m4a", "m4b", "mp4Demuxer", "copy"),
}

# What a book that -u evened out is written as, by its codec: its own format,
# or another where its own cannot be encoded.
_EVENED = {"mp3": ("mp3", "MP3"), "opus": ("opus", "Opus"),
           "flac": ("flac", "FLAC")}

# The order the formats are counted in, which decides the label a single-format
# folder is announced with - and the order the per-format counts are listed in
# when a folder holding more than one of them is refused.
FORMAT_ORDER = (("mp3", "MP3"), ("opus", "Opus"), ("aac", "AAC"),
                ("m4a", "M4A"), ("flac", "FLAC"), ("wav", "WAV"))


def _mixed_formats_note(scan: "Scan") -> str:
    """Why a folder holding two of the formats makes no book, with the tally
    that says which two - built from FORMAT_ORDER so a format added to the table
    appears here without anyone remembering to add it."""
    counts = " ".join("%s:%d" % (fmt, scan.counts[fmt])
                      for fmt, _label in FORMAT_ORDER)
    return ("mixed audio formats (%s) cannot be joined. convert-and-concat "
            "(without -c) converts them to one." % counts)


def _differing_note(shapes: dict) -> str:
    """Why files of one format still cannot follow each other in one track: a
    player reopens its output at every change, or plays the rest wrongly."""
    way = ("convert-and-concat (without -c) makes them alike"
           if "format" in bookformat.differences(shapes)
           else "-u evens them out")
    return ("its files differ, so that they cannot be joined - %s. %s."
            % (bookformat.account(shapes), way))


def _already_present_note() -> str:
    return "Already in the output, from an earlier run: skipping"


def _nothing_found_note() -> str:
    """Why a folder with nothing joinable in it is passed over. It names the
    extensions rather than only saying "nothing", because the usual cause is
    audio in a format this table has no row for."""
    return ("Nothing to concatenate: no %s files found"
            % enums.extension_list([fmt for fmt, _label in FORMAT_ORDER]))


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        column=OPT_COLUMN,
        tail=USAGE_TAIL,
    ))


def _run(argv):
    """One join's ffmpeg, its output kept rather than shown: a book whose join
    failed has it replayed by :meth:`Run._build`, and one that worked says
    nothing."""
    return toolcapture.run(argv, tool="ffmpeg", report=False)


def select_cue_sheet(cues: list, audio: str) -> tuple:
    """Which cue sheet a folder's chapters are read from, and why.

    1. exactly one anywhere in the tree: always that one;
    2. several: the one beside the audio file and sharing its stem;
    3. several and none matches: the largest, as the fullest chapter source.

    The why is the doc page's words for the rung the folder fell into, so the
    run can say the choice on the figure it was taken on.
    """
    cues = [cue for cue in cues if cue]
    if len(cues) <= 1:
        return (cues[0], "the only cue sheet in the input") if cues \
            else ("", "")

    audio_dir = os.path.dirname(audio)
    audio_stem = os.path.splitext(os.path.basename(audio))[0]
    for cue in cues:
        if (os.path.dirname(cue) == audio_dir
                and os.path.splitext(os.path.basename(cue))[0] == audio_stem):
            return cue, "beside the audio, sharing its name"

    # -1 is the "nothing seen yet" mark: a cue file can be 0 bytes, so 0 would
    # not tell the two apart.
    best, best_size = "", -1
    for cue in cues:
        try:
            size = os.path.getsize(cue)
        except OSError:
            size = 0
        if size > best_size:
            best, best_size = cue, size
    return best, "the largest of the %d in the input" % len(cues)


class Scan:
    """What one sub-folder holds, from ONE directory walk instead of four.

    The case sensitivity differs per extension and is deliberate: the audio
    extensions match exactly, while a cue matches either case.
    """

    def __init__(self, root: str) -> None:
        self.counts = {fmt: 0 for fmt, _label in FORMAT_ORDER}
        self.cues: list = []
        self.audio_file = ""
        for parent, _dirs, names in os.walk(root):
            for name in names:
                path = os.path.join(parent, name)
                for extension in self.counts:
                    if name.endswith("." + extension):
                        self.counts[extension] += 1
                        self.audio_file = path
                if name.lower().endswith(".cue"):
                    self.cues.append(path)

    @property
    def audio_files(self) -> int:
        return sum(self.counts.values())


def _sorted_by_extension(folder: str, extension: str) -> list:
    """The folder's files of one extension, in version sort order."""
    found = []
    for parent, _dirs, names in os.walk(folder):
        for name in names:
            if name.lower().endswith("." + extension.lower()):
                found.append(os.path.join(parent, name))
    return sorted(found, key=version_key)


def join_failures(failure_file: str) -> list:
    """The sub-folders this run could make no file out of, in the order the
    workers recorded them."""
    try:
        with open(failure_file, encoding="utf-8",
                  errors="surrogateescape") as handle:
            # The trailing newline is a terminator, not a separator, so the
            # empty piece after the last one is dropped rather than counted.
            return handle.read().split("\n")[:-1]
    except OSError:
        return []


def report_join_failures(failure_file: str, stream=None) -> None:
    """The closing recap, printed only when there is something to recap - a run
    where everything joined says so in its own "Done" line instead."""
    failed = join_failures(failure_file)
    if not failed:
        return
    out = sys.stderr if stream is None else stream
    out.write("%d subfolder(s) produced no file:\n" % len(failed))
    for name in failed:
        out.write("  %s\n" % name)


def _join_failed(result, output_file: str, existed_before: bool) -> bool:
    """Whether a join that has just run left nothing usable behind.

    Two signals, because neither covers it alone: the tool's status catches the
    input it refused outright, and the file catches a runner that reports no
    status at all.

    A file this run CREATED and then failed on is removed, so no later step
    mistakes a headerless fragment for a finished book. One that was already
    there is left exactly as it was: ffmpeg declines to overwrite rather than
    truncating, so the file in the way is somebody else's, and the refusal is
    the thing to report rather than to clear out of the way.
    """
    if getattr(result, "returncode", 0) == 0 and os.path.exists(output_file):
        return False
    if not existed_before:
        try:
            os.remove(output_file)
        except OSError:
            pass
    return True


def _unsafe_in_concat_list(path: str) -> bool:
    """Whether a name is spellable on a concat list line at all: the demuxer
    ends the name at the next quote, and a backslash in the wrong place is
    eaten on the way, so a name holding a quote, a backslash or a line break
    is spelled through a stand-in link rather than in place. Nothing else in
    a name is special, so the test is these three and no more."""
    return any(ch in path for ch in ("'", "\\", "\n", "\r"))


def _worth_showing(line: str) -> bool:
    """Whether a line of a failed join's ffmpeg is printed when it is
    replayed: all but the mp3 muxer's 'non monotonically increasing dts'
    complaint, which it says once per seam of a stream-copied join, where the
    copy itself is fine. The kept log has it regardless."""
    return "non monotonically increasing dts to muxer" not in line


def concat_via_demuxer(folder: str, source_extension: str, output_file: str,
                       audio_codec: str, ffmpeg: str, run=_run,
                       audio_only: bool = False, ram_dir: str = "") -> list:
    """ffmpeg's concat demuxer, for streams that already carry a container.

    Returns the ordered list of concat entries, so the chapter builder can reuse
    the exact order the join used. The entries are the REAL source paths, even
    when the list ffmpeg was handed spelled a source through a stand-in link:
    the chapters a book gets are the ones its tracks actually carry.

    `audio_only` maps the audio stream alone, for sources whose cover art rides
    along as a picture stream the output container will not take.
    """
    files = _sorted_by_extension(folder, source_extension)
    if not files:
        return []
    concat_list = ["file '%s'" % path for path in files]

    codec = ["-codec", "copy"] if audio_codec == "copy" \
        else ["-c:a", audio_codec]
    if audio_only:
        codec = ["-map", "0:a"] + codec
    # The list goes to ffmpeg as a temporary file rather than a pipe: it is
    # written in full before ffmpeg is started to read it, and a pipe holds
    # only 64 KiB, so a folder of some 600 tracks would deadlock the write.
    descriptor, list_file = tempfile.mkstemp(prefix="concatAudio.",
                                             suffix=".txt")
    # A name the list format cannot spell is spelled through a stand-in link
    # whose name it can, in a scratch directory of its own so parallel workers
    # never reach for the same one. Only the list changes: the join, the
    # duration check and the chapters all read the sources as they are.
    entries = concat_list
    links_dir = ""
    if any(_unsafe_in_concat_list(path) for path in files):
        links_dir = tempfile.mkdtemp(prefix="concatLinks.",
                                     dir=ram_dir or None)
        entries = []
        for index, path in enumerate(files, start=1):
            link = os.path.join(links_dir,
                                "%08d.%s" % (index, source_extension))
            os.symlink(os.path.abspath(path), link)
            entries.append("file '%s'" % link)
    existed_before = os.path.exists(output_file)
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write("\n".join(entries) + "\n")
        result = run([ffmpeg, "-nostdin", "-hide_banner",
                      *toolcapture.ffmpeg_loglevel(),
                      "-safe", "0", "-f", "concat", "-i", list_file]
                     + codec + [output_file])
    finally:
        os.remove(list_file)
        if links_dir:
            shutil.rmtree(links_dir, ignore_errors=True)
    # An empty list is what a caller reads as "nothing was joined", which is
    # the truth of a failed join as much as of an empty folder.
    if _join_failed(result, output_file, existed_before):
        return []
    return concat_list


def concat_via_raw_remux(folder: str, base_name: str, source_extension: str,
                         output_file: str, ram_dir: str, ffmpeg: str,
                         run=_run) -> list:
    """Raw bytes joined and re-wrapped, for ADTS aac - which has no container to
    demux. Only the joined copy is made in RAM and removed again; the sources
    are left alone, as every other strategy leaves them. Nothing in this
    pipeline writes a .aac, so one in an input tree is the user's own file.
    """
    files = _sorted_by_extension(folder, source_extension)
    if not files:
        return []

    temporary = os.path.join(ram_dir, "%s.%s" % (os.path.basename(base_name),
                                                 source_extension))
    existed_before = os.path.exists(output_file)
    with open(temporary, "wb") as target:
        for path in files:
            with open(path, "rb") as source:
                shutil.copyfileobj(source, target)
    result = run([ffmpeg, "-nostdin", "-hide_banner",
                  *toolcapture.ffmpeg_loglevel(),
                  "-i", temporary, "-acodec", "copy", "-bsf:a",
                  "aac_adtstoasc", output_file])
    os.remove(temporary)

    if _join_failed(result, output_file, existed_before):
        return []
    return ["file '%s'" % path for path in files]


def concat_format(folder: str, base_name: str, fmt: str, ram_dir: str,
                  ffmpeg: str, run=_run) -> list:
    """One sub-folder joined, by whichever strategy its format calls for."""
    source_extension, output_extension, strategy, audio_codec = FORMATS[fmt]
    output_file = "%s.%s" % (base_name, output_extension)
    if strategy in ("demuxer", "mp4Demuxer"):
        return concat_via_demuxer(folder, source_extension, output_file,
                                   audio_codec, ffmpeg, run,
                                   audio_only=strategy == "mp4Demuxer",
                                   ram_dir=ram_dir)
    return concat_via_raw_remux(folder, base_name, source_extension,
                                output_file, ram_dir, ffmpeg, run)


def _join_evened(made: audiostitch.Plan, output_file: str, scratch: str,
                 run=_run) -> list:
    """A book whose files differ, joined as ``made`` says. Returns the concat
    entries, as :func:`concat_via_demuxer` does. NotJoined where it failed."""
    paths = [step.piece.path for step in made.steps]
    if not made.codec == made.steps[0].piece.codec == "opus":
        audiostitch.build(made, output_file, scratch)
    else:
        # The tags of the first file, as in any joined Opus book.
        untagged = os.path.join(scratch, "evened.opus")
        audiostitch.build(made, untagged, scratch)
        run(["ffmpeg", "-nostdin", "-hide_banner",
             *toolcapture.ffmpeg_loglevel(), "-i", untagged, "-i", paths[0],
             "-map", "0:a", "-c", "copy", "-map_metadata:s:a:0", "1:s:a:0",
             output_file])
        os.remove(untagged)
        if not os.path.exists(output_file):
            return []
    return ["file '%s'" % path for path in paths]


def name_output_files(input_dir: str, output_dir: str,
                      mobile: bool = False) -> tuple:
    """The input sub-folders and the output path each one becomes - with
    ``mobile``, named as Android and iOS accept them."""
    input_paths = sorted(
        (entry.path for entry in os.scandir(input_dir) if entry.is_dir()),
        key=version_key)
    if not input_paths:
        return [], []

    prefixes, names = [], []
    for path in input_paths:
        name = os.path.basename(path)
        # Audio-specific: space out chapter words so "Track01" becomes
        # "Track 01" (and "Piste01" likewise). This is text to EXTEND rather
        # than a fragment to remove, and it is specific to audio, so it lives
        # here rather than in the shared cleaner. It makes the common
        # "Track"/"Piste" prefix easy to crop collectively in the next pass; a
        # doubled space is collapsed by the trimming inside the cleaner. Only
        # where no letter follows: "Tracker" is a word, not a chapter.
        name = re.sub(r"(Track|Piste)(?![^\W\d_])", r"\1 ", name)
        prefix, cleaned = cleannamesindividually.clean_names_individually(name)
        prefixes.append(prefix)
        names.append(cleaned)

    # The collective pass only means anything with more than one folder.
    # "folders": a folder name is never truncated, so a word ending one name
    # is not the cut-off start of another's ("Back Track", "Trackers Guide").
    if len(input_paths) > 1:
        clean_names = cleannamescollectively.clean_names_collectively(
            names, "folders")
    else:
        clean_names = list(names)

    # A prefix that was blocked by common text in front of it can be split off
    # now that the text is gone.
    first_prefixes = list(prefixes)
    if not prefixes[0]:
        prefixes, cleaner_names = [], []
        for name in clean_names:
            prefix, cleaned = cleannamesindividually.clean_names_individually(
                name)
            prefixes.append(prefix)
            cleaner_names.append(cleaned)
    else:
        cleaner_names = list(clean_names)

    output_paths = []
    for index, name in enumerate(cleaner_names):
        prefix = prefixes[index]
        # Names the individual pass left identical have nothing but common
        # text, and an empty one would put the book beside the output folder.
        if not (prefix or name):
            prefix, name = first_prefixes[index], names[index]
        # A dot in a folder name would not make an acceptable file name.
        name = name.replace(".", "")
        joined = " ".join(part for part in (prefix, name) if part)
        if mobile:
            joined = mobilenames.mobile_name(joined, reserve=_EXTENSION_BYTES)
        path = os.path.join(output_dir, joined)
        output_paths.append(path.replace("//", "/"))

    return input_paths, output_paths


def pretreat_input(input_dir: str, skips: safety.SkipLog) -> None:
    """Only the known problems in names and paths, with as little interference
    as possible. Renames only - nothing here re-encodes or rewrites a file."""
    # Folders breadth-first, so a tree needing several levels cleaned is cleaned
    # from the top down and each level still carries the path it was found at.
    depths: dict[int, list[str]] = {}
    for parent, dirs, _names in os.walk(input_dir):
        for name in dirs:
            path = os.path.join(parent, name)
            depths.setdefault(
                path.count(os.sep) - input_dir.rstrip("/").count(os.sep), [])
    for depth in sorted(depths):
        for folder in _directories_at_depth(input_dir, depth):
            safety.safe_rename(folder, safety.clean_input_path(folder), skips)

    for path in _files_matching(input_dir,
                                ("opus", "mp3", "m4a", "m4b", "aac")):
        safety.safe_rename(path, safety.clean_input_path(path), skips)

    safety.lower_case_extensions(input_dir, skips)

    # .m4b to .m4a, so a book already in one piece is counted with the tracks
    # beside it rather than as a format of its own - both are MP4 and join the
    # same way. Neither is unwrapped to raw .aac; see FORMATS for why not.
    for path in _files_matching(input_dir, ("m4b",)):
        safety.safe_rename(path, os.path.splitext(path)[0] + ".m4a", skips)

    for path in _files_matching(input_dir, ("jpeg",)):
        safety.safe_rename(path, os.path.splitext(path)[0] + ".jpg", skips)


def _directories_at_depth(root: str, depth: int) -> list:
    found = []
    root_depth = root.rstrip("/").count(os.sep)
    for parent, dirs, _names in os.walk(root):
        for name in dirs:
            path = os.path.join(parent, name)
            if path.count(os.sep) - root_depth == depth:
                found.append(path)
    return found


def _files_matching(root: str, extensions) -> list:
    """Every file under <root> whose extension is one of these, either case."""
    wanted = tuple("." + extension.lower() for extension in extensions)
    found = []
    for parent, _dirs, names in os.walk(root):
        for name in names:
            if name.lower().endswith(wanted):
                found.append(os.path.join(parent, name))
    return found


class Run:
    """One run's settings, and the per-sub-folder work that reads them."""

    # Declared, not defaulted: the settings dict supplies every one, so a name
    # it does not carry is still an AttributeError at the read.
    # -u: files that differ in layout or rate are evened out.
    uniform: bool
    # What the closing list puts in front of a book's name: the folder it is
    # in, where a run makes several folders of books.
    shelf: str
    ram_dir: str
    script_dir: str
    ffmpeg: str
    have_mkvtoolnix: bool
    # A geometry, not None: the tier is a row of the table by construction.
    thumbnail_resolution: str
    console: console.Console
    failure_file: str
    # The bytes the books now building have claimed in RAM, and the lock that
    # lets one finished book at a time be written to the output.
    reservation_file: str
    publish_lock: str
    total: int
    # The output names that held a file before this run started: books an
    # earlier run made, as opposed to a name another folder of THIS run took.
    present_before: frozenset
    # What -R asks for, and the file made as the run started.
    again: redo.Redo = redo.NOTHING
    run_marker: str = ""
    # Where the workers record what the cover model was asked, for the total,
    # and what the model naming numbered chapters was.
    model_meter: str
    contents_meter: str

    def __init__(self, **settings) -> None:
        self.__dict__.update(settings)

    def report_progress(self, name: str, note: str = "") -> None:
        """The one status line kept per folder, atomic and ordered across the
        parallel workers - so it is printed directly rather than through log().
        Counted under -q as well, where it is not printed.

        A folder that will produce nothing carries the reason as a second line
        written inside the same lock, so it cannot land under another worker's
        heading.
        """
        with self.console.locked():
            current = self.console.count("concat.progress")
            if runlog.verbosity() < runlog.NORMAL:
                return
            line = '==> %sProcessing "%s"\n' % (
                runlog.counted_prefix(current, self.total), name)
            if note:
                line += "    %s\n" % note
            self.console.write(line)

    def record_failure(self, name: str, reason: str,
                       listed: str = "") -> None:
        """A sub-folder whose join produced no file: said at once, and recorded
        where the run that has to set an exit status can read it.

        A FILE, because the joins run in worker processes and a counter raised
        in one of them is invisible to the run - the same reason the safety log
        is one. The line names its sub-folder rather than relying on position:
        it goes out after a join that may have taken minutes, by which time
        another worker's heading has been printed. ``listed`` is what the list
        that closes the run says beside the name.
        """
        sys.stderr.write('\n!!! "%s": %s\n' % (name, reason))
        try:
            with open(self.failure_file, "a", encoding="utf-8",
                      errors="surrogateescape") as handle:
                handle.write("%s\n" % " - ".join(filter(
                    None, (os.path.join(self.shelf, name),
                           " ".join(listed.split())))))
        except OSError:
            pass

    def _replay_join(self, joins: list, name: str, otherwise: str) -> None:
        """The last join's ffmpeg output, replayed for a book that has none to
        show. ``otherwise`` is the failure a join that exited 0 is reported as.
        """
        if not joins or not isinstance(joins[-1], toolcapture.ToolRun):
            return
        join = joins[-1]
        join.label = name
        if join.ok:
            join.failure = otherwise
        toolcapture.report_failure(join, shown_if=_worth_showing)

    def _reserve(self, byte_count: int) -> bool:
        """Claim <byte_count> bytes of the RAM scratch for one book, or say
        there is not that much to claim.

        Counted here rather than read off the filesystem alone: every worker
        asks before it has written anything, so the free space each one sees
        is the same, and on its own it would let all of them in at once. What
        is claimed stays claimed until the book is written out, which counts a
        half-built book twice - its bytes and its claim - and errs towards the
        disk rather than towards a full tmpfs.
        """
        with open(self.reservation_file + ".lock", "w") as lock, \
                runlog.take_lock(lock):
            claimed = _read_count(self.reservation_file)
            free = ramscratch.ram_dir_free_bytes(self.ram_dir)
            if free is None or claimed + byte_count > free:
                return False
            with open(self.reservation_file, "w") as handle:
                handle.write("%d\n" % (claimed + byte_count))
        return True

    def _release(self, byte_count: int) -> None:
        with open(self.reservation_file + ".lock", "w") as lock, \
                runlog.take_lock(lock):
            claimed = _read_count(self.reservation_file)
            with open(self.reservation_file, "w") as handle:
                handle.write("%d\n" % max(0, claimed - byte_count))

    def _book_scratch(self, byte_count: int) -> tuple:
        """Where one book is built: its own directory in the RAM scratch when
        the book fits, else one under the disk overflow, else "" - with the
        bytes claimed in RAM, 0 for a book built on disk."""
        if self._reserve(byte_count):
            try:
                return tempfile.mkdtemp(prefix="book.", dir=self.ram_dir), \
                    byte_count
            except OSError:
                self._release(byte_count)
        disk_parent = ramscratch.ram_disk_base()
        if disk_parent:
            try:
                return tempfile.mkdtemp(prefix=".concatAudioBook.",
                                        dir=disk_parent), 0
            except OSError:
                pass
        return "", 0

    def process_pair(self, pair: tuple) -> None:
        """:meth:`process_subfolder` for an (input, output) pair."""
        self.process_subfolder(*pair)

    def process_subfolder(self, input_path: str, output_path: str) -> None:
        name = os.path.basename(output_path.rstrip("/"))

        scan = Scan(input_path)

        # Joined only when the folder holds EXACTLY ONE format: mp3, opus, aac,
        # m4a and flac streams can never be joined with each other.
        present = [(fmt, label) for fmt, label in FORMAT_ORDER
                   if scan.counts[fmt] > 0]

        # On the progress line itself rather than through step(): a quiet run
        # shows only the heading, which promises processing that never happens.
        if not present:
            self.report_progress(name, _nothing_found_note())
            return
        if len(present) > 1:
            self.report_progress(name)
            self.record_failure(name, _mixed_formats_note(scan))
            return

        fmt, label = present[0]
        target = "%s.%s" % (output_path.rstrip("/"), FORMATS[fmt][1])
        # A book an earlier run already wrote is done, not in the way: a rerun
        # over an output that is partly there - after a Ctrl+C, or after a run
        # that failed on one book - carries on rather than failing every book
        # it finished last time. The file is never looked into, so one that
        # merely shares the name is left alone just the same.
        if self._is_done(target):
            self.report_progress(name, _already_present_note())
            return

        self.report_progress(name)

        # Asked before any work rather than only at the end, so a book that
        # could never be written out is not built first. A name taken since
        # the run started is another folder of this run cleaned to the same
        # name, which is a collision to report. The write-out refuses a taken
        # name as well, for one taken while this book was building.
        if os.path.exists(target) and not self._replaces(target):
            self.record_failure(name, _name_taken_reason(label))
            return

        sources = _sorted_by_extension(input_path, FORMATS[fmt][0])
        shapes = bookformat.shapes_of(sources)
        size = int(_total_size(sources) * BOOK_SIZE_MARGIN) + BOOK_SIZE_SLACK
        made = None
        if bookformat.differences(shapes):
            try:
                made = bookformat.evened(shapes) if self.uniform else None
            except audiostitch.NotJoined as error:
                self.record_failure(name, "%s." % error)
                return
            if made is None:
                self.record_failure(name, _differing_note(shapes),
                                    bookformat.account(shapes))
                return
            extension, label = _EVENED.get(made.codec, ("m4b", "M4A"))
            target = "%s.%s" % (output_path.rstrip("/"), extension)
            if self._is_done(target):
                self.report_progress(name, _already_present_note())
                return
            # The packets and the encoded files are there beside the book.
            size *= 3
        scratch, claimed = self._book_scratch(size)
        if not scratch:
            self.record_failure(name, "no scratch directory could be made to "
                                      "build the book in.")
            return
        try:
            built = self._build(scan, input_path, os.path.join(scratch, name),
                                fmt, label, scratch, made)
            if built:
                self._publish(name, built, target)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            if claimed:
                self._release(claimed)

    def _replaces(self, target: str) -> bool:
        """Whether a book is to take the place of the file at ``target``."""
        return self.again.replaces(redo.OUTPUT, target, target,
                                   self.run_marker)

    def _is_done(self, target: str) -> bool:
        return target in self.present_before and not self._replaces(target)

    def _publish(self, name: str, built: str, target: str) -> None:
        """The finished book onto the output disk, one book at a time across
        the whole run."""
        with open(self.publish_lock, "w") as lock, runlog.take_lock(lock):
            over = self._replaces(target)
            if over and not self.again.keep(
                    os.path.join(self.shelf, os.path.basename(target)),
                    chapters.rows_of(target)):
                reason = "the chapters of the book there could not be kept."
            else:
                reason = publish_book(built, target, over)
        if reason:
            self.record_failure(name, reason)
        else:
            self.again.done(redo.OUTPUT, target)

    def _build(self, scan: "Scan", input_path: str, output_path: str,
               fmt: str, label: str, scratch: str,
               made: audiostitch.Plan | None = None) -> str:
        """One book, joined and given its chapters and cover, all in
        <scratch>, evened out as <made> says where its files differ.
        Returns the finished file, or "" when there is none -
        which has already been said and recorded."""
        name = os.path.basename(output_path)

        # The per-step lines are -v's: the progress line above is the one a
        # sub-folder gets otherwise.
        step = runlog.detail

        step("    Concatenating %d %s file(s)" % (scan.counts[fmt], label))
        joins: list = []

        def run(argv):
            joins.append(_run(argv))
            return joins[-1]

        joined = "%s.%s" % (output_path, FORMATS[fmt][1])
        if made is None:
            concat_list = concat_format(input_path, output_path, fmt, scratch,
                                        self.ffmpeg, run)
        else:
            joined = "%s.%s" % (output_path,
                                _EVENED.get(made.codec, ("m4b", ""))[0])
            ways = [one.way for one in made.steps]
            step("    Evening out to %s, %d Hz: %d file(s) copied, %d widened,"
                 " %d encoded" % (made.layout, made.rate,
                                  ways.count(audiostitch.COPY),
                                  ways.count(audiostitch.WIDEN),
                                  ways.count(audiostitch.ENCODE)))
            try:
                concat_list = _join_evened(made, joined, scratch, run)
            except audiostitch.NotJoined as error:
                self.record_failure(name, "%s." % error)
                return ""

        # Nothing joined, so there is nothing for the two steps below to write
        # into. Going on would run them against a file that is not there and
        # end the run saying "Done" over a book it never made.
        if not concat_list:
            self._replay_join(joins, name, "wrote no file")
            self.record_failure(
                name, "the %s join produced no file - chapters and cover "
                      "skipped. ffmpeg's own error is above." % label)
            return ""

        # A join reports the status of the last thing it managed to write, so a
        # book that is missing half its tracks comes back as a success with a
        # file to prove it. The one question that catches that is arithmetic: a
        # joined book is as long as the tracks that went into it.
        expected = produced = 0.0
        if durationcheck.checking():
            expected = (sum(one.piece.seconds for one in made.steps)
                        if made else durationcheck.total_duration(
                _sorted_by_extension(input_path, FORMATS[fmt][0])))
            produced = durationcheck.media_duration(joined)
        if expected and not durationcheck.length_matches(expected, produced):
            # Never written out: a book with tracks missing is worse than no
            # book, because it looks finished. The scratch it is in goes.
            # ffmpeg said why, if anything did, while exiting 0.
            self._replay_join(joins, name, "came out short")
            self.record_failure(
                name, "the join came out %s from %s of %s files - the output "
                      "was removed, since it is not the whole book."
                      % (formatting.fmt_hms("%.3f" % produced),
                         formatting.fmt_hms("%.3f" % expected), label))
            return ""

        # Chapters, one of two ways. A cue sheet wins when there is one and the
        # music is not yet split - which means a CD1/CD2 input needs one folder
        # per disc. Otherwise the files give them: one chapter per file, or
        # the file's own chapters where it carries them. The join drops those,
        # so a lone file keeps its chapters only through here - and a lone
        # file without any would get one chapter for the whole book, which is
        # no chapter at all.
        # Every model step below shares one time limit, so a slow or failing
        # model holds the book up for that long at most and never costs it:
        # what is not found by then is left out, and the book is written.
        # And all of them share one reading of what the book is.
        with llmclient.time_limit(llmroster.item_seconds()), \
                onlinecover.one_subject_per_book():
            return self._finish(scan, input_path, output_path, fmt, label,
                                scratch, concat_list, joined, produced)

    def _finish(self, scan: "Scan", input_path: str, output_path: str,
                fmt: str, label: str, scratch: str, concat_list: list,
                joined: str, produced: float) -> str:
        """The joined book given its chapters, cover and tags."""
        chapter_file = output_path + ".ch"
        name = os.path.basename(output_path)
        step = runlog.detail
        chapter_lines = []
        if scan.cues and scan.audio_files == 1:
            cue, why = select_cue_sheet(scan.cues, scan.audio_file)
            step("    Reading chapters from %s: %s"
                 % (os.path.relpath(cue, input_path), why))
            chapter_lines = cuechapters.chapters_from_cue(cue)
        elif scan.audio_files >= 1:
            if scan.cues:
                step("    Building chapters from individual files: a cue "
                     "sheet describes one file, and the input holds %d %s "
                     "files" % (scan.audio_files, label))
            else:
                step("    Building chapters from individual files")
            chapter_lines = chapters.chapters_from_files(concat_list)
            if scan.audio_files == 1 and len(chapter_lines) < 4:
                chapter_lines = []
            # Files that only number the book give chapters that only number
            # it: a model that can search may find the book's own titles.
            numbered = chapter_lines
            with llmclient.guarded("the chapter-name search for %s" % name,
                                   log):
                chapter_lines = aicontents.book_titles(
                    input_path, name, numbered,
                    [chapters._entry_path(entry) for entry in concat_list],
                    joined, meter_file=self.contents_meter)

        if chapter_lines:
            with llmclient.guarded("the look over the chapter titles of %s"
                                   % name, log):
                chapter_lines = chapterimprove.improved_rows(
                    chapter_lines, os.path.splitext(name)[0],
                    meter_file=self.contents_meter)
            step("    Embedding chapters")
            chapters.embed_chapters(chapter_file, chapter_lines, scratch)

        step("    Embedding thumbnail")
        cover_meta: dict[str, str] = {}
        with llmclient.guarded("the cover for %s" % name, log):
            thumbnails.embed_thumbnail(
                input_path, output_path, IMAGE_SIZE_LIMIT, JPG_QUALITY_LEVEL,
                self.thumbnail_resolution, DPI, self.have_mkvtoolnix, scratch,
                self.script_dir, model_meter=self.model_meter,
                cover_meta=cover_meta)
        if not os.path.isfile(joined):
            self.record_failure(name, "the book was lost while its chapters "
                                      "and cover were written into it.")
            return ""
        if aibooktags.enabled():
            step("    Filling empty book tags")
            with llmclient.guarded("the tag search for %s" % name, log):
                seconds = produced or onlinecover.media_seconds(joined)
                stereo = onlinecover.media_channels(joined) >= 2
                aibooktags.tag_book(
                    joined, input_path, name,
                    _sorted_by_extension(input_path, FORMATS[fmt][0]),
                    seconds, stereo=stereo,
                    cover_hints=cover_meta or None,
                    meter_file=self.model_meter)
        return joined


def run_models() -> list:
    """The models a book of this run may ask, each once: none without -A."""
    return llmroster.run_models(_LLM_TASKS)


def _read_count(path: str) -> int:
    try:
        with open(path) as handle:
            return int(handle.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def _total_size(paths: list) -> int:
    total = 0
    for path in paths:
        try:
            total += os.path.getsize(path)
        except OSError:
            pass
    return total


def _name_taken_reason(label: str) -> str:
    return ("a file is already at the output name, and is never overwritten - "
            "the %s join was skipped." % label)


def publish_book(built: str, target: str, over: bool = False) -> str:
    """A finished book from the scratch onto its output name, never over a
    file already there unless it is to go ``over`` it. Returns "" on success,
    else why not.

    Copied to a hidden staging name beside the target first and only then put
    in place: the copy out of RAM takes a while, and a book must never appear
    under its real name half-written. It goes in place as a hard link, which
    refuses a name that is taken - a rename would silently replace it. A
    filesystem without hard links gets a check and a rename instead.
    """
    label = os.path.splitext(target)[1].lstrip(".")
    try:
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        handle, staged = tempfile.mkstemp(prefix=".concatAudio.",
                                          dir=os.path.dirname(target) or ".")
        os.close(handle)
    except OSError as error:
        return "the finished book could not be written out: %s." % error
    try:
        try:
            shutil.copyfile(built, staged)
        except OSError as error:
            return "the finished book could not be written out: %s." % error
        try:
            if over:
                os.replace(staged, target)
            else:
                os.link(staged, target)
            return ""
        except FileExistsError:
            return _name_taken_reason(label)
        except OSError as error:
            if over:
                return "the finished book could not be written out: %s." % error
        if os.path.exists(target):
            return _name_taken_reason(label)
        try:
            os.rename(staged, target)
        except OSError as error:
            return "the finished book could not be written out: %s." % error
        return ""
    finally:
        try:
            os.remove(staged)
        except OSError:
            pass


def _has_audio_subfolder(input_dir: str) -> bool:
    """Whether any immediate sub-folder holds audio, at any depth below it.

    This script makes ONE output file per immediate sub-folder, so an input with
    none has nothing for it - even when the folder is full of loose audio files,
    which belong one level deeper. Audio ANYWHERE under a sub-folder counts,
    because the join gathers a sub-folder's tracks recursively: a book split
    across per-disc folders is one output file.
    """
    wanted = tuple("." + extension.lower()
                   for extension in enums.AUDIO_EXTENSIONS)
    for entry in os.scandir(input_dir):
        if not entry.is_dir():
            continue
        for _parent, _dirs, names in os.walk(entry.path):
            if any(name.lower().endswith(wanted) for name in names):
                return True
    return False


def announce_instructions() -> None:
    """Say what the user's instructions (-P) are used for in joining books."""
    instructions.announce(
        chapterimprove.book_tasks()
        + ([llmroster.BOOK_TAGS] if aibooktags.enabled() else [])
        + aicover.tasks())


def main(argv: list, program: str = "concat-audio",
         script_dir: str = "") -> int:
    declaration = spec(program)
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status

    paths = clioptions.path_arguments(declaration, result.positionals, 2, 2)
    if paths is None:
        return 1

    # The instructions are for the model -A asks; without it there is none.
    if clioptions.refuse_instructions(declaration, result,
                                      "A" in result.given, "needs -A"):
        return 1

    parts = redo.typed(declaration, result, REDO_PARTS)
    if parts is None:
        return 1
    pretreat = "p" in result.given
    input_dir, output_dir = paths

    script_dir = script_dir or commands.script_dir()

    if not os.path.isdir(input_dir):
        clioptions.refuse_missing_dir(declaration, result.positionals[0])
        return 1

    # The two folders, checked before anything runs: the concatenated book is
    # audio in a folder of audio, so written inside the input it would be joined
    # into the next run's output - and -p renames the very tree it would sit in.
    if safety.require_separate_output(input_dir, output_dir):
        return 1

    phases = chapterphases.typed(declaration, result, result.values["onlyPhases"])
    if phases is None:
        return 1
    for letter in "pukR" if phases else "":
        if letter in result.given:
            clioptions.refuse_usage(
                declaration, "-O joins nothing, and -%s is for joining.\n"
                "Drop one." % letter)
            return 1
    # Said by the command they were typed for, not again for each of its books;
    # the chapter work on its own says its own.
    if "P" in result.given and not phases:
        announce_instructions()

    try:
        if phases:
            return concat_audio_chapters.run(input_dir, output_dir, phases,
                                             script_dir)
        return _settle_and_run(input_dir, output_dir, pretreat, program,
                               script_dir, keep_names="k" in result.given,
                               uniform="u" in result.given,
                               again=redo.Redo(program, script_dir, parts,
                                               (output_dir,)))
    finally:
        # However this run ends - a refusal after the ffmpeg pin included - the
        # run directory and the scratch go back to the tmpfs rather than
        # staying there.
        ramscratch.run_exit_cleanup()


def _settle_and_run(input_dir: str, output_dir: str, pretreat: bool,
                    program: str, script_dir: str,
                    keep_names: bool = False, uniform: bool = False,
                    again: redo.Redo = redo.NOTHING) -> int:
    # Which of this machine's ffmpeg builds does the work, before the preflight
    # below asks whether PATH can reach one.
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()

    # pdftoppm is deliberately not required, though the dependency list names
    # it: a booklet PDF is only the preferred of several cover sources, so the
    # thumbnail step falls through to the embedded artwork with a warning rather
    # than costing the whole run. mkvtoolnix is not required either - every
    # output but MP3 writes its chapters without it, so a host without it loses
    # only the MP3 chapters and titles, said once at startup rather than
    # refusing a run that can do everything else.
    if tooldeps.require_tools(program, tooldeps.command_tools("concat-audio")):
        return 1
    runlog.warn_uncounted_progress()

    have_mkvtoolnix, _ = tooldeps.settle_mkvtoolnix()

    # Checked before the output folder is made and before pretreatment, which
    # would otherwise rename an input this run is about to refuse - and before
    # anything at all exists at the destination, so "nothing was changed" is
    # exactly true.
    if not _has_audio_subfolder(input_dir):
        return safety.fail_no_relevant_input(
            input_dir,
            "sub-folders each holding the audio files (%s) of one output file"
            % enums.extension_list(list(enums.AUDIO_EXTENSIONS)))

    # Made, and nothing under it removed: this run writes nothing temporary to
    # the output tree, so a file there by a given extension is somebody else's.
    os.makedirs(output_dir, exist_ok=True)

    # The bigger intermediary audio and image files go to RAM so they put no
    # write load on the SSD; only the finished output files reach the disk.
    ramscratch.init_ram_base()
    ram_dir, status = ramscratch.ram_scratch_dir("concatAudio")
    if status != 0 or not ram_dir:
        return safety.no_scratch()
    ramscratch.add_exit_cleanup([ram_dir])
    return _run_with_scratch(ram_dir, input_dir, output_dir, pretreat,
                             script_dir, have_mkvtoolnix,
                             keep_names=keep_names, uniform=uniform,
                             again=again)


def _run_with_scratch(ram_dir: str, input_dir: str, output_dir: str,
                      pretreat: bool,
                      script_dir: str, have_mkvtoolnix: bool,
                      keep_names: bool = False, uniform: bool = False,
                    again: redo.Redo = redo.NOTHING) -> int:
    safety.init_safety_log(os.path.join(ram_dir, "safetySkips.log"))
    skips = safety.RunSkipLog()
    # Shared with the parallel workers, so one Ctrl+C stops the whole run rather
    # than letting the queue grind through the rest of it.
    safety.init_abort_flag(os.path.join(ram_dir, "abortRequested"))
    safety.trap_run_abort()

    failure_file = os.path.join(ram_dir, "joinFailures.log")

    # The closing report: the sub-folders that produced no file, and the safety
    # recap that only pretreatment has anything to put in. Named above the
    # concatenation the run can be cut short in, so a Ctrl+C still says what was
    # lost and which renames were held back before it stopped.
    def footer() -> None:
        report_join_failures(failure_file)
        if pretreat:
            safety.report_safety_skips()

    safety.set_run_footer(footer)

    try:
        os.chdir(input_dir)
    except OSError:
        return 1

    if pretreat:
        log('Pretreating input folders in "%s"' % input_dir)
        pretreat_input(input_dir, skips)
    else:
        log("Skipping input pretreatment (enable with -p)")

    log("Determining output file names")
    input_paths, output_paths = name_output_files(input_dir, output_dir,
                                                  mobile=not keep_names)

    total = len(input_paths)
    run_console = console.Console(ram_dir).activate()

    # The working directory rather than the name given: the run is inside the
    # input by now, and a relative name would be read from the wrong place.
    jobs = books_at_once(os.getcwd())
    # "Up to N at a time" only where more than one really can run: the pool is
    # never wider than the work, and at one wide there is no "at a time" to say.
    width = min(jobs, total)
    log("Concatenating %d subfolder(s)%s"
        % (total, ", up to %d at a time" % width if width > 1 else ""))

    state = run_state(ram_dir, script_dir, have_mkvtoolnix, run_console,
                      failure_file, output_paths, uniform, again)

    if total:
        # The model servers held here rather than in the workers: one a
        # worker started would stop with it, under every other worker.
        models = (run_models() if total > len(state.present_before)
                  or again.wants(redo.OUTPUT) else [])
        with llmclient.held_for_run(models, os.path.join(ram_dir, "llmSlots"),
                                    log):
            workerpool.map(list(zip(input_paths, output_paths, strict=True)),
                           jobs, state.process_pair)
        safety.exit_if_aborted()

    report_model(state.model_meter, "Cover and book-tags model")
    report_model(state.contents_meter, "Chapter-name model")

    # By the paths this run made them at, which are all in the scratch: the join
    # and the thumbnail leave nothing in the output tree to clean up.
    log("Cleaning up temporary files")
    for path in (os.path.join(ram_dir, "concat.progress"), run_console.lock_path,
                 state.reservation_file, state.reservation_file + ".lock",
                 state.publish_lock, state.model_meter, state.contents_meter):
        try:
            os.remove(path)
        except OSError:
            pass
    # Deepest first, so a folder that only becomes empty once its own empty
    # children are gone goes too. The output folder the user named stays, even
    # when nothing landed in it.
    for parent, _dirs, _names in os.walk(output_dir, topdown=False):
        if parent == output_dir:
            continue
        try:
            os.rmdir(parent)
        except OSError:
            pass

    again.finish()
    failed = join_failures(failure_file)
    if failed:
        log('Finished with %d of %d subfolder(s) unjoined. Output written to '
            '"%s"' % (len(failed), total, output_dir))
    else:
        log('Done. Output written to "%s"' % output_dir)
    safety.print_run_footer()

    # This run's scratch back now rather than at exit: a wrapper runs this
    # script once per sub-folder, and waiting would keep every sub-folder's
    # scratch resident at once - which is the tmpfs the run is trying not to
    # fill. Only this run's own directory, never the whole list: the wrapper's
    # is on it too, and that is the tree the NEXT sub-folder is read from.
    ramscratch.release_exit_cleanup([ram_dir])
    # A sub-folder that produced nothing is a per-item failure the worker
    # handled itself, so the pool never saw it - but the run still asked for a
    # file it did not get, and must not end on the status of one that did.
    return workerpool.exit_status(1 if failed else 0)


def run_state(ram_dir: str, script_dir: str, have_mkvtoolnix: bool,
              run_console: console.Console, failure_file: str,
              output_paths: list, uniform: bool = False,
              again: redo.Redo = redo.NOTHING) -> Run:
    """What the workers joining the books of ``output_paths`` need, with its
    files under ``ram_dir`` and its counter on ``run_console``."""
    run_console.set("concat.progress", 0)
    present = _present_before(output_paths)
    again.announce(redo.OUTPUT, sorted(present))
    run_marker = os.path.join(ram_dir, "runStart")
    with open(run_marker, "w"):
        pass
    # What the other folders of the same run made is not an earlier run's.
    since = runcontext.get(SINCE_VARIABLE)
    if since:
        os.utime(run_marker, ns=(int(since), int(since)))
    return Run(
        again=again,
        run_marker=run_marker,
        ram_dir=ram_dir,
        shelf="",
        uniform=uniform,
        script_dir=script_dir,
        ffmpeg="ffmpeg",
        have_mkvtoolnix=have_mkvtoolnix,
        thumbnail_resolution=imagesizes.geometry(THUMBNAIL_RESOLUTION_TIER),
        console=run_console,
        failure_file=failure_file,
        reservation_file=os.path.join(ram_dir, "ramReserved"),
        publish_lock=os.path.join(ram_dir, "publish.lock"),
        total=len(output_paths),
        present_before=present,
        model_meter=os.path.join(ram_dir, "bookModel.meter"),
        contents_meter=os.path.join(ram_dir, "contentsModel.meter"),
    )


def report_model(meter_file: str, what: str) -> None:
    """What the model ``what`` names was asked over the whole run, added up
    from what each book recorded - said only where more than one book asked
    it, since one book's line already stands under it."""
    spans, tally = modelmeter.gathered(meter_file)
    if tally.requests > 1:
        log(what + " over the run: "
            + modelmeter.rate_line("all", spans.seconds, tally))


def _present_before(output_paths: list) -> frozenset:
    """Every name a book of this run could be written under that is already
    taken - by any of the output extensions, since which one a folder becomes
    is only known once its scan has run."""
    extensions = {spec[1] for spec in FORMATS.values()}
    return frozenset(
        candidate for path in output_paths for extension in extensions
        if os.path.exists(candidate := "%s.%s" % (path.rstrip("/"),
                                                   extension)))


def books_at_once(input_dir: str) -> int:
    """Every thread when the input is read from RAM, where reading costs no
    drive anything; JOBS_FROM_DISK otherwise.

    RAM against disk is the one distinction made, because it is the one the
    mount table answers for certain. Mechanical against solid-state is not
    guessed at, so a disk is read as if it could be mechanical.
    """
    if ramscratch.filesystem_type(input_dir) in ("tmpfs", "ramfs"):
        return runlog.cpu_count()
    return JOBS_FROM_DISK


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
