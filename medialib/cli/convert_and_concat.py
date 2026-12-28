"""convert-and-concat: a tree of audiobooks transcoded and joined, with the bulk
of the work in RAM.

The input's names are cleaned first (-i, clean-folder-structure). Then one run of
convert-audio does the rest from one queue: it unpacks the archives standing in
for folders, encodes the files, and joins each book as soon as its last file is
done (`medialib/cli/convert_audio_books.py`). Under -c nothing is converted: the
archives are unpacked and concat-audio joins what is there.

The transcode writes whichever codec -e names, Opus by default, AAC and
xHE-AAC the rest; Opus joins as .opus, and the .m4a the other two are
written in is joined into an .m4b.

The intermediate tree lives entirely in RAM and only the finished book
reaches the disk. The other commands run as CHILD processes: they inherit the
run directory through the environment. One that fails books has said which, so
the rest are still joined and the run ends non-zero after them.

A BOOK is a folder of audio, or an archive standing in for one. The conversion
makes the files of a book alike where they differ. Under -c nothing is
converted, so there a book is a folder whose audio is all one type; an input
that holds none is refused before the run spends itself on it.
"""

import os
import sys
import time

from medialib import commands
from medialib.cli import concat_audio, convert_audio_books
from medialib.launch import launch
from medialib.lib import (
    archives,
    clioptions,
    enums,
    ffmpegselect,
    mobilenames,
    onlinecover,
    ramscratch,
    redo,
    runcontext,
    runlog,
    safety,
    tooldeps,
    workerpool,
    xheaac,
)
from medialib.lib.runlog import log

# The spec is DATA, and the page it renders is compared byte for byte against the
# recorded contract under tests/data/cliContract.
CREDITS = "convert-and-concat 0.1"

# The transcoding phase is convert-audio, so the codecs on offer and the one
# taken when -e is not given are that command's - read from the shared list
# rather than restated, so the two pages cannot come to disagree.
DEFAULT_CODEC = enums.AUDIO_CODECS[0]

USAGE_HEAD = """Usage:
    {program} [options] <inputDir> <outputDir>

    inputDir      the folder whose subfolders are ingested and concatenated.
    outputDir     where the finished books are written. Created if missing, and
                  refused if it lies inside inputDir. A trailing slash on either
                  is tolerated.

    One output file is made per subfolder of inputDir - or per subfolder of each
    of those, with -s. An ARCHIVE lying where such a folder would (.zip, .rar,
    .7z, .tar and the compressed tars) counts as one: it is unpacked into RAM
    and ingested from there like a folder. That folder is named for the one
    folder the archive holds at its root, and for the archive file minus its
    extension when it holds anything else there. An archive lying beside a
    FOLDER of that name is left alone, on the assumption it has already been
    unpacked there.

    Whether a book is converted is decided for the book as a whole: all of its
    files when their average bitrate is high enough to be worth converting, and
    none of them otherwise - one file converted beside others copied as they
    are could never be joined. A book whose files differ in format, channel
    layout or sample rate is converted whatever its bitrate, except for Opus
    files that differ in layout only: those are evened out as they are.

    The intermediate transcoded tree is kept entirely in RAM
    (/dev/shm), so only the final output folder is written to disk.

    OPTIONS
    ======="""

REDO_PARTS = (redo.OUTPUT,)

OPT_SPEC = """
d | <layout> | The widest channel layout of a book, handed to convert-audio:
            {downmixes}. Default {downmix}
s |  | iterate through different input subfolders independently
c |  | Skip the conversion: join the files as they are.
b | <bitrate> | The conversion's bitrate, handed to convert-audio -b.
i |  | Clean the names in the input folders first.
k |  | Keep the output names as they are, handed to concat-audio -k;
            by default they are made safe for Android and iOS.
P | <text> | With -A: your own instructions for the chapter titles, the
            tags and the cover of the books, as concat-audio -P takes
            them.
e | <codec> | output encoding of the transcoding phase, handed to
            convert-audio: {codecs}. aac and xheaac are written as .m4a,
            which the concatenating phase joins into an .m4b; xheaac
            needs an external encoder.
            Default {codec}
{redo}
""".format(redo=redo.option(REDO_PARTS).replace(" " * 20, " " * 12),
           codecs=" or ".join(enums.AUDIO_CODECS), codec=DEFAULT_CODEC,
           downmixes=", ".join(enums.AUDIO_DOWNMIXES),
           downmix=enums.DEFAULT_AUDIO_DOWNMIX)

OPT_VARS = ("d:downmix s:subFolders c:onlyConcat b:bitrate i:inputClean "
            "e:outputCodec k:keepNames P:instructions "
            "R:redo")
OPT_COLUMN = 12
OPT_LONG = ("d:downmix s:sub-folders c:only-concat b:bitrate i:clean-input "
            "e:encoding k:keep-names P:prompt R:redo")

# Checked here and not left to the child: the transcode comes last, so
# a typo would surface only after the cleaning and unpacking have run.
OPT_CHECKS = """
e | enum:{codecs} | output encoding
d | enum:{downmixes} | channel layout
""".format(codecs="\\|".join(enums.AUDIO_CODECS),
           downmixes="\\|".join(enums.AUDIO_DOWNMIXES))

OPT_RETIRED = (("m", "mono", "-d mono"),)


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        checks=OPT_CHECKS,
        column=OPT_COLUMN,
        credits=CREDITS,
        retired=OPT_RETIRED,
    ))


def _stamped(message) -> str:
    import time
    return "[%s] %s\n" % (time.strftime("%H:%M:%S"),
                          " ".join(str(part) for part in message))


def progress(*message) -> None:
    """The wrapper's own progress line, which -q leaves out.

    Named for what it is rather than `log`: the phases have their own log(),
    and this is the layer above them.
    """
    runlog.say(_stamped(message), sys.stderr)


def shortfall(*message) -> None:
    """A line like :func:`progress` about something the run did not do, which
    every verbosity prints, and the info log keeps."""
    text = _stamped(message)
    sys.stderr.write(text)
    runlog.keep(text, runlog.QUIET)


def _audio_names():
    return {e.lower() for e in enums.AUDIO_EXTENSIONS}


def _ingestible_names():
    return ({e.lower() for e in enums.AUDIO_EXTENSIONS}
            | {e.lower() for e in enums.VIDEO_EXTENSIONS})


def holds_a_book(directory: str, only_concat: bool) -> bool:
    """True when <directory> holds audio, recursively, that this run can join
    into a single file: any, since the conversion makes the files of a book
    alike, and under -c only files that are all of ONE type."""
    wanted = _audio_names()
    kinds = set()
    for _parent, _dirs, names in os.walk(directory):
        for name in names:
            extension = enums.lower_extension_of(name)
            if extension in wanted:
                kinds.add(extension)
    return len(kinds) == 1 or (bool(kinds) and not only_concat)


def holds_ingestible_audio(directory: str) -> bool:
    """True when <directory>'s tree holds a file the transcoding phase would
    ingest - audio, or video to take the audio from."""
    wanted = _ingestible_names()
    for _parent, _dirs, names in os.walk(directory):
        for name in names:
            if enums.lower_extension_of(name) in wanted:
                return True
    return False


def holds_concat_unit(directory: str) -> bool:
    """True when <directory> has at least one immediate subfolder with audio
    anywhere under it - exactly what the concatenator turns into an output file,
    and what it REFUSES a folder for when it finds none.

    Asked before handing a folder over, because that refusal is an exit: right
    for a script called on its own, fatal for a wrapper that walks a tree. A
    folder with no book in it - loose covers, notes - is one folder to pass over,
    not a reason to end a run that has other folders to finish.
    """
    try:
        with os.scandir(directory) as entries:
            children = [entry.path for entry in entries
                        if entry.is_dir(follow_symlinks=False)]
    except OSError:
        return False
    return any(holds_ingestible_audio(child) for child in children)


def input_holds_a_book(in_path: str, sub_folders: bool,
                       only_concat: bool) -> bool:
    """True when the input holds a book at this run's book depth: the input's
    immediate subfolder, or its sub-subfolder with -s."""
    depth = 2 if sub_folders else 1
    for candidate in _at_depth(in_path, depth, want_dirs=True):
        if holds_a_book(candidate, only_concat):
            return True
    archive_names = {e.lower() for e in enums.ARCHIVE_EXTENSIONS}
    for candidate in _at_depth(in_path, depth, want_dirs=False):
        if enums.lower_extension_of(candidate) in archive_names:
            return True
    return False


def _at_depth(root: str, depth: int, want_dirs: bool):
    """The entries at exactly <depth> levels below <root>, bytewise-sorted."""
    level = [root]
    for _ in range(depth - 1):
        below = []
        for parent in level:
            below.extend(_children(parent, want_dirs=True))
        level = below
    found = []
    for parent in level:
        found.extend(_children(parent, want_dirs=want_dirs))
    return sorted(found, key=os.fsencode)


def _children(directory: str, want_dirs: bool):
    try:
        with os.scandir(directory) as entries:
            return [entry.path for entry in entries
                    if entry.is_dir(follow_symlinks=False) == want_dirs]
    except OSError:
        return []


class Staging:
    """A tree of archives: every one standing in for a folder, unpacked into one
    named for the folder it holds, or for itself when it holds no single one."""

    def __init__(self, path: str):
        self.path = path
        self.unpacked = 0

    def claims(self, parent: str, relative_dir: str = "") -> list:
        """The archives lying directly in <parent> that stand in for a folder,
        as (the folder's path in the tree, the archive)."""
        # Per parent folder, because the collisions it resolves are between
        # siblings.
        claimed_by: dict[str, str] = {}
        found = []
        for path in sorted(_children(parent, want_dirs=False), key=os.fsencode):
            if safety.abort_requested():
                return []
            if not archives.is_archive_file(path):
                continue
            # The name the book was PACKED under when the archive holds one
            # folder and nothing else at its root, and the archive's own name
            # otherwise: a download renamed on its way here - numbered,
            # truncated, suffixed - carries its title inside.
            base = (archives.archive_root_folder(path)
                    or archives.archive_base_name(path))
            name = os.path.basename(path)
            # A folder of that name beside it wins.
            if archives.archive_shadowed_by_folder(path, base):
                progress('  "%s" is already a folder here, leaving its archive '
                         "alone" % base)
                continue
            # And so does the first of two archives that would claim one name (a
            # .zip and a .rar of the same book), which would otherwise unpack
            # into a single folder and mix their tracks. Sorted order, so which
            # one that is does not depend on how the file system lists them.
            if base in claimed_by:
                shortfall('  skipping "%s": "%s" already stands in for "%s"'
                          % (name, claimed_by[base], base))
                continue
            claimed_by[base] = name
            found.append((os.path.join(relative_dir, base), path))
        return found

    def unpack_in(self, parent: str, relative_dir: str = "") -> None:
        """Unpack every archive of <parent> that stands in for a folder."""
        for relative, path in self.claims(parent, relative_dir):
            # The interrupt is only recorded while this phase runs, so it is
            # looked for between archives: an input of many big ones would
            # otherwise all be unpacked before the run stopped.
            if safety.abort_requested():
                return
            name, base = os.path.basename(path), os.path.basename(relative)
            dest = os.path.join(self.path, relative)
            if archives.extract_archive_as_folder(path, dest) != 0:
                shortfall("  could not unpack, skipping: " + name)
                workerpool.item_failed(name)
                continue
            self.unpacked += 1
            progress("  unpacked: %s -> %s" % (name, base))
            # Said here rather than left to look like an encoder that skipped
            # it: an archive of covers or notes unpacks into a folder with no
            # audio under it at all, which is not what one output file is made
            # of - exactly as it would not be had it arrived unpacked.
            if not holds_ingestible_audio(dest):
                progress('  ... but "%s" holds no audio, so nothing is '
                         "concatenated from it" % base)


def _stop_if_interrupted() -> None:
    """The boundary between phases: if the run was interrupted while the last
    one ran, stop here - after that phase has finished tidying up."""
    if not safety.abort_requested():
        return
    sys.stderr.write("\nInterrupted - stopping.\n")
    safety.print_run_footer()
    raise SystemExit(safety.INTERRUPTED_EXIT_STATUS)


def _run_phase(command: str, argv, script_dir: str = "") -> None:
    """One phase that is another command, as a CHILD.

    A phase that refuses ends this run rather than being skipped, so a
    non-zero status is raised here rather than returned.
    """
    if commands.run_command(command, argv,
                            script_dir=script_dir).returncode != 0:
        # A phase shares this run's abort flag, so an interrupt stops it too and
        # it ends non-zero because of that. That is this run being stopped, not
        # the phase refusing the work.
        _stop_if_interrupted()
        raise SystemExit(1)


def main(argv: list, program: str = "convert-and-concat",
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
    concat_audio.announce_instructions()

    # The load other processes put on the machine, read before this run's own
    # phases add to it - the unpacking can keep every core busy - and handed
    # to the transcoding phase, whose chunk decision weighs it.
    if not runcontext.get("BACKGROUND_LOAD", None):
        try:
            runcontext.settle("BACKGROUND_LOAD", "%.2f" % os.getloadavg()[0])
        except (AttributeError, OSError):
            pass

    downmix = result.values["downmix"] or enums.DEFAULT_AUDIO_DOWNMIX
    sub_folders = "s" in result.given
    only_concat = "c" in result.given
    input_clean = "i" in result.given
    keep_names = "k" in result.given
    bitrate = result.values["bitrate"]
    codec = result.values["outputCodec"] or DEFAULT_CODEC
    script_dir = script_dir or commands.script_dir()

    refusal = "" if only_concat else xheaac.downmix_refusal(codec, downmix)
    if refusal:
        clioptions.refuse_usage(declaration, "error: " + refusal)
        return 1

    in_path, out_path = paths
    if not os.path.isdir(in_path):
        clioptions.refuse_missing_dir(declaration, result.positionals[0])
        return 1
    again = (program, script_dir, sorted(parts), (in_path, out_path))

    # The concatenating phase writes the same kind of file the transcoding one
    # reads, so an output inside the input would hand the next run its own books.
    if safety.require_separate_output(in_path, out_path):
        return 1

    if not input_holds_a_book(in_path, sub_folders, only_concat):
        _say_no_book(in_path, sub_folders, only_concat)
        return 1

    ramscratch.init_ram_base()
    temp_path = in_path
    stage = None
    try:
        if not only_concat:
            input_bytes = ramscratch.tree_size_bytes(in_path)
            temp_path, on_disk, status = ramscratch.ram_scratch_dir_for(
                str(input_bytes) if input_bytes else "", "convertAndConcat")
            if status != 0 or not temp_path:
                return safety.no_scratch()
            ramscratch.add_exit_cleanup([temp_path])
            if on_disk:
                progress("Input too large for RAM scratch, staging on disk: "
                         + temp_path)
        safety.init_abort_flag()
        # RECORDS the interrupt; the phase that is running finishes and is
        # stopped at the next boundary - it always gets to finish, print its
        # own closing report and hand its scratch back. A handler that left
        # immediately would strand the child mid-write and leak its scratch,
        # which is exactly what the interrupt contract asserts against.
        safety.record_interrupts()
        runlog.settle_flock()

        archive_depth = 2 if sub_folders else 1
        archive_types, archive_tools = _archives_present(in_path, archive_depth)

        _summarise(in_path, out_path, temp_path, only_concat, downmix, bitrate,
                   codec, sub_folders, archive_types)
        if sub_folders:
            _warn_top_level_archives(in_path)

        if _missing_tools(program, only_concat, codec, archive_tools):
            return 1

        phases = 3 if only_concat else 2
        if not input_clean:
            progress("PHASE 1/%d: skipped" % phases)
        else:
            progress("PHASE 1/%d: cleaning input folder" % phases)
            _run_phase("clean-folder-structure", [in_path], script_dir)
        _stop_if_interrupted()

        if only_concat:
            stage = _unpack_phase(in_path, archive_types, archive_depth)
            _stop_if_interrupted()
            failed = _concat_phase(in_path, out_path, stage, sub_folders,
                                   script_dir, keep_names,
                                   redo.Redo(*again)) > 0
        else:
            progress("PHASE 2/2: converting to %s, and joining each book as "
                     "soon as its files are done" % codec)
            failed = not _convert_and_join(
                in_path, out_path, temp_path, archive_types, archive_depth,
                _transcode_options(downmix, bitrate, codec, sub_folders),
                keep_names, script_dir, again)

        if not only_concat or stage:
            progress("Cleaning up RAM temp folder")
            ramscratch.run_exit_cleanup()
        if failed:
            shortfall("Finished with books missing. Output in: " + out_path)
            return 1
        progress("Done. Output in: " + out_path)
        return workerpool.exit_status()
    finally:
        ramscratch.run_exit_cleanup()


def _say_no_book(in_path: str, sub_folders: bool,
                 only_concat: bool) -> None:
    """Why a run whose input holds no book refuses to start."""
    where = ("a subfolder of a subfolder of the input" if sub_folders
             else "a subfolder of the input")
    sys.stderr.write("\n")
    sys.stderr.write('Nothing to concatenate: no %s in "%s" holds a '
                     "book.\n" % (where, in_path))
    if only_concat:
        sys.stderr.write("With -c a book is a folder whose audio files are "
                         "all one type (all .mp3, all .opus, ...),\nor an "
                         "archive standing in for one: files of two types can "
                         "only be joined once they\nare converted, which "
                         "happens without -c.\n")
    else:
        sys.stderr.write("A book is a folder of audio files, or an archive "
                         "standing in for one.\n")
    sys.stderr.write("Nothing was changed.\n")


def _missing_tools(program: str, only_concat: bool, codec: str,
                   archive_tools: list) -> bool:
    """True, said, when a tool the run's phases need is missing.

    The external tools of BOTH called scripts, asked for here once: they start
    in the transcoding and concatenating phases, and the transcode is a full
    pass over the input, so a tool only the concatenator needs would otherwise
    be reported after the long part of the run.
    """
    chain = tooldeps.command_tools(
        *(["clean-folder-structure", "convert-audio"] if not only_concat else []),
        "concat-audio") + archive_tools
    skip = tooldeps.preflight_skipped()
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()
    if tooldeps.require_tools(program, chain,
                              skip_preflight=skip):
        return True
    # Having ffmpeg is not having an xHE-AAC encoder: ffmpeg cannot produce
    # the codec at all. Asked here rather than left to the transcoding
    # phase, which is the THIRD of four - by then the input has been cleaned
    # and the archives unpacked into RAM for a run that cannot finish.
    if not only_concat and codec == "xheaac" and xheaac.require_encoder(
            "%s (-e %s)" % (program, codec), skip_preflight=skip):
        return True
    runlog.warn_uncounted_progress()
    _settle_mkvtoolnix()
    return False


def _settle_mkvtoolnix() -> None:
    """Settled once here, for BOTH phases, and exported: the two then inherit it
    instead of settling - and warning - it themselves, so the fact is said once
    per run. This wording is the UNION, because this is the one run that reaches
    both halves; the per-script wordings are for their standalone runs.

    A warning rather than a refusal: the transcoding half uses mkvtoolnix only to
    pull cover art out of a Matroska source, and the concatenating half has
    ffmpeg to fall back on.
    """
    present, newly_settled = tooldeps.settle_mkvtoolnix()
    if not newly_settled or present:
        return
    log("WARNING: mkvtoolnix not found (apt install mkvtoolnix) - in the "
        "transcoding phase, cover art")
    log("         embedded in Matroska sources will not be extracted (sidecar "
        "images still work).")
    log("         The encoding and concatenation themselves are unaffected.")


def _archives_present(in_path: str, depth: int):
    """Which archive types lie at the book depth, asked once and reused: it
    decides both which extractors the preflight demands and whether phase 2 has
    anything to do. Only the types actually present are asked for - a folder of
    zips should not have to have unrar and 7-Zip installed to be read."""
    types, tools, seen = [], [], set()
    at_depth = {enums.lower_extension_of(path)
                for path in _at_depth(in_path, depth, want_dirs=False)}
    for extension in enums.ARCHIVE_EXTENSIONS:
        if extension.lower() not in at_depth:
            continue
        types.append(extension)
        for tool in archives.archive_tool_specs(extension).split():
            if tool not in seen:
                seen.add(tool)
                tools.append(tool)
    return types, tools


def _summarise(in_path, out_path, temp_path, only_concat, downmix, bitrate,
               codec, sub_folders, archive_types) -> None:
    progress("Input:   " + in_path)
    progress("Output:  " + out_path)
    progress("Temp:    " + temp_path)
    progress("Mode: %s | codec: %s | channels: %s | bitrate: %s | "
             "per-subfolder: %s"
             % ("only-concat" if only_concat else "transcode+concat",
                codec, downmix, bitrate or "default",
                "yes" if sub_folders else "no"))
    progress("Archives standing in for a folder: %s"
             % (" ".join(archive_types) if archive_types else "none"))


def _warn_top_level_archives(in_path: str) -> None:
    """With -s the archives that count lie one level further in, so a folder full
    of archives handed to -s would otherwise silently do nothing."""
    for path in _at_depth(in_path, 1, want_dirs=False):
        if archives.is_archive_file(path):
            progress("Ignoring the archives lying directly in the input: with "
                     "-s an archive stands in for a subfolder of a subfolder")
            return


def _archives_size_bytes(in_path: str, depth: int) -> int:
    archive_names = {e.lower() for e in enums.ARCHIVE_EXTENSIONS}
    total = 0
    for candidate in _at_depth(in_path, depth, want_dirs=False):
        if enums.lower_extension_of(candidate) not in archive_names:
            continue
        try:
            total += os.path.getsize(candidate)
        except OSError:
            pass
    return total


def _stage_for_archives(in_path: str, depth: int) -> str:
    """The scratch the archives are unpacked in, or "" where there is none."""
    archive_bytes = _archives_size_bytes(in_path, depth)
    needed = int(archive_bytes * 1.1) if archive_bytes else 0
    path, on_disk, status = ramscratch.ram_scratch_dir_for(
        str(needed) if needed else "", "convertAndConcat.archives")
    if status != 0 or not path:
        return ""
    ramscratch.add_exit_cleanup([path])
    if on_disk:
        progress("Archives too large for RAM scratch, unpacking on disk: "
                 + path)
    return path


def _archive_folders(in_path: str, depth: int) -> list:
    """The folders the archives that count lie in, with each one's name in the
    tree. Under -s they lie beside the books INSIDE each subfolder, whose name
    this run's per-subfolder output is named for."""
    if depth == 1:
        return [(in_path, "")]
    return [(group, os.path.basename(group))
            for group in _at_depth(in_path, 1, want_dirs=True)]


def _unpack_phase(in_path: str, archive_types, depth: int):
    if not archive_types:
        progress("PHASE 2/3: no archives to unpack")
        return None
    progress("PHASE 2/3: unpacking archives (%s)" % " ".join(archive_types))
    path = _stage_for_archives(in_path, depth)
    if not path:
        shortfall("PHASE 2/3: no scratch for the archives, unpacking nothing")
        return None
    stage = Staging(path)
    for folder, name in _archive_folders(in_path, depth):
        stage.unpack_in(folder, name)
    progress("PHASE 2/3: unpacked %d archive(s)" % stage.unpacked)
    if stage.unpacked == 0:
        # Every archive was shadowed, doubled or broken: hand the empty staging
        # tree back now, so the phase below carries on as it would without it.
        ramscratch.release_exit_cleanup([stage.path])
        return None
    return stage


def _transcode_options(downmix: str, bitrate: str, codec: str,
                       sub_folders: bool) -> list:
    options = ["-c", "-d", downmix]
    if bitrate:
        options += ["-b", bitrate]
    # Always passed, never only when it differs from the default: a run that
    # SAYS which codec it is using must not leave the choice to be settled
    # somewhere else.
    options += ["-e", codec]
    # Each book judged whole, at the depth this run's books lie at. Judged file
    # by file, a book would come out part converted and part copied as it was,
    # two formats the concatenation then cannot join. Nor can it join files that
    # differ from the start, so those are made alike.
    options += ["-g", "2" if sub_folders else "1", "-u"]
    # The converted tree keeps the input's names: the cue sheets are copied into
    # it and the cover search reads the source beside it by the same relative
    # path, and the concatenation names the books and their chapters from it.
    # Only the finished books are named for a phone.
    options += ["-k"]
    return options


def _shelves(in_path: str, out_path: str, claimed: list, sub_folders: bool,
             keep_names: bool) -> list:
    """Where the books go: (a folder of the converted tree, the folder its
    books are written to), one pair, or under -s one for each subfolder."""
    if not sub_folders:
        return [("", out_path)]
    arriving = {os.path.dirname(relative) for relative, _path in claimed}
    found = []
    for sub_dir in _at_depth(in_path, 1, want_dirs=True):
        name = os.path.basename(sub_dir)
        if not holds_concat_unit(sub_dir) and name not in arriving:
            progress('Passing over "%s": it holds no folder of audio' % name)
            continue
        found.append((name, _shelf_target(out_path, name, keep_names)))
    return found


def _shelf_target(out_path: str, name: str, keep_names: bool) -> str:
    """A subfolder's place in the output, sanitised to match the files placed
    inside it. The input keeps its real, raw name."""
    safe = safety.clean_input_path(name)
    return os.path.join(out_path,
                        safe if keep_names else mobilenames.mobile_name(safe))


def _convert_and_join(in_path: str, out_path: str, temp_path: str,
                      archive_types, depth: int, options: list,
                      keep_names: bool, script_dir: str,
                      again: tuple = ()) -> bool:
    """Everything converted and joined by one run of the transcoder, whose
    queue unpacks the archives and joins each book too, as soon as each can be.
    Whether every book was made."""
    claimed: list = []
    stage = ""
    if archive_types:
        stage = _stage_for_archives(in_path, depth)
        if stage:
            for folder, name in _archive_folders(in_path, depth):
                claimed += Staging(stage).claims(folder, name)
        else:
            shortfall("No scratch for the archives, unpacking nothing")
    if not claimed and not holds_ingestible_audio(in_path):
        raise SystemExit(safety.fail_no_relevant_input(
            in_path,
            "audio files (%s) or video files to take the audio from (%s), in "
            "its subfolders or in an archive standing in for one"
            % (enums.extension_list(list(enums.AUDIO_EXTENSIONS)),
               enums.extension_list(list(enums.VIDEO_EXTENSIONS)))))
    shelves = _shelves(in_path, out_path, claimed, depth == 2, keep_names)
    if not shelves:
        _refuse_without_groups(in_path)

    # Where each folder of the converted tree came from, for the cover search
    # and the content classifier to read the folders the source lies in -
    # "Music", "Klassik" - rather than the scratch's.
    runcontext.settle(onlinecover.SOURCE_TREE_VARIABLE,
                      "%s\t%s" % (temp_path, in_path))
    convert_audio_books.copy_cue_files(in_path, temp_path)
    os.makedirs(out_path, exist_ok=True)
    plan_dir, status = ramscratch.ram_scratch_dir("convertAndConcat.plan")
    if status != 0 or not plan_dir:
        raise SystemExit(safety.no_scratch())
    ramscratch.add_exit_cleanup([plan_dir])
    plan = os.path.join(plan_dir, "books.json")
    convert_audio_books.write_plan(plan, shelves, claimed, stage, keep_names,
                                   again)
    runcontext.settle(convert_audio_books.PLAN_VARIABLE, plan)
    try:
        done = commands.run_command("convert-audio",
                                    [*options, in_path, temp_path],
                                    script_dir=script_dir).returncode == 0
    finally:
        runcontext.forget(convert_audio_books.PLAN_VARIABLE)
    _stop_if_interrupted()
    return done


def _refuse_without_groups(in_path: str) -> None:
    raise SystemExit(safety.fail_no_relevant_input(
        in_path,
        "subfolders whose own subfolders each hold the audio files "
        "(%s) of one output file, as folders or as archives standing "
        "in for them" % enums.extension_list(list(enums.AUDIO_EXTENSIONS))))


def _concat_phase(in_path, out_path, stage, sub_folders, script_dir,
                  keep_names=False, again: redo.Redo = redo.NOTHING) -> int:
    """Every book concatenated as it lies, for -c; returns how many of the
    concat-audio runs failed one or more of theirs."""
    os.chdir(in_path)
    # -p, because the given output can name a path several levels into an empty
    # target disk.
    os.makedirs(out_path, exist_ok=True)
    progress("PHASE 3/3: concatenating audio")
    runcontext.settle(concat_audio.SINCE_VARIABLE, str(time.time_ns()))

    # The input, and what came out of its archives.
    roots = [in_path]
    if stage:
        roots.append(stage.path)

    if sub_folders:
        # Collected first, so progress can be reported as "current/total".
        sub_dirs = []
        for root in roots:
            for sub_dir in _at_depth(root, 1, want_dirs=True):
                if holds_concat_unit(sub_dir):
                    sub_dirs.append(sub_dir)
                else:
                    progress('Passing over "%s": it holds no folder of audio'
                             % os.path.basename(sub_dir))
        if not sub_dirs:
            _refuse_without_groups(in_path)
        progress("Found %d subfolder(s) to concatenate" % len(sub_dirs))
        failed = []
        for index, sub_dir in enumerate(sub_dirs, start=1):
            name = os.path.basename(sub_dir)
            target = _shelf_target(out_path, name, keep_names)
            progress("Concatenating subfolder %d/%d: %s -> %s"
                     % (index, len(sub_dirs), name, os.path.basename(target)))
            os.makedirs(target, exist_ok=True)
            if not _concat_one(sub_dir, target, script_dir, keep_names, again):
                failed.append(name)
        again.finish(say=False)
        return _failed_concatenations(failed, len(sub_dirs))

    unit_roots = [root for root in roots if holds_concat_unit(root)]
    if not unit_roots:
        raise SystemExit(safety.fail_no_relevant_input(
            in_path,
            "subfolders each holding the audio files (%s) of one output file, "
            "as folders or as archives standing in for them"
            % enums.extension_list(list(enums.AUDIO_EXTENSIONS))))
    failed = []
    for root in unit_roots:
        progress("Concatenating single output folder: " + root)
        # The archives' folder is another one in every run.
        if not _concat_one(root, out_path, script_dir, keep_names, again,
                           os.path.join(out_path, "input" if root == in_path
                                        else "archives")):
            failed.append(root)
    again.finish(say=False)
    return _failed_concatenations(failed, len(unit_roots))


def _concat_one(source: str, target: str, script_dir: str,
                keep_names: bool = False,
                again: redo.Redo = redo.NOTHING, item: str = "") -> bool:
    """One concat-audio run; whether it made every book it was handed. The
    books there already are made ``again``, but for the ``item`` - by default
    its folder of books - a run that was stopped came to the end of.

    Unlike the other phases, a concatenation that ends non-zero does not end
    this run: it has already said which of its books failed, and the trees
    still to come are other books, which that failure has no bearing on.
    """
    done = commands.run_command("concat-audio",
                                (["-k"] if keep_names else [])
                                + (["-R", redo.OUTPUT] if again.again(
                                    redo.OUTPUT, item or target) else [])
                                + [source, target],
                                script_dir=script_dir).returncode == 0
    # A concatenation shares this run's abort flag, so an interrupt ends it
    # non-zero too - and that is this run being stopped, not a failed book.
    _stop_if_interrupted()
    again.done(redo.OUTPUT, item or target)
    return done


def _failed_concatenations(failed: list, total: int) -> int:
    """Said once at the end, since each one's own report may by now be far up
    the scrollback; returns how many there were."""
    if failed:
        shortfall("PHASE 3/3: %d of %d subfolder(s) did not concatenate in "
                  "full: %s" % (len(failed), total, ", ".join(failed)))
    return len(failed)


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
