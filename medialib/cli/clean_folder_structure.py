"""clean-folder-structure: the names inside a nested folder tree, cleaned.

Every level is considered: the sub-folders directly under the input, their
sub-sub-folders, down to the leaves, and the files sitting at any level. At each
directory the immediate children of one kind - all sub-folders, or all files -
are one group of SIBLINGS, and a group goes through three passes: individual
cleaning with the prefix split off, collective stripping of the text they all
share, and a recovery pass for a prefix that was hidden behind that shared text.

Folders are renamed first, at every level, and files afterwards, because a
directory's name changes when its PARENT is processed - so the tree has to be
stable before anything reads a file's path. Sub-folders left empty are removed
at the very end; the input root itself is always kept.

Simulation mode (-p) runs the whole pipeline against a name-only mirror in a
sandbox, so the input is only ever read, and writes "before.tree"/"after.tree"
into it. Every step here is name-only, which is what makes an empty stand-in per
file a faithful preview rather than an approximation.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

from medialib import commands
from medialib.launch import launch
from medialib.lib import (
    aicleannames,
    cleannamesindividually,
    clioptions,
    cover,
    fixedpoint,
    mtp,
    numbering,
    phaselog,
    prefixes,
    runlog,
    safety,
    tooldeps,
    transcripttags,
)
from medialib.lib.runlog import log
from medialib.lib.versionsort import version_key

USAGE_HEAD = """Usage:
    {program} [options] <inputDir>
Options:"""

# The spec is DATA, and the page it renders is compared byte for byte against the
# recorded contract under tests/data/cliContract.
OPT_SPEC = """
y |  | Sort files whose names start with a date, in either of the forms the
                    names carry - "YYYYMMDD Filename.ext" or "YYYY-MM-DD
                    Filename.ext" - into yearly subfolders "YYYY/"; the file
                    keeps the form its name has.
d |  | Before cleaning file names, normalise a leading date of the
                    form YYYY<sep>MM<sep>DD<sep> (separators: space . / _ -) at
                    the start of a file name into the form the dateForm setting
                    names - the compact "YYYYMMDD " form, or "YYYY-MM-DD " with
                    the setting set to iso - keeping the rest of the name.
                    Applied across all subfolders.
n |  | Clean folder names as usual, but instead of cleaning file
                    names, just number the files in each folder (01, 02, ...
                    naturally sorted and zero-padded). Only the plurality
                    (most common) filetype in a folder is numbered; other
                    files (e.g. a cover.jpg) are left alone.
f | <file> | Read the name fragments to remove from <file> (one per line,
                    '#' comments and blank lines ignored) instead of from
                    data/fragments.txt in the medialib data directory. Without
                    this option that file is used when it is there, and names
                    are cleaned without any fragment removal when it is not.
p |  | Preview: do not touch the input at all. Mirror its structure
                    into a sandbox, run the full cleaning there, and write
                    "before.tree" and "after.tree" into the input folder so the
                    result can be reviewed and tested risk-free. Combines with the
                    other options (-y, -d, -n) to preview their effect too.
h |  | Print this help page.
"""

OPT_VARS = ("y:sortIntoYears d:fixDates n:numberFiles p:simulate "
            "f:fragmentsOverride")
OPT_COLUMN = 20
OPT_LONG = ("y:sort-into-years d:fix-dates n:number-files f:fragments p:preview "
            "h:help")

# A file is sorted into a year folder by the year at the front of its name's
# date, in either of the two forms the names carry, followed by a space and at
# least one character.
YEAR_PREFIX = (
    r"^([0-9]{4})[0-9]{4} ",
    r"^([0-9]{4})-[0-9]{2}-[0-9]{2} ",
)

# The date shape -d normalises. Loose but effective: the year starts 1 or 2, the
# month 0 or 1, the day 0-3, and one space, dot, slash, underscore or dash
# separates each part. A name already in "YYYYMMDD ..." form has no separator
# after the year, so it does not match and repeated runs are idempotent.
DATE_PREFIX = r"^([12][0-9]{3})[ ./_-]([01][0-9])[ ./_-]([0-3][0-9])[ ./_-](.+)$"


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        column=OPT_COLUMN,
    ))


def siblings(directory: str, mode: str) -> list[str]:
    """The immediate children of one kind, in version-sorted order."""
    want_dir = mode == "folders"
    found = []
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False) == want_dir:
                    found.append(entry.path)
    except OSError:
        return []
    return sorted(found, key=version_key)


def rename_siblings(directory: str, mode: str, fragments_file: str,
                    skips: safety.SkipLog, detail: list | None = None) -> int:
    """One pass over one directory's siblings; how many really were renamed.

    ``detail`` collects one (old name, new name, the pass that changed it)
    entry per rename that really happened, so the caller can say, under the
    directory's own line, which cleaning pass left each name the way it is.
    """
    if not os.path.isdir(directory):
        return 0
    items = siblings(directory, mode)
    companions: dict = {}
    if mode == "files":
        items, companions = _transcript_companions(items)
    if not items:
        return 0

    names = [os.path.basename(full) for full in items]
    split = prefixes.split_siblings(names, mode, fragments_file)
    extensions, item_prefixes = split.extensions, split.prefixes
    clean_names, group = split.cores, split.group

    # A prefix that is ALSO still the leading token of the core says nothing
    # twice, so the outer copy goes.
    item_prefixes = prefixes.wipe_doubled_prefixes(item_prefixes, clean_names,
                                                   group)
    # Then the group's numeric prefixes are re-padded to one width, before the
    # final names are assembled.
    item_prefixes, clean_names = prefixes.normalize_prefix_padding(
        item_prefixes, clean_names, group)
    # And a prefix the whole group shares distinguishes nothing.
    item_prefixes = prefixes.wipe_uniform_prefixes(item_prefixes, clean_names,
                                                   group)

    changes, renamed = _apply(directory, item_prefixes, clean_names, extensions,
                              items, skips, companions)
    if detail is not None:
        by_name = {os.path.basename(full): index
                   for index, full in enumerate(items)}
        for old, new, reason in renamed:
            if reason is None:
                reason = _passes_for(by_name[old], names, mode, split,
                                     item_prefixes, clean_names)
            detail.append((old, new, reason))
    return changes


# What a transcript's owner is when one stem has several files: what is
# transcribed is the recording, not its cover.
_NOT_AN_OWNER = (".jpg", ".jpeg", ".png", ".webp", ".gif")


def _transcript_companions(items: list) -> tuple:
    """The files cleaned on their own merit, and the transcript sidecars that
    follow one of them instead.

    ``Episode.srt`` or ``Episode.en.vtt`` beside ``Episode.opus`` is the
    transcript convert-audio reads into that episode's output, and finds by
    the shared stem. Cleaned as a group of their own, the sidecars would come
    out under other names than their recordings, so they take their owner's
    new name instead. A sidecar with no file of its stem beside it is an
    ordinary file and cleaned like one.
    """
    owners: dict = {}
    for path in items:
        name = os.path.basename(path)
        if transcripttags.sidecar_stems(name):
            continue
        stem, extension = os.path.splitext(name)
        if stem not in owners or (owners[stem][1] and
                                  extension.lower() not in _NOT_AN_OWNER):
            owners[stem] = (path, extension.lower() in _NOT_AN_OWNER)
    kept: list = []
    companions: dict = {}
    for path in items:
        name = os.path.basename(path)
        stem = next((stem for stem in transcripttags.sidecar_stems(name)
                     if stem in owners), None)
        if stem is None:
            kept.append(path)
            continue
        companions.setdefault(owners[stem][0], []).append((path, name[len(stem):]))
    return kept, companions


def _apply(directory: str, item_prefixes, clean_names, extensions, items,
           skips: safety.SkipLog, companions=None) -> tuple:
    """The last step, kept apart so the passes above read as the sequence of
    decisions they are and this reads as the one place that touches disk.

    Returns how many renames really happened, and the (old name, new name,
    why) of each - ``why`` is the reason a transcript sidecar was renamed,
    and None for a sibling cleaned on its own merit, whose reason the caller
    works out of which pass left its name the way it is.
    """
    changes = 0
    renamed: list[tuple[str, str, str | None]] = []

    planned: list[tuple[int, str, str]] = []
    proposals: list[aicleannames.RenameProposal] = []
    for index, name in enumerate(clean_names):
        prefix = item_prefixes[index]
        extension = extensions[index]

        # "01 chapter 01" becomes "01", not "01 01".
        if prefix == name:
            name = ""

        # The prefix only when there is one, so no name gains a leading space;
        # and when the core is empty - a folder that is nothing but a numeric or
        # date prefix, a "YYYY" year folder - the prefix alone, so the name is
        # stable across runs rather than growing a trailing space.
        if prefix:
            name = "%s %s" % (prefix, name) if name else prefix
        # Never rename to an empty name: it would collide with the parent.
        if not name:
            continue

        new_base = "%s.%s" % (name, extension) if extension else name
        old_base = os.path.basename(items[index])
        planned.append((index, name, new_base))
        if new_base != old_base:
            proposals.append(aicleannames.RenameProposal(
                original=old_base,
                proposed=new_base,
                item_type="folder" if not extension and os.path.isdir(items[index]) else "file",
            ))

    reviewed = aicleannames.review(proposals) if proposals else {}

    for index, name, new_base in planned:
        old_base = os.path.basename(items[index])
        if reviewed.get(old_base) == old_base:
            runlog.detail('    kept "%s" (AI review flagged "%s" as too aggressive)'
                          % (old_base, new_base))
            continue

        path = os.path.join(directory, new_base).replace("//", "/")

        # Only a real rename counts; a no-op and a refused clobber are both
        # decided inside safe_rename, which records the second.
        if safety.safe_rename(items[index], path, skips):
            changes += 1
            renamed.append((old_base, os.path.basename(path), None))
            for sidecar, tail in (companions or {}).get(items[index], ()):
                if safety.safe_rename(sidecar, os.path.join(directory, name + tail),
                                      skips):
                    changes += 1
                    renamed.append((os.path.basename(sidecar), name + tail,
                                    "its recording's new name"))
    return changes, renamed


# The passes in the order they run, the label each one gets in a line that
# says which of them changed a name: the individual cleaner, the collective
# strip, the hidden-prefix recovery, and the group passes over the prefixes -
# the individual pass's own business, the prefix being what it split off.
_PASS_LABELS = ("individual cleaning", "collective stripping",
                "hidden-prefix recovery", "individual cleaning")


def _assemble(prefix: str, core: str) -> str:
    """The name a (prefix, core) pair reassembles to, the way _apply joins it:
    the same collapse of a prefix that is also the whole core, the same join."""
    if prefix == core:
        core = ""
    if prefix:
        return "%s %s" % (prefix, core) if core else prefix
    return core


def _passes_for(index: int, names: list, mode: str, split, final_prefixes,
                final_cores) -> str:
    """Which of the cleaning passes changed one sibling's name.

    The name is read back at every stage of the pipeline - as found, after the
    individual pass, after the collective strip, after the recovery pass, after
    the group passes over the prefixes - and every stage that left a different
    string is one of the passes that changed it, named in the order the passes
    ran.
    """
    base, _ = prefixes.extension_of(names[index], mode)
    states = (
        base,
        _assemble(split.first[index][0], split.first[index][1]),
        _assemble(split.first[index][0], split.collective[index]),
        _assemble(split.prefixes[index], split.cores[index]),
        _assemble(final_prefixes[index], final_cores[index]),
    )
    said = []
    for before, after, label in zip(states[:-1], states[1:], _PASS_LABELS, strict=True):
        if before != after and label not in said:
            said.append(label)
    return " and ".join(said)


def rename_siblings_until_stable(directory: str, mode: str,
                                 fragments_file: str,
                                 skips: safety.SkipLog) -> None:
    """Clean one directory's siblings until a whole pass changes nothing.

    Stabilising each directory on its own, at this granularity, is what keeps a
    name that only settles after two passes from being left half-cleaned.
    """
    count = len(siblings(directory, mode))
    if not count:
        return

    # Said once the first pass has renamed something, so a directory whose
    # names were already clean - every one of them, on a re-run - is never
    # announced. What the later passes do is the stabilising line's.
    detail: list[tuple[str, str, str]] = []
    changed = rename_siblings(directory, mode, fragments_file, skips, detail)
    if not changed:
        return
    log('  "%s": renamed %d of %d %s'
        % (os.path.basename(directory), changed, count, mode))

    # Only the iterations that CHANGED something are counted: one change
    # followed by a clean pass reports 1.
    iterations = 1 + fixedpoint.until_stable(
        lambda: rename_siblings(directory, mode, fragments_file, skips, detail))
    if iterations >= 2:
        log("    Stabilised after %d iteration(s)" % iterations)

    # Which pass left each renamed name the way it is: the account a whole
    # run's -v is for, under the directory's own line.
    for old, new, reason in detail:
        runlog.detail('    "%s" -> "%s": %s' % (old, new, reason))


def sort_files_into_year_folders(root: str, skips: safety.SkipLog) -> None:
    """Every file that leads with a date, in either form, into a "YYYY" folder
    beside it (-y)."""
    log("Sorting date-named files into yearly subfolders")

    # The list is taken up front. Moving files into folders created during a live
    # traversal would let the walk descend into them and process the same file
    # twice.
    files = _files_below(root)

    moved = 0
    for path in files:
        base = os.path.basename(path)
        year = ""
        for pattern in YEAR_PREFIX:
            match = re.match(pattern, base)
            if match:
                year = match.group(1)
                break
        if not year:
            continue
        parent = os.path.dirname(path)
        # Already in the right place, which is what makes a repeated run a no-op.
        if os.path.basename(parent) == year:
            continue

        target_dir = os.path.join(parent, year)
        os.makedirs(target_dir, exist_ok=True)
        if safety.safe_rename(path, os.path.join(target_dir, base), skips):
            moved += 1
            runlog.detail('    "%s" -> "%s/%s": the year its name leads with'
                          % (base, year, base))

    log("  Moved %d file(s) into yearly subfolders" % moved)


def fix_date_prefixes(root: str, skips: safety.SkipLog, date_form: str) -> None:
    """A leading "YYYY<sep>MM<sep>DD<sep>" into the form ``date_form`` names
    (-d): compacted to "YYYYMMDD ", or written "YYYY-MM-DD " when the form is
    iso.

    Recursive in one pass, and kept out of both the per-sibling cleaner and the
    -n numbering path, either of which would overwrite the prefix.
    """
    join = "-" if date_form == "iso" else ""
    log("Normalising date prefixes in file names (%s)"
        % ("YYYY-MM-DD" if join else "YYYYMMDD"))

    files = _files_below(root)

    fixed = 0
    for path in files:
        base = os.path.basename(path)
        match = re.match(DATE_PREFIX, base)
        if not match:
            continue
        new_base = join.join(match.groups()[:3]) + " " + match.group(4)
        target = os.path.join(os.path.dirname(path), new_base)
        if safety.safe_rename(path, target, skips):
            fixed += 1
            runlog.detail('    "%s" -> "%s": the leading date'
                          % (base, new_base))

    log("  Fixed %d date prefix(es)" % fixed)


def _files_below(root: str) -> list[str]:
    """Every file under <root>, at any depth."""
    found = []
    for parent, _dirs, names in os.walk(root):
        for name in names:
            found.append(os.path.join(parent, name))
    return found


def _directories(root: str, deepest_first: bool) -> list[str]:
    """<root> and every directory below it, top-down or deepest first."""
    found = []
    for parent, _dirs, _names in os.walk(root, topdown=not deepest_first):
        found.append(parent)
    return found


def remove_empty_subfolders(root: str) -> None:
    """The sub-folders that are now empty, deepest first; the root is kept.

    Deleting an entry bumps the containing directory's date, so each removal
    puts its parent's back - a folder that merely lost an empty child should not
    show a fresh date.
    """
    # Gathered up front, deepest-first, so a folder that only becomes empty once
    # its own empty children are gone is still removed in this single pass.
    directories = [d for d in _directories(root, deepest_first=True)
                   if d != root]

    removed = 0
    for directory in directories:
        if not os.path.isdir(directory):
            continue
        try:
            with os.scandir(directory) as entries:
                if any(True for _ in entries):
                    continue
        except OSError:
            continue
        parent = os.path.dirname(directory)
        try:
            parent_at = os.stat(parent).st_mtime
        except OSError:
            parent_at = None
        try:
            os.rmdir(directory)
        except OSError:
            continue
        removed += 1
        if parent_at is not None:
            try:
                os.utime(parent, (parent_at, parent_at))
            except OSError:
                pass

    # Only when there were some: this step runs on every clean, asked for or
    # not, and a tree that had no empty folder has nothing to hear about it.
    if removed:
        log("Removed %d empty sub-folder(s)" % removed)


# --- simulation mode ---------------------------------------------------------

def sim_tree_snapshot(root: str) -> str:
    """A stable, deterministic `tree` of <root>, rooted at its own basename.

    No colour, ascii glyphs, hidden files included, no summary line - which is
    what lets two snapshots diff cleanly and lets the tests assert them byte for
    byte.
    """
    done = subprocess.run(
        ["tree", "-a", "-n", "--charset", "ascii", "--noreport",
         os.path.basename(root)],
        cwd=os.path.dirname(root), stdout=subprocess.PIPE)
    return done.stdout.decode("utf-8", "surrogateescape")


def mirror_structure(source: str, destination: str) -> None:
    """<source>'s tree under <destination>, every file re-created empty.

    A before.tree/after.tree left by an earlier simulation is skipped, so
    repeated simulations stay stable.
    """
    os.makedirs(destination, exist_ok=True)
    for parent, dirs, names in os.walk(source):
        relative = os.path.relpath(parent, source)
        for name in dirs:
            os.makedirs(os.path.join(destination, relative, name),
                        exist_ok=True)
        for name in names:
            entry = os.path.normpath(os.path.join(relative, name))
            if entry in ("before.tree", "after.tree"):
                continue
            target = os.path.join(destination, entry)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            open(target, "w").close()


class Simulation:
    """The sandbox mirror, and the two snapshots that are the whole point of -p."""

    def __init__(self, input_path: str) -> None:
        self.original = os.path.abspath(input_path)
        self.sandbox = tempfile.mkdtemp()
        self.mirror = os.path.join(self.sandbox,
                                   os.path.basename(self.original))

    def start(self) -> str:
        log('Simulation mode: mirroring "%s" into a sandbox (original left '
            'untouched)' % self.original)
        mirror_structure(self.original, self.mirror)
        with open(os.path.join(self.sandbox, "before.tree"), "w") as fh:
            fh.write(sim_tree_snapshot(self.mirror))
        return self.mirror

    def finish(self) -> None:
        with open(os.path.join(self.sandbox, "after.tree"), "w") as fh:
            fh.write(sim_tree_snapshot(self.mirror))
        for name in ("before.tree", "after.tree"):
            shutil.copyfile(os.path.join(self.sandbox, name),
                            os.path.join(self.original, name))
        log('Simulation wrote "%s/before.tree" and "%s/after.tree"'
            % (self.original, self.original))

    def clean_up(self) -> None:
        shutil.rmtree(self.sandbox, ignore_errors=True)


def main(argv: list, program: str = "clean-folder-structure",
         script_dir: str = "") -> int:
    declaration = spec(program)
    result, status = clioptions.read_command_line(declaration, argv, 1, 1)
    if result is None:
        return status

    sort_into_years = "y" in result.given
    fix_dates = "d" in result.given
    number_files = "n" in result.given
    simulate = "p" in result.given
    fragments_override = result.values["fragmentsOverride"]

    # The two names a run writes, from the settings: what a folder's cover art
    # is called, and the form a leading date is normalised to. A child this
    # command starts (the adb helper) inherits both.
    cover_name = os.environ.get("coverName", "folder")
    date_form = os.environ.get("dateForm", "compact")

    script_dir = script_dir or commands.script_dir()

    input_path = result.positionals[0].rstrip("/")

    # A phone folder may be pasted as the "mtp://..." URI a file manager copies,
    # and only the gvfs path it stands for can be stat'ed. Settled before
    # anything looks at the path, so the routing below and the -d check in the
    # run both see that one form.
    if input_path.startswith("mtp://"):
        resolved, refusal = mtp.resolve_mtp_uri(input_path)
        if not resolved:
            sys.stderr.write(refusal + "\n")
            return 1
        input_path = resolved

    # A target on an MTP mount is cleaned in place when the mount can rename,
    # which is the common case and costs nothing: an MTP rename sets an object's
    # name property, so no content moves. A mount that refuses renames is handed
    # to the adb helper, which applies the identical renames with `adb shell mv`
    # - also content-free, at the price of USB debugging. Which of the two is
    # settled by TRYING a rename rather than by assuming.
    #
    # -p never renames on the device, so it skips the probe and stays local. The
    # helper re-invokes this script on a purely local mirror, so there is no
    # recursion back into this path either way.
    if "/gvfs/mtp:host=" in input_path and not simulate:
        if mtp.mtp_mount_can_rename(input_path):
            log("Phone folder on an MTP mount that renames in place - cleaning "
                "it directly")
        else:
            log("Phone folder on an MTP mount that refuses renames - applying "
                "them with adb instead")
            forward = []
            for flag, given in (("-y", sort_into_years), ("-d", fix_dates),
                                ("-n", number_files)):
                if given:
                    forward.append(flag)
            if fragments_override:
                forward += ["-f", fragments_override]
            commands.exec_command("clean-folder-structure-adb",
                                  forward + [input_path],
                                  script_dir=script_dir)

    # Which fragments this run removes, settled once here: the file named with
    # -f, else data/fragments.txt in the medialib data directory, else none at
    # all. A -f path that cannot be read STOPS the run, because cleaning a whole tree without
    # the fragments someone asked for would have to be undone by hand.
    fragments_file, ok = cleannamesindividually.fragments_file_for(
        fragments_override)
    if not ok:
        sys.stderr.write('The fragments file "%s" does not exist or is empty.\n'
                         % fragments_override)
        return 1

    if not os.path.isdir(input_path):
        sys.stderr.write("Not a directory: %s\n" % input_path)
        return 1

    # Anything at all inside is work - a file or a sub-folder, at any level - so
    # only a folder with no entry whatsoever has nothing to clean. The folder
    # itself is never removed for being empty, so re-running once it has content
    # just works.
    if safety.is_empty_folder(input_path):
        return safety.fail_no_relevant_input(
            input_path, "files or sub-folders whose names could be cleaned")

    safety.init_safety_log()
    skips = safety.RunSkipLog()
    # The recap of every rename held back to avoid an overwrite. Cleaning a large
    # tree takes a while, and a run stopped part-way has still renamed things and
    # still skipped some - so the recap is exactly as owed then as after a
    # finished run.
    safety.set_run_footer(safety.report_safety_skips)
    safety.trap_run_abort()

    original_input = input_path
    simulation = None
    if simulate:
        # The one external tool this script has, and only in this mode: both
        # snapshots are a `tree` invocation.
        if tooldeps.require_tools("simulation mode (-p)", ["tree"]):
            return 1
        simulation = Simulation(input_path)
        input_path = simulation.start()

    try:
        log('Cleaning folder structure in "%s"'
            % (simulation.original if simulation else original_input))

        # Phase 1: folder names at every level, bottom-up. Deepest first
        # guarantees each directory still carries its original path when it is
        # reached, because a directory's name only changes when its parent is
        # processed. The input path itself is never renamed.
        with phaselog.Phase("1/2, cleaning folder names (all levels)",
                            log=log):
            for directory in _directories(input_path, deepest_first=True):
                rename_siblings_until_stable(directory, "folders",
                                             fragments_file, skips)

        # Phase 2: the files. The folder structure is stable now, so the order
        # between levels does not matter.
        if number_files:
            with phaselog.Phase("2/2, numbering files by plurality filetype "
                                "(all levels)", log=log):
                for directory in _directories(input_path,
                                              deepest_first=False):
                    numbering.number_files_in_folder(
                        directory, siblings(directory, "files"))
        else:
            with phaselog.Phase("2/2, cleaning file names (all levels)",
                                log=log):
                # First in this phase, before any per-directory cleaning: it
                # depends on nothing that follows.
                if fix_dates:
                    fix_date_prefixes(input_path, skips, date_form)
                for directory in _directories(input_path,
                                              deepest_first=False):
                    rename_siblings_until_stable(directory, "files",
                                                 fragments_file, skips)

        # The best folder/front/cover image in each folder, renamed to the name
        # the coverName setting gives it - "folder.<ext>" by default, none at
        # all when the setting is empty. Independent of -n, -d and -y.
        if cover_name:
            log("Normalising cover art to %s.<ext> (all levels)" % cover_name)
        else:
            log("Cover art keeps the name it came in under (all levels)")
        for directory in _directories(input_path, deepest_first=False):
            if not cover_name:
                # Nothing to rename: the selection is the caller's business,
                # and a folder that keeps its cover under its own name is not
                # an event to log.
                continue
            # The selection is settled before the rename: once the winner is
            # called folder.<ext>, "folder" is in its own name and the count of
            # what it won against is gone.
            choice = cover.cover_choice(directory)
            renamed = cover.rename_cover_to_folder(directory, skips, cover_name)
            if renamed:
                log(renamed)
                runlog.detail('    the largest of the %d with "%s" in the name'
                              % (choice.candidates, choice.word))

        # After the name cleaning, so the "YYYYMMDD ..." prefixes are already in
        # their final form.
        if sort_into_years:
            sort_files_into_year_folders(input_path, skips)

        # Last, so a folder emptied by moving its files elsewhere is caught too.
        remove_empty_subfolders(input_path)

        safety.print_run_footer()

        if simulation:
            simulation.finish()

        log('Done cleaning folder structure in "%s"'
            % (simulation.original if simulation else original_input))
    finally:
        if simulation:
            simulation.clean_up()
    return 0


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
