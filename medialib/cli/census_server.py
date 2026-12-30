"""The media-server half of content-census: what the run does once -p has
said the arguments name libraries on a server rather than folders on disks.

The shape mirrors the disk census and the reasons differ. There is no walk
here and no worker per path: one library is a handful of requests to a
server that already knows where every file lies, however many drives that
spans, so the run is one process reading one library after another. Which
server it is - Plex or Jellyfin - is the ``mediaServer`` setting's answer,
exactly as every other command's is, and the two clients answer the same
three readers (:meth:`mediaserver.MediaServer.libraries` and friends) in
their own tongues. What IS kept from the disk half is everything about not
lying: reports staged in the scratch and moved into place only when whole,
the interrupt writing what was read rather than throwing it away, refusals
that change nothing, and the same -o, -t, -b and -a meanings as a folder
run - with -a the one thing a server run gets cheaper at, since the verdicts
are made from what the server states and cost no decode of a single
picture.

No viewing statistics are read or written anywhere in this mode: the
readers ask what a library HOLDS, and no play history is asked for at all.
"""

import os
import sys

from medialib.cli import census_run
from medialib.lib import (
    census,
    censusplex,
    clioptions,
    mediaserver,
    ramscratch,
    runcontext,
    runlog,
    safety,
    tooldeps,
)
from medialib.lib.runlog import log

# The kind of library each pipeline counts, and the report its unique works
# go into: a film library's works are films, a show library's are shows.
_ENTITY = {"movie": "movies", "show": "shows"}

# The disk census's own refusal, so one caller catches one thing.
Refusal = census_run.Refusal


def _report_name(title: str, key: str) -> str:
    """What a library's reports are named after: its title, capitalised the
    way a folder's name would be. A title holding a path separator is turned
    into a dash rather than a directory that is not there, and a title too
    bare to name anything falls back to the section's key."""
    name = (title or "").strip().replace("/", "-").replace("\\", "-")
    if not name.strip(" -"):
        name = "Section%s" % key
    return census_run._capitalise(name)


def resolve_libraries(arguments, listed, display):
    """Every library named, as (section key, title, kind, report name), each
    checked against what the server actually holds before anything is read -
    so a typo in the second of three names is found now rather than after
    the first has been counted.

    ``listed`` is the server's own shelf: (key, title, type) per library,
    ``display`` the server's name for its refusals. A name is a title in any
    case, or a section key where the name is that number. Two names for one
    library are one library; two libraries whose reports would be named the
    same are refused, naming both, for the same reason the disk census
    refuses two folders of one name.
    """
    found: list = []
    names: dict = {}
    for argument in arguments:
        match = next(((key, title, kind) for key, title, kind in listed
                      if argument == key
                      or argument.strip().casefold() == title.casefold()),
                     None)
        if match is None:
            shelves = ", ".join('"%s"' % title for _key, title, _kind
                                in listed) or "none"
            raise Refusal(
                '\nError: no %s library on the server answers to "%s".\n'
                "It holds: %s.\nNothing was changed.\n"
                % (display, argument, shelves))
        key, title, kind = match
        if kind not in _ENTITY:
            raise Refusal(
                '\nError: the %s library "%s" is a %s library.\n'
                "This census counts movie and show libraries. Nothing was "
                "changed.\n" % (display, title, kind or "unknown"))
        if any(key == seen for seen, _t, _k, _n in found):
            log('Ignoring "%s": that library is already being censused'
                % argument)
            continue
        report_name = _report_name(title, key)
        clash = names.get(report_name.casefold())
        if clash is not None:
            raise Refusal(
                '\nError: two of the %s libraries named would both be '
                'reported as\n"%s":\n  %s\n  %s\n'
                "Their reports would be named the same, and a library is "
                "known by its\nreport name from here on. Census them in "
                "separate runs. Nothing was "
                "changed.\n" % (display, report_name, clash, title))
        names[report_name.casefold()] = title
        found.append((key, title, kind, report_name))
    if not found:
        raise Refusal("\nError: no library named.\nNothing was changed.\n")
    return found


def _read_extras(server, parents, progress):
    """The extras attached to each of ``parents``, in the order read, as
    {parent rating key: [LibraryExtra]}. An interrupt stops the pass between
    two parents: what was read is kept, and the run says so - the rows built
    from it count the extras up to that point, and nothing more."""
    extras_by_parent: dict = {}
    total = len(parents)
    for index, (key, title) in enumerate(parents, 1):
        if safety.abort_requested():
            break
        progress(index, total, 'the extras of "%s"' % title)
        try:
            found = server.item_extras(key)
        except mediaserver.MediaServerError as error:
            log('  WARNING: the extras of "%s" could not be read (%s)'
                % (title, error))
            continue
        if found:
            extras_by_parent[key] = found
    return extras_by_parent


def _written_report(scratch, state, content, report_name, rows, separator,
                    out_dir):
    """One report, staged in the scratch and moved into place only once it
    is whole - the disk census's own rule, so an interrupted or failed run
    never leaves a half-written report beside a library. Returns the path
    written."""
    report = os.path.join(out_dir, "%s%s.%s" % (content, report_name,
                                                state.extension))
    if os.path.exists(report):
        log("Replacing the existing %s" % os.path.basename(report))
    staged = os.path.join(scratch, "%s.%s.report" % (state.index, content))
    with open(staged, "w") as out:
        out.write((census.columns(content, separator) or "") + "\n")
        out.writelines(rows)
    failure = safety.put_in_place(staged, report)
    if failure:
        raise OSError("%s could not be written: %s" % (report, failure))
    log('Wrote %d %s row(s) to "%s"' % (len(rows), content, report))
    return report


class _State:
    """What one run carries between its libraries: which server it is
    talking to, where the reports go, what format they are in, and what has
    been learned so far."""

    def __init__(self, display, out_dir, separator, extension, scratch):
        self.display = display
        self.out_dir = out_dir
        self.separator = separator
        self.extension = extension
        self.scratch = scratch
        self.reports = []
        self.written = 0
        self.sanitised = False
        self.failed = False
        self.index = 0


def _count_library(server, library, state, progress):
    """One library of the server: read, counted, reported. Returns whether
    it wrote anything, and leaves the run's totals in ``state``."""
    key, title, kind, report_name = library
    state.index += 1
    log('Censusing the %s library "%s"' % (state.display, title))
    try:
        items = server.library_items(key, kind)
    except mediaserver.MediaServerError as error:
        log('WARNING: the %s library "%s" could not be read (%s) - skipped'
            % (state.display, title, error))
        state.failed = True
        return False
    if not items:
        log('The %s library "%s" holds nothing to count'
            % (state.display, title))
        return False

    listed_words = "films" if kind == "movie" else "shows and episodes"
    log("  %d %s listed" % (len(items), listed_words))

    parents = [(item.rating_key, item.title) for item in items]
    extras_by_parent = censusplex.dedupe_extras(
        _read_extras(server, parents, progress),
        [item.rating_key for item in items])

    # --- the rows ---------------------------------------------------------
    video_rows = []
    fileless = 0
    for item in items:
        for media in item.media:
            for part in media.parts:
                if not part.file:
                    fileless += 1
                    continue
                row = censusplex.video_row(part, media, state.separator)
                video_rows.append((part.file, row))
                if getattr(row, "sanitised", False):
                    state.sanitised = True
    if fileless:
        log("  WARNING: %d file(s) the server lists without a path were "
            "left out" % fileless)

    # One list of works however the library kinds itself - films or shows -
    # and the rows they render to.
    tallies: list
    rows: list
    if kind == "movie":
        tallies = censusplex.group_films(
            [item for item in items if item.kind == "movie"],
            extras_by_parent)
        rows = [censusplex.film_row(tally, state.separator)
                for tally in tallies]
    else:
        tallies = censusplex.group_shows(items, extras_by_parent)
        rows = [censusplex.show_row(tally, state.separator)
                for tally in tallies]
    for row in rows:
        if getattr(row, "sanitised", False):
            state.sanitised = True

    pairs: list = []
    for tally in tallies:
        parent = censusplex.ExtraParent(tally.rating_key, tally.title,
                                        tally.year,
                                        "movie" if kind == "movie" else "show")
        pairs.extend((parent, extra) for extra in tally.extras)
    extra_rows_list = censusplex.extra_rows(pairs, state.separator)
    for row in extra_rows_list:
        if getattr(row, "sanitised", False):
            state.sanitised = True

    # --- the reports --------------------------------------------------------
    # Staged in the scratch and moved into place one at a time. A report
    # that cannot be written costs this library and the run's status, not a
    # stack trace over a finished count: there is no worker pool here to
    # reap it, the way the disk run's has.
    written = 0
    trouble = ""
    try:
        if video_rows:
            ordered = [row + "\n" for _path, row in
                       sorted(video_rows, key=lambda pair: os.fsencode(pair[0]))]
            state.reports.append(_written_report(
                state.scratch, state, "video", report_name, ordered,
                state.separator, state.out_dir))
            written += 1
        if rows:
            state.reports.append(_written_report(
                state.scratch, state, _ENTITY[kind], report_name,
                [row + "\n" for row in rows], state.separator, state.out_dir))
            written += 1
        if extra_rows_list:
            state.reports.append(_written_report(
                state.scratch, state, "extras", report_name,
                [row + "\n" for row in extra_rows_list], state.separator,
                state.out_dir))
            written += 1
    except OSError as error:
        trouble = str(error)
    state.written += written
    if trouble:
        log('WARNING: the reports of the %s library "%s" could not be '
            "written\n         (%s) - %d report(s) landed anyway"
            % (state.display, title, trouble, written))
        state.failed = True
        return written > 0

    held = sum(tally.file_count for tally in tallies)
    copies = sum(getattr(tally, "editions", 0) + tally.duplicates
                 for tally in tallies)
    extras = sum(len(tally.extras) for tally in tallies)
    word = "film" if kind == "movie" else "show"
    log('Counted %d unique %s(s), held in %d file(s), with %d extra(s) - '
        "into %d report(s)" % (len(tallies), word, held, extras, written))
    if copies:
        log("  %d edition(s) and duplicate(s) among them" % copies)
    return written > 0


def run(arguments, depth, update, out_dir, run_bi, separator, extension,
        script_dir, program, adequacy=False):
    """Everything after the command line. Returns the process status."""
    if depth:
        raise Refusal(
            '\nError: -d takes the libraries from below folders, and a '
            "media-server library is\none library however its files lie "
            "across drives - -p names it outright.\nDrop -d, or census the "
            "disks with a plain content-census run.\nNothing was "
            "changed.\n")
    if update:
        raise Refusal(
            '\nError: -u keeps the rows of the files whose path and size on '
            "disk are\nunchanged, and a -p run never reads the disks - the "
            "server's listings are\nwhat is counted, and a rerun reads them "
            "again whole.\nNothing was changed.\n")
    if not arguments:
        raise Refusal("\nError: no library named.\n"
                      "Nothing was changed.\n")

    subject = "%s -p" % program
    if tooldeps.require_tools(subject, ["curl"]):
        return 1

    try:
        provider = mediaserver.provider()
    except clioptions.UsageError as error:
        raise Refusal("\nError: %s\nNothing was changed.\n" % error.message
                      ) from error
    server = provider.local()
    log("%s: reading the libraries at %s" % (provider.display, server.url))
    try:
        listed = server.libraries()
    except mediaserver.MediaServerError as error:
        raise Refusal(
            '\nError: the server at %s could not be asked (%s).\n%s.\n'
            "Nothing was changed.\n" % (server.url, error, provider.hint())
        ) from error
    libraries = resolve_libraries(arguments, listed, provider.display)

    # A library on a server has no folder of its own to write into, so
    # without -o the reports land in the working directory - checked for
    # writability by the same helper the disk run uses, which also remembers
    # any folder it had to make so the run can give it back again.
    home = os.path.realpath(os.getcwd())
    out_dirs, created_out_root = census_run.resolve_out_dirs([home], out_dir)
    out_dir = out_dirs[0]
    scratch = ""
    try:
        runcontext.settle("CENSUS_SEP", separator)
        runcontext.settle("CENSUS_ADEQUACY", "1" if adequacy else "")
        ramscratch.init_ram_base(os.environ.get("censusRamBase", ""))
        scratch, status = ramscratch.ram_scratch_dir("contentCensusServer")
        if status != 0 or not scratch:
            raise Refusal("\nError: no scratch directory could be made for "
                          "this run.\nNothing was changed.\n")
        safety.init_abort_flag(os.path.join(scratch, "abortRequested"))
        census_run._install_interrupt_handlers()

        def progress(count, total, label):
            runlog.say("[%d/%d] %s\n" % (count, total, label), sys.stderr)

        state = _State(provider.display, out_dir, separator, extension,
                       scratch)
        for library in libraries:
            if safety.abort_requested():
                break
            _count_library(server, library, state, progress)

        interrupted = safety.abort_requested()
        if interrupted:
            log("Interrupted - the reports hold what was read before the "
                "stop, and no cubes are built from them")
        _summarise(state, interrupted, run_bi, script_dir)
        if interrupted:
            return safety.INTERRUPTED_EXIT_STATUS
        if state.written == 0:
            runlog.error("No report was written: none of the %d librar%s "
                         "named could be counted."
                         % (len(libraries), "y" if len(libraries) == 1
                            else "ies"))
            return 1
        return 1 if state.failed else 0
    finally:
        census_run._cleanup(scratch, created_out_root)


def _summarise(state, interrupted, run_bi, script_dir):
    """What the run did, and the cubes -b asked for. The interrupt rules are
    the disk census's: an interrupted run builds none, because the reports
    hold only part of what was named and a cube says nothing about how
    complete the thing it was built from is."""
    if run_bi:
        census_run._build_cubes(state.reports, state.written, interrupted,
                                script_dir)
    if state.sanitised:
        log("Tab-separated output: a tab or line break inside a field was "
            "replaced by a space")
        log("in at least one row (a .tsv has no way to quote one). Use the "
            "default .csv to")
        log("keep such fields exactly as they are.")