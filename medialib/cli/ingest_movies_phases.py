"""ingest-movies's single-phase sweeps that need nothing of a full run: -O
tagging (and -i, which reads its filled-in list back), -O backups, -O roles
and -O chapters, each one phase over the whole tree below each folder given.

None of them builds the state a full ingest carries - no RAM scratch, no
whisper, no :class:`~medialib.cli.ingest_movies_run.Run` - so they live apart
from the phase sequence, which only dispatches to them. The sweeps that do
build one, or lean on the run's own tool probes (layout, ocr, subtitles,
commentary and extras-chapters), stay beside it in
:mod:`medialib.cli.ingest_movies_run`; -O names is the commentary naming's
and -O plex the Plex comparison's.

Here too is what the sweeps share with the full run and with the commentary
naming (:mod:`medialib.cli.ingest_movies_commentary`): the lists a run leaves
under logs/, how a sweep that dry-runs by default says what it found, and the
queue that writes what a paced lookup has prepared while the lookup goes on to
the next film.
"""

import json
import os
import shutil
import sys
import tempfile

from medialib import commands
from medialib.cli import ingest_movies_convert as convertphase
from medialib.cli import ingest_movies_mux as muxphase
from medialib.cli.ingest_movies import log
from medialib.lib import (
    aieditions,
    aifilmyear,
    ailistproposals,
    aitmdb,
    chapterdb,
    errorlog,
    filmrecord,
    imdbdata,
    modelmeter,
    overwrite,
    runlog,
    safety,
    tmdblookup,
    tmdbworklists,
    tooldeps,
    workerpool,
)

# Every file this command leaves behind about a run goes in one folder of its
# own under logs/ in the medialib data directory, and not in the library: a run over the
# library deletes stray .txt files as junk, and these are worklists rather than
# part of the collection.
LOGS = "ingest-movies"

# Where the films TMDb could not identify are listed when -i named no file of
# its own. One file per folder given, named after it, because the lists are
# worked through by hand: two libraries' unnamed films in one file would be a
# worklist nobody could tell apart, and each folder overwriting the last one's
# file would be worse.
UNMATCHED_LIST = os.path.join(LOGS, "ingest-movies-unmatched-%s.tsv")

# And the folders holding more than one film, which no id can settle - named
# the same way and for the same reason.
AMBIGUOUS_LIST = os.path.join(LOGS, "ingest-movies-ambiguous-%s.txt")

# And what a dry run WOULD have renamed. A library of any size prints thousands
# of those lines, and a file is where they can be read through rather than
# scrolled past.
RENAMES_LIST = os.path.join(LOGS, "ingest-movies-renames-%s.txt")

# And how close the folders in the first two lists came - what TMDb was asked,
# what it offered, and why none of it was certain. A dry run only: it is what
# says whether the two lists above are the right length, and the answer is only
# worth having before anything has been renamed.
NEAR_MISS_LIST = os.path.join(LOGS, "ingest-movies-nearmisses-%s.txt")

# And the folders holding one film under several of its own titles, which is
# the one outcome nothing else records: no name changed, so the rename list is
# silent about them, and they are not a problem, so the other two are too.
ALIAS_LIST = os.path.join(LOGS, "ingest-movies-othertitles-%s.txt")

# And the renames held back because their target was already there - per folder,
# like the rest, since the fix for each is made in that folder.
CONFLICTS_LIST = os.path.join(LOGS, "ingest-movies-conflicts-%s.txt")

# And the films kept in more than one folder. One file for the whole run rather
# than one per folder: the two copies are as likely to be in two of the folders
# given as in one.
DUPLICATES_LIST = os.path.join(LOGS, "ingest-movies-duplicates.txt")

# And the subtitles a -s run found out of step with their film, or could not
# test at all: the worklist of a dry run, and under -w the record of what was
# deleted.
SUBTITLES_LIST = os.path.join(LOGS, "ingest-movies-subtitles-%s.txt")

# And the films a -sw run has finished, by id, which every -s run after it
# skips: the ffsubsync passes are what a run over a library spends its hours
# on. One file for every folder, appended to rather than replaced - a film is
# known by its id however it has since been moved or renamed.
SUBTITLES_DONE = os.path.join(LOGS, "ingest-movies-subtitles-done.txt")

# And the (old) originals a -d run kept because the improved copy failed its
# check, with the reason: the worklist of a dry run, and under -w the record
# of what was not dropped.
BACKUPS_LIST = os.path.join(LOGS, "ingest-movies-backups-%s.txt")

# And the commentary tracks a -n run named, or would name, and the films it
# left alone with the reason for each.
COMMENTARY_NAMES_LIST = os.path.join(LOGS,
                                     "ingest-movies-commentarynames-%s.txt")

# And the two lists of a -a run, one for the whole run rather than per folder.
COMMENTARY_ORPHANS_LIST = os.path.join(LOGS, "commentaryOrphans.txt")
UNFIXED_MOVIES_LIST = os.path.join(LOGS, "unfixedMovies.txt")


def _tag_lists(id_list: bool, write: bool) -> tuple[tuple, tuple]:
    """The lists a -t or -i run can write: (per folder, for the whole run).
    Under -i only the conflicts and duplicates, and the near misses only on a
    dry run - the same choices :func:`_tags_only` makes."""
    if id_list:
        return (CONFLICTS_LIST,), (DUPLICATES_LIST,)
    per_folder = (CONFLICTS_LIST, UNMATCHED_LIST, AMBIGUOUS_LIST, RENAMES_LIST,
                  ALIAS_LIST) + (() if write else (NEAR_MISS_LIST,))
    return per_folder, (DUPLICATES_LIST,)


def _may_overwrite(script_dir: str, names: list, per_folder: tuple,
                   shared: tuple = ()) -> bool:
    """Asked before a phase that writes lists runs at all: whether the ones an
    earlier run left for these folders may be replaced."""
    return overwrite.confirm_overwrite(
        [commands.logs_file(script_dir, pattern % name)
         for name in names for pattern in per_folder]
        + [commands.logs_file(script_dir, path) for path in shared])


def _preview_log(write: bool):
    """How a mode that dry-runs by default says what it found: a dry run's
    account of what it would change is its result, so -q leaves it standing;
    under -w it is a run's progress like any other."""
    if write or runlog.verbosity() >= runlog.NORMAL:
        return log
    return runlog.result


def _tags_only(program: str, script_dir: str, roots: list, names: list,
               write: bool, id_list: str) -> int:
    """The naming phase on its own: the id, the editions and a split film's
    stacking token, and not one thing else.

    A dry run unless asked otherwise, because this is the phase whose whole
    effect is the names - there is no output to inspect afterwards and compare,
    only the library it already renamed. Everything the full run sets up first -
    the RAM scratch, the whisper model, the ffmpeg it picked - belongs to work
    this mode does not do, so none of it is built.

    Two modes share this, and what they write is what tells them apart. -t is
    the pass that has nothing to go on but TMDb: it tags what it can and writes
    down everything it could not, one set of lists per folder, for someone to
    read and fill in. -i is the pass that reads a filled-in list back, and it
    writes none of those lists - they are -t's, and a run that rewrote them
    from a partial answer would lose the question. The conflicts and the
    duplicates are written by both, being a record of the run and not a
    question. What -i shows is what those hand-written ids would do, on
    screen, and -iw is what carries it out.

    Under -t every folder given is tagged in turn, each with a list of its own
    named after it. Under -i the one file someone named holds them all and is
    read once for every folder.
    """
    log = _preview_log(write)
    # First, being about what was typed rather than about the environment: a -i
    # file that cannot be read STOPS the run, the way a -f one does. Read as an
    # empty list it would throw away every id in the file someone meant and put
    # the whole library back through the lookups that already failed on it,
    # which is the one outcome -i exists to avoid.
    blank: list = []
    ids = tmdbworklists.read_id_list(id_list, blank) if id_list else {}
    if ids is None:
        sys.stderr.write('The id list "%s" cannot be read.\nNothing was '
                         "changed.\n" % id_list)
        return 1

    if not os.environ.get("tmdbApiKey"):
        sys.stderr.write("tmdbApiKey is not set, so there is nothing to tag "
                         "with.\n")
        return 1
    if tooldeps.require_tools(program, ["curl"]):
        return 1

    if id_list:
        log("Read %d hand-written id(s) from %s" % (len(ids), id_list)
            + (", and %d row(s) still blank" % len(blank) if blank else ""))

    long_names = tmdblookup.LongNames()
    imdb = imdbdata.prepare(imdbdata.directory(script_dir), log)
    log("Phase: tagging movies with IMDb ids (Plex/Jellyfin naming)"
        + ("" if write else " - DRY RUN, nothing will be renamed"))
    # Every folder's unnamed films together, for the one file -i named. Only
    # that mode collects them: without -i each folder's are written as its own
    # folder is finished.
    shared: list = []
    shared_suggestions: dict = {}
    # Every film folder the walk considered, across all the folders given: a row
    # in the id list is checked against the whole run rather than against each
    # folder in turn, or the one that named a film in the second library would
    # be called missing by the first.
    seen: set | None = set() if id_list else None
    # Every folder's id across all the folders given, since the same film kept
    # twice is as likely to be on two disks as in two corners of one.
    tagged: dict = {}
    proposal_reasons: list[ailistproposals.Reason] = []
    editions_tally = modelmeter.Tally()
    editions_spans = modelmeter.Spans()
    model_meter = (modelmeter.Spans(), modelmeter.Tally())
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as meter_dir:
        film_year_meter = os.path.join(meter_dir, "filmYearMeter")
        for root, name in zip(roots, names, strict=True):
            if len(roots) > 1:
                log('Tagging "%s"' % root)
            unmatched: list = []
            suggestions: dict = {}
            ambiguous: list | None = None if id_list else []
            planned: list | None = None if id_list else []
            alias_titles: list | None = None if id_list else []
            near_misses: list | None = None if id_list or write else []
            skips = safety.RunSkipLog()
            # Recursive here and only here: this mode is pointed at a library, where
            # a full ingest is pointed at the folder that holds the films.
            tmdblookup.tag_plex_ids(root, log, skips, dry_run=not write, ids=ids,
                                    unmatched=unmatched, recursive=True,
                                    ambiguous=ambiguous, planned=planned,
                                    near_misses=near_misses,
                                    aliases=alias_titles, seen=seen,
                                    skip=set(blank), long_names=long_names,
                                    imdb=imdb, tagged=tagged,
                                    suggestions=suggestions,
                                    model_meter=model_meter,
                                    meter_file=film_year_meter)
            # Under -i as well: this is not one of -t's worklists but a record of
            # what the run did, and a -iw run refuses renames like any other.
            if skips.skips:
                listing = commands.logs_file(script_dir, CONFLICTS_LIST % name)
                if tmdbworklists.write_conflict_list(listing, skips.skips, root, log):
                    log('%d rename(s) in "%s" were held back, the name already '
                        'taken - listed in "%s"' % (len(skips.skips), root, listing))
            if id_list:
                shared += unmatched
                shared_suggestions.update(suggestions)
                continue
            if unmatched:
                listing = commands.logs_file(script_dir, UNMATCHED_LIST % name)
                if tmdbworklists.write_id_list(listing, unmatched, None, log,
                                               suggestions=suggestions):
                    suggested = sum(1 for one in unmatched if one in suggestions)
                    if suggested:
                        log('%d film(s) in "%s" could not be identified (%d with '
                            'model suggestions) - listed in "%s" to review and '
                            'fill in' % (len(unmatched), root, suggested, listing))
                    else:
                        log('%d film(s) in "%s" could not be identified - listed '
                            'in "%s" to fill in by hand'
                            % (len(unmatched), root, listing))
            if ambiguous:
                suggestions = aieditions.suggest_for_ambiguous(
                    ambiguous, log=log, tally=editions_tally,
                    spans=editions_spans)
                listing = commands.logs_file(script_dir, AMBIGUOUS_LIST % name)
                if tmdbworklists.write_ambiguous_list(
                        listing, ambiguous, root, log, suggestions=suggestions):
                    log('%d folder(s) in "%s" hold more than one film - listed in '
                        '"%s"' % (len(ambiguous), root, listing))
            if planned:
                listing = commands.logs_file(script_dir, RENAMES_LIST % name)
                if tmdbworklists.write_rename_list(listing, planned, root, log):
                    log('%d rename(s) in "%s" would be made - listed in "%s"'
                        % (len(planned), root, listing))
            if alias_titles:
                listing = commands.logs_file(script_dir, ALIAS_LIST % name)
                if tmdbworklists.write_alias_list(listing, alias_titles, root, log):
                    log('%d folder(s) in "%s" hold one film under several of its '
                        'titles - listed in "%s"'
                        % (len(alias_titles), root, listing))
            if near_misses:
                listing = commands.logs_file(script_dir, NEAR_MISS_LIST % name)
                if tmdbworklists.write_near_miss_list(listing, near_misses, root, log):
                    log('%d folder(s) in "%s" were left alone - what was asked and '
                        'what came back is in "%s"'
                        % (len(near_misses), root, listing))
            proposal_reasons.extend(ailistproposals.reasons_from_tagging(
                unmatched=unmatched,
                ambiguous=ambiguous or (),
                near_misses=near_misses or (),
                skips=skips.skips,
                root=root,
            ))

        year_spans, year_tally = modelmeter.gathered(film_year_meter)
    if year_tally.requests > 1:
        log("Undated folder year model: "
            + modelmeter.rate_line(aifilmyear.PURPOSE, year_spans.seconds,
                                   year_tally))

    _report_long_names(long_names)
    if editions_tally.requests:
        log("Ambiguous-editions model over the run: "
            + modelmeter.rate_line("all", editions_spans.seconds,
                                   editions_tally))
    duplicates = tmdblookup.duplicate_films(tagged)
    if duplicates:
        listing = commands.logs_file(script_dir, DUPLICATES_LIST)
        if tmdbworklists.write_duplicate_list(listing, duplicates, log):
            log('WARNING: %d film(s) are kept in more than one folder - listed '
                'in "%s"' % (len(duplicates), listing))

    # A row someone filled in that names no folder here. Said per row, and the
    # run carries on to the next: the other ids are somebody's afternoon of
    # looking things up, and one stale line is not a reason to drop them. A row
    # still BLANK is not this - those are simply the ones still to do.
    stale = sorted(set(ids) - (seen or set())) if id_list else []
    if stale:
        sys.stderr.write(
            "\nERROR: %d row(s) in %s carry an id but name no film folder "
            "that is here.\nThe id was not applied to anything. Check the "
            "name against the library, or\ndrop the row:\n"
            % (len(stale), id_list))
        for base in stale:
            sys.stderr.write('  "%s"\t%s\n' % (base, ids[base]))
        errorlog.record("error", "%d row(s) in %s carry an id but name no film "
                        "folder that is here: %s"
                        % (len(stale), id_list, ", ".join(stale[:20])),
                        files=[id_list], stack=False)

    # The ids already in the file are written back beside what is still unnamed:
    # they are the only record anywhere of a lookup someone did by hand, and
    # dropping them would un-identify the film on the very next run. Only -iw
    # rewrites it, because -i is read while the file is being filled in and a
    # dry run has no business editing the document it was handed.
    if id_list and write:
        if tmdbworklists.write_id_list(id_list, shared, ids, log,
                                       suggestions=shared_suggestions) and shared:
            log('%d film(s) could not be identified - listed in "%s" to fill '
                "in by hand" % (len(shared), id_list))

    # Once, at the end, rather than a line per film: a row left blank was never
    # asked about, so there is nothing per film to say about it.
    if id_list:
        unasked = len(set(blank) & (seen or set()))
        if unasked:
            log("%d film(s) had no id filled in and were not asked about"
                % unasked)

    if proposal_reasons:
        ailistproposals.propose(proposal_reasons, script_dir, log=log)
    if model_meter[1].requests > 1:
        log("Model time over the run (film identify):\n    %s"
            % modelmeter.rate_line(aitmdb.PURPOSE, model_meter[0].seconds,
                                   model_meter[1]))

    if not write:
        log("Dry run: nothing was renamed. Pass -w to carry these out.")
    return 0


def _drop_backups(program: str, script_dir: str, roots: list, names: list,
                  write: bool, kept: tuple, items=None,
                  backups_list: str = "") -> int:
    """The drop-backups sweep: the "(old)" originals kept beside the improved
    copies, asked the three things the copy was asked by, and dropped where it
    stands up to them.

    A dry run unless -w: the answer for each original is the check's - dropped
    or not, and why not. With -w the copy that passes is tagged first, so a
    later run does not remux the film again, and only then is the original
    dropped: a tag that cannot be written keeps the original, since it is what
    would then stand in for it.

    ``items`` and ``backups_list`` are another command's walker and list
    (ingest-series'), where it runs this sweep over its own files.
    """
    tools = ["mkvmerge", "ffprobe"] + (["mkvpropedit"] if write else [])
    if tooldeps.require_tools(program, tools):
        return 1
    log = _preview_log(write)
    dropped = 0
    held_back = 0
    for root, name in zip(roots, names, strict=True):
        log('Phase: checking the "(old)" originals kept beside the improved '
            'copies in "%s"' % root
            + ("" if write else " - DRY RUN, nothing will be changed"))
        held: list = []
        candidates = convertphase.drop_candidates([root], items)
        if not candidates:
            log("  No (old) original kept beside an improved copy")
        for movie, old in candidates:
            place = "./" + os.path.relpath(old, root)
            reason = convertphase.backup_is_whole(movie, old, kept)
            if not reason and write:
                failure = convertphase.mark_ingested(movie)
                if failure:
                    reason = "the ingested tag could not be written: " + failure
            if reason:
                log("  %s - %s, %s"
                    % (place, "kept" if write else "would be kept", reason))
                held.append((place, reason))
                held_back += 1
            else:
                if write:
                    safety.remove_quietly(old)
                log("  %s - %s" % (place, "dropped" if write
                                   else "would be dropped"))
                dropped += 1
        _write_backup_list(commands.logs_file(script_dir, (backups_list
                                                           or BACKUPS_LIST)
                                              % name),
                           root, held, write)
        safety.exit_if_aborted()
    if not write:
        if dropped:
            log("Dry run: nothing was changed. Pass -w to drop the %d "
                "original%s." % (dropped, "s" if dropped != 1 else ""))
        return 0
    if dropped and held_back:
        log("Dropped %d (old) original%s; %d kept, the copy failing its "
            "check." % (dropped, "s" if dropped != 1 else "", held_back))
    elif dropped:
        log("Dropped %d (old) original%s."
            % (dropped, "s" if dropped != 1 else ""))
    elif held_back:
        log("No (old) original dropped: %d kept, the copy failing its check."
            % held_back)
    return 0


def _write_backup_list(listing: str, root: str, held: list,
                       write: bool) -> None:
    """The (old) originals one folder kept because the improved copy failed
    its check, with the reason. A folder that dropped everything, or had
    nothing to check, leaves no list - and removes the one an earlier run left,
    which would otherwise read as still standing."""
    if not held:
        try:
            os.remove(listing)
        except OSError:
            pass
        return
    with open(listing, "w", encoding="utf-8") as handle:
        handle.write("# %s, the copy failing its check:\n"
                     % ("Kept" if write else "Would be kept"))
        for place, reason in held:
            handle.write(place + "\n")
            handle.write("    " + reason + "\n")
    log('%d (old) original(s) in "%s" %s - listed in "%s"'
        % (len(held), root, "kept" if write else "would be kept", listing))


def _roles_only(program: str, roots: list) -> int:
    """The subtitle roles phase on its own: every subtitle of every film below
    each folder given measured, and its forced and SDH flags put right where
    the file says otherwise, in place with mkvpropedit. No other flag, name or
    title is touched."""
    if tooldeps.require_tools(program, ["mkvmerge", "mkvpropedit",
                                        "mkvextract", "ffprobe", "mediainfo"]):
        return 1
    changed = 0
    for root in roots:
        log('Phase: measuring the subtitle roles of the films in "%s"' % root)
        changed += muxphase.update_roles(root)
        safety.exit_if_aborted()
    log("Subtitle roles: %d film(s) had flags put right" % changed)
    return 0


def _chapters_only(program: str, roots: list) -> int:
    """The chapter phase on its own: every tagged film under each folder given
    that has no chapters, or numbered ones a named set can replace, looked up
    in the ChapterDB archive and written in place."""
    if tooldeps.require_tools(program, ["ffprobe", "curl", "mkvpropedit"]):
        return 1
    totals: dict = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as scratch:
        safety.init_abort_flag(os.path.join(scratch, "abortRequested"))
        safety.trap_run_abort()
        meter_file = os.path.join(scratch, "chapterdb-model.jsonl")
        for root in roots:
            log('Phase: looking up chapters for the films in "%s"' % root)
            for verdict, films in _queued_chapters(root, meter_file).items():
                totals[verdict] = totals.get(verdict, 0) + len(films)
            safety.exit_if_aborted()
        _report_chapters(totals)
        spans, tally = modelmeter.gathered(meter_file)
        if tally.requests > 1:
            log("Chapter model over the run: "
                + modelmeter.rate_line("all", spans.seconds, tally))
    return 0


def _queued_chapters(root: str, meter_file: str = "") -> dict:
    """One folder's chapters, looked up and written at once: the lookup,
    paced to the archive, is the producer of a queue of prepared items, and
    each film it has found a set for is written by a worker while it goes on
    to the next - so the lookup, which is what the run waits for, never
    waits for a write."""
    outcome = chapterdb.empty_outcome()
    found: list = []

    def prepared():
        items = (chapterdb.findings(root, log, meter_file=meter_file)
                 if meter_file else chapterdb.findings(root, log))
        for movie, verdict, existing, chosen in items:
            if verdict != "found":
                outcome[verdict].append(movie)
                continue
            found.append(movie)
            yield movie, (movie, existing, chosen)

    verdicts = _apply_as_prepared(prepared(), _write_chapter_set)
    for movie, verdict in zip(found, verdicts, strict=True):
        outcome[verdict or "failed"].append(movie)
    return outcome


def _write_chapter_set(work: tuple) -> str:
    movie, existing, chosen = work
    return chapterdb.apply_set(movie, existing, chosen, log)


# How each verdict of the chapter lookup is counted in its closing line.
_CHAPTER_VERDICTS = (("added", "given chapters"),
                     ("replaced", "had numbered ones replaced"),
                     ("kept", "already named"),
                     ("unmatched", "with no set that fits"),
                     ("untagged", "untagged"), ("failed", "failed"))


def _report_chapters(totals: dict) -> None:
    """The chapter lookup's closing count: only the verdicts some film came
    to, and a run that found no film at all says that rather than six
    zeros."""
    parts = [(totals[verdict], said)
             for verdict, said in _CHAPTER_VERDICTS if totals.get(verdict)]
    if not parts:
        log("Chapters: no film found")
        return
    log("Chapters: " + ", ".join(
        ("%d film(s) %s" if index == 0 else "%d %s") % part
        for index, part in enumerate(parts)))


# The workers carrying out what a paced lookup has prepared. One is plenty: a
# rename or a chapter write takes a moment, the lookup seconds a film. The
# buffer is kept generous so a run of films the lookup settles from its kept
# pages never has it wait on the worker.
APPLY_JOBS = 1
APPLY_BUFFER_FACTOR = 8


def _apply_as_prepared(prepared, target) -> list:
    """Every ``(label, work)`` the ``prepared`` generator yields handed to
    ``target`` in a worker, while the generator goes on preparing the next -
    the queue, with the preparation as its producer. ``target``'s
    answers come back in the order prepared, None for one whose worker never
    answered: it was stopped, or died. Each label is the film the worker
    writes to, and what this process read of it is forgotten."""
    results = tempfile.mkdtemp(prefix="ingest-movies-results-")
    count = [0]
    labels: list = []

    def items():
        for label, work in prepared:
            count[0] += 1
            labels.append(label)
            yield (label, count[0] - 1, work, results), 1

    try:
        try:
            workerpool.run(items(), APPLY_JOBS, _in_apply_worker,
                           lambda item: (target, item), prepared=True,
                           buffer_factor=APPLY_BUFFER_FACTOR, log=log)
        finally:
            for label in labels:
                filmrecord.forget(label)
        answers: list = []
        for index in range(count[0]):
            try:
                with open(os.path.join(results, "%d.json" % index),
                          encoding="utf-8") as handle:
                    answers.append(json.load(handle))
            except (OSError, ValueError):
                answers.append(None)
        return answers
    finally:
        shutil.rmtree(results, ignore_errors=True)


def _in_apply_worker(target, item: tuple) -> None:
    """One prepared item carried out, in a worker PROCESS, its answer left
    where :func:`_apply_as_prepared` reads it back."""
    safety.trap_worker_abort()
    _label, index, work, results = item
    answer = target(work)
    path = os.path.join(results, "%d.json" % index)
    with open(path + ".part", "w", encoding="utf-8") as handle:
        json.dump(answer, handle)
    os.replace(path + ".part", path)


def _report_long_names(long_names: tmdblookup.LongNames) -> None:
    """The file name limit's closing lines on stderr. Its WARNING section - names
    cut to fit, the rename still made - is left out under -q; its ERROR section -
    folders left unrenamed - never is."""
    warning = False
    refused: list[str] = []
    for line in long_names.report():
        # A section opens on an unindented line; the lines under it are indented.
        if not line.startswith(" "):
            warning = line.startswith("WARNING:")
        if warning:
            runlog.say(line + "\n", sys.stderr)
        else:
            sys.stderr.write(line + "\n")
            refused.append(line)
    if refused:
        errorlog.record("error", refused[0][len("ERROR: "):],
                        files=[folder for folder, _name, _why in long_names.refused],
                        stack=False)
