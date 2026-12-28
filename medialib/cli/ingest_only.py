"""Generic single-phase ``-O`` sweep helpers shared by ``ingest-movies`` and
``ingest-series``.

Each helper implements one standalone phase over a list of library roots,
parameterized by the item walker, log list paths and domain hooks that differ
between films and shows, so neither command duplicates the sweep plumbing or
reaches into the other's ``-O`` implementations.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable

from medialib import commands
from medialib.cli import convert_video_chapters as chapterwork
from medialib.cli import ingest_movies as movierules
from medialib.cli import ingest_movies_convert as convertphase
from medialib.cli import ingest_movies_lanes as lanes
from medialib.cli import ingest_movies_mux as muxphase
from medialib.cli import ingest_movies_startup as startup
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.cli import ingest_plan
from medialib.lib import (
    aichapterdb,
    aicommentarynames,
    aidiscextras,
    aispeakernames,
    aisubtitleads,
    chapterdb,
    clioptions,
    commentarytranscription,
    donelog,
    ffmpegselect,
    filmrecord,
    instructions,
    keepparts,
    languages,
    llmroster,
    modelmeter,
    overwrite,
    phaselog,
    ramscratch,
    redo,
    runlog,
    safety,
    settings,
    subtitlefiles,
    subtitleocr,
    tmdblookup,
    tooldeps,
    workerpool,
)
from medialib.lib import whisper as whisper_lib

# The workers carrying out what a paced lookup has prepared. One is plenty: a
# rename or a chapter write takes a moment, the lookup seconds a film. The
# buffer is kept generous so a run of films the lookup settles from its kept
# pages never has it wait on the worker.
APPLY_JOBS = 1
APPLY_BUFFER_FACTOR = 8

# How each verdict of the chapter lookup is counted in its closing line.
_CHAPTER_VERDICTS = (("added", "given chapters"),
                     ("replaced", "had numbered ones replaced"),
                     ("redone", "had named ones replaced"),
                     ("kept", "already named"),
                     ("cuts", "holding several cuts"),
                     ("unmatched", "with no set that fits"),
                     ("untagged", "untagged"), ("failed", "failed"))


def settle_redo(declaration, result, program: str, script_dir: str,
                offered: tuple, records_subtitles: bool = True) -> bool:
    """-R read off the command line, for the run that follows: its
    :class:`redo.Redo` under the values' ``again``. False for one refused.
    ``records_subtitles`` is whether a full ingest passes over the subtitles
    recorded as done."""
    parts = redo.typed(declaration, result, offered)
    if parts is None:
        return False
    if redo.refuse(declaration, parts, redo.NAMES, "A" in result.given,
                   "needs -A: a model names the extras"):
        return False
    if "O" not in result.given:
        omitted = (result.values.get("omitPhases") or "chapters,subtitles"
                   if "o" in result.given else "").split(",")
        if redo.refuse(declaration, parts, redo.CHAPTERS,
                       "A" in result.given or "chapters" not in omitted,
                       "has nothing to do: -o leaves the chapters out") \
                or redo.refuse(
                    declaration, parts, redo.SUBTITLES, records_subtitles,
                    "needs -O subtitles: a full ingest tests every\nsubtitle "
                    "it finds") \
                or redo.refuse(
                    declaration, parts, redo.SUBTITLES,
                    "subtitles" not in omitted,
                    "has nothing to do: -o leaves the subtitles out"):
            return False
    result.values["redoParts"] = parts
    result.values["again"] = redo.Redo(
        program, script_dir, parts,
        (*result.positionals, result.values.get("onlyPhases") or "",
         "w" if result.values.get("writeTags") else ""))
    return True


def _speakers_named() -> bool:
    return (aispeakernames.enabled()
            and settings.switched_on(commentarytranscription.DIARIZE_VARIABLE)
            and bool(whisper_lib.diarize_token()))


# What the user's instructions (-P) steer in each phase, and whether its model
# is asked at all. The extras' chapters are not here: the check of their model
# says it for them.
STEERED: dict[str, tuple[llmroster.Task, Callable[[], bool]]] = {
    "layout": (llmroster.DISC_EXTRAS, aidiscextras.enabled),
    "commentary": (llmroster.SPEAKER_NAMES, _speakers_named),
    "names": (llmroster.COMMENTARY_NAMES, aicommentarynames.enabled),
    "chapters": (llmroster.CHAPTERDB_CHOOSE, aichapterdb.enabled),
}


def announce_instructions(phases: Iterable[str]) -> None:
    """Say, at the start of a run, what in ``phases`` its instructions are
    used for."""
    phases = set(phases)
    instructions.announce(task for phase, (task, asked) in STEERED.items()
                          if phase in phases and asked())


def announce_full_ingest(omit: Iterable[str]) -> None:
    """The same for a full ingest without the phases in ``omit``. What names
    the commentaries goes with the phase that transcribes them."""
    announce_instructions(
        phase for phase in STEERED
        if ("commentary" if phase == "names" else phase) not in omit)


def only_phases(declaration, result, program: str, script_dir: str,
                phase_rules, main_one, *, log=runlog.log) -> int:
    """``-O``: the single-phase sweeps it names, run one after the other in
    the order typed, stopping at the first that fails."""
    try:
        keepparts.parse(result.values["onlyPhases"], phase_rules.ONLY_PHASES,
                        flag="-O", word="phase")
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1
    phases = result.values["onlyPhases"].split(",")
    for letter, key in (("r", "convertRemuxes"), ("k", None), ("o", None)):
        if (letter in result.given if key is None
                else result.values.get(key)):
            clioptions.refuse_usage(
                declaration,
                "-O names the phases to run on their own, and -%s belongs to "
                "a full ingest.\nDrop one." % letter)
            return 1
    for phase in phases:
        if phase in phase_rules.ONLY_NEEDS_AI and "A" not in result.given:
            clioptions.refuse_usage(
                declaration, "-O %s asks a language model, and one is asked "
                "only under -A." % phase)
            return 1
    if clioptions.refuse_instructions(
            declaration, result, "A" in result.given
            and not {"extras-chapters", *STEERED}.isdisjoint(phases),
            "needs -A, and layout, commentary, names,\nchapters or "
            "extras-chapters among the phases named in -O"):
        return 1
    if redo.refuse(declaration, result.values.get("redoParts") or (),
                   redo.CHAPTERS,
                   "chapters" in phases or "extras-chapters" in phases,
                   "needs chapters or extras-chapters among the\nphases named "
                   "in -O") \
            or redo.refuse(declaration, result.values.get("redoParts") or (),
                           redo.NAMES, "layout" in phases,
                           "is about the extras' names, and needs layout\n"
                           "among the phases named in -O") \
            or redo.refuse(declaration, result.values.get("redoParts") or (),
                           redo.SUBTITLES, "subtitles" in phases,
                           "needs subtitles among the phases named in -O"):
        return 1
    handed = result.values.get("idList")
    reads = "layout" if handed and ingest_plan.is_plan(handed) else "tagging"
    if handed and reads not in phases:
        clioptions.refuse_usage(
            declaration,
            "-i is a list a phase's dry run left, read back: the id list for "
            "tagging or the\nplan for layout. This one is for %s, which is "
            "not among the phases named in -O." % reads)
        return 1
    if result.values.get("writeTags") and not any(
            phase in phase_rules.ONLY_WRITES for phase in phases):
        writes = phase_rules.ONLY_WRITES
        clioptions.refuse_usage(
            declaration,
            "-w carries out the dry run of %s or %s, and none of\nthe phases "
            "named in -O is one. Drop the -w."
            % (", ".join(writes[:-1]), writes[-1]))
        return 1
    announce_instructions(phases)
    for number, phase in enumerate(phases, 1):
        if len(phases) > 1:
            log("-O phase %d/%d: %s" % (number, len(phases), phase))
        values = dict(result.values)
        if phase not in phase_rules.ONLY_WRITES:
            values["writeTags"] = False
        if handed and phase != reads:
            values["idList"] = ""
        status = main_one(declaration,
                          dataclasses.replace(result, values=values),
                          program, script_dir, phase)
        if status:
            return status
    result.values["again"].finish()
    return 0


def may_overwrite(script_dir: str, names: list, per_folder: tuple,
                  shared: tuple = ()) -> bool:
    """Asked before a phase that writes lists runs at all: whether the ones an
    earlier run left for these folders may be replaced."""
    return overwrite.confirm_overwrite(
        [commands.logs_file(script_dir, pattern % name)
         for name in names for pattern in per_folder]
        + [commands.logs_file(script_dir, path) for path in shared])


def preview_log(write: bool, log=runlog.log):
    """How a mode that dry-runs by default says what it found: a dry run's
    account of what it would change is its result, so -q leaves it standing;
    under -w it is a run's progress like any other."""
    if write or runlog.verbosity() >= runlog.NORMAL:
        return log
    return runlog.result


def abort_trap_dir(prefix: str, scratch_dirs: list[str]) -> str:
    """Create a temporary directory for the abort flag, register it in
    ``scratch_dirs``, and arm the Ctrl-C abort trap."""
    abort_dir = tempfile.mkdtemp(prefix=prefix, dir=os.environ.get("TMPDIR"))
    scratch_dirs.append(abort_dir)
    safety.init_abort_flag(os.path.join(abort_dir, "abortRequested"))
    safety.trap_run_abort()
    return abort_dir


def lazy_whisper_provider(ram_prefix: str, scratch_dirs: list[str], *,
                          log=runlog.log):
    """Return a zero-arg callable that initializes whisper on first demand and
    records its scratch directory in ``scratch_dirs`` for cleanup."""
    settled: list[dict | None] = [None]

    def provider() -> dict:
        whisper = settled[0]
        if whisper is None:
            ramscratch.init_ram_base()
            scratch, status = ramscratch.ram_scratch_dir(ram_prefix)
            if status == 0 and scratch:
                scratch_dirs.append(scratch)
                probe_dir = scratch
            else:
                probe_dir = tempfile.mkdtemp(prefix=ram_prefix + "Names.")
                scratch_dirs.append(probe_dir)
            whisper = whisper_lib.init_whisper_model(
                str(runlog.cpu_count()), probe_dir, log)
            settled[0] = whisper
        return whisper

    return provider


def apply_as_prepared(prepared, target, *, log=runlog.log) -> list:
    """Every ``(label, work)`` the ``prepared`` generator yields handed to
    ``target`` in a worker, while the generator goes on preparing the next."""
    results = tempfile.mkdtemp(prefix="ingest-results-")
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
    """One prepared item carried out in a worker process."""
    safety.trap_worker_abort()
    _label, index, work, results = item
    answer = target(work)
    safety.write_text(os.path.join(results, "%d.json" % index),
                      json.dumps(answer))


def layout_only(program: str, script_dir: str, roots: list, run_root, *,
                ram_prefix: str = "ingestMovies", fragments_file: str = "",
                extra_state=None, extra_footer=None, log=runlog.log,
                tools=(), again: redo.Redo = redo.NOTHING) -> int:
    """The layout phase on its own over each folder in ``roots``; ``tools``
    are what this run needs besides the ones every layout does."""
    if tooldeps.require_tools(program, ["ffprobe", "mkvmerge", "mediainfo",
                                        *tools]):
        return 1
    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir(ram_prefix)
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])
    safety.init_safety_log(os.path.join(ram_root, "safetySkips.log"))
    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()
    from medialib.cli import ingest_movies_run as movierun
    state_kwargs = {"script_dir": script_dir, "ram_root": ram_root,
                    "skips": safety.RunSkipLog(),
                    "fragments_file": fragments_file, "again": again}
    if extra_state is not None:
        state_kwargs.update(extra_state(ram_root))
    state = movierun.Run(**state_kwargs)

    def footer() -> None:
        safety.report_safety_skips()
        if extra_footer is not None:
            extra_footer(state)

    safety.set_run_footer(footer)
    try:
        for root in roots:
            log("Laying out: " + root)
            run_root(state, root)
            safety.exit_if_aborted()
        safety.print_run_footer()
    finally:
        ramscratch.run_exit_cleanup()
    return 0


def layout_phase(program: str, script_dir: str, roots: list, names: list, *,
                 write: bool, plan: str, listing: str, lay, lay_names, finish,
                 disc_tool, left=None, log=runlog.log, **settings) -> int:
    """``-O layout``. Without ``-w`` a dry run: ``lay_names(state, root)`` on
    a stand-in, and its plan written to ``listing``. With it ``lay(state,
    root)``, the layout by the rules - or, where ``-i`` hands a ``plan`` back,
    what it lists, and ``finish(root)`` for the work on the videos
    themselves. ``settings`` are :func:`layout_only`'s."""
    from medialib.cli import ingest_movies_discs as discphase
    with_discs = discphase.has_discs(roots)
    if plan:
        read = ingest_plan.read(plan)
        if read is None:
            sys.stderr.write('"%s" is not a layout plan that can be read.\n'
                             "Nothing was changed.\n" % plan)
            return 1
        roots = [root for root in roots
                 if os.path.abspath(root) == os.path.abspath(read.root)]
        if not roots:
            sys.stderr.write('The plan in "%s" is of "%s", which is not among '
                             "the folders given.\nNothing was changed.\n"
                             % (plan, read.root))
            return 1
        for line in read.unread:
            sys.stderr.write("ERROR: not an entry the plan can hold, passed "
                             "over: %s\n" % line.strip())
        if not write:
            log("Dry run: the plan holds %d change(s) - pass -w to carry them "
                "out" % len(read.changes))
            return 0

        def run_root(state, root: str) -> None:
            with phaselog.Phase("carrying out the layout plan", log=log):
                done = ingest_plan.carry_out(root, read, state.skips, log=log)
            log("%d of %d change(s) made" % (done, len(read.changes)))
            finish(root)
            if with_discs:
                log("Discs are not in a plan: -O layout -w without one rips "
                    "them")
    elif write:
        run_root = lay
    else:
        if not may_overwrite(script_dir, names, (listing,)):
            return 1
        say = preview_log(False, log)
        called = dict(zip(roots, names, strict=True))

        def run_root(state, root: str) -> None:
            ingest_plan.draw_up(
                state, root, lay_names,
                ingest_plan.list_for(script_dir, listing, called[root]),
                program, left=left, say=say)
            if with_discs:
                say("Discs are not in the plan: -O layout -w without one rips "
                    "them")

    return layout_only(
        program, script_dir, roots, run_root, log=log,
        tools=[disc_tool] if with_discs and write and not plan else [],
        **settings)


def roles_only(program: str, roots: list, *, item_label: str = "films",
               item_singular: str = "film", log=runlog.log) -> int:
    """The subtitle roles phase on its own: forced and SDH flags measured and
    put right in place with mkvpropedit."""
    if tooldeps.require_tools(program, ["mkvmerge", "mkvpropedit",
                                        "mkvextract", "ffprobe", "mediainfo"]):
        return 1
    changed = 0
    for root in roots:
        with phaselog.Phase('measuring the subtitle roles of the %s in "%s"'
                            % (item_label, root), log=log):
            put_right = muxphase.update_roles(root)
            if put_right:
                phaselog.worked()
        changed += put_right
        safety.exit_if_aborted()
    log("Subtitle roles: %d %s(s) had flags put right"
        % (changed, item_singular))
    return 0


def ocr_only(program: str, script_dir: str, roots: list,
             wanted: tuple | None, *, items, ram_prefix: str = "ingestMovies",
             item_label: str = "films", log=runlog.log) -> int:
    """The picture-subtitle OCR phase on its own, leaving ``.srt`` sidecars
    beside each item."""
    if not subtitleocr.available():
        sys.stderr.write("seconv is not installed, so there is no OCR engine "
                         "to read picture subtitles with.\n")
        return 1
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()
    if tooldeps.require_tools(program, ["ffmpeg", "ffprobe", "mkvmerge",
                                        "mediainfo"]):
        return 1
    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir(ram_prefix)
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])
    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()
    from medialib.cli import ingest_movies_run as movierun
    usage = modelmeter.Usage()
    state = movierun.Run(script_dir=script_dir, ram_root=ram_root,
                         subtitle_languages=wanted, ocr_usage=usage)
    try:
        for root in roots:
            found = items(root)
            phase = phaselog.Phase(
                'reading the picture subtitles of the %s in "%s"'
                % (item_label, root), found, log).start()
            for media in found:
                if safety.abort_requested():
                    break
                tracks = movierules._identify(media)
                if not tracks:
                    continue
                movierules._object_flags(media, tracks)
                state.read_image_subtitles(media, os.path.splitext(media)[0],
                                           tracks, log)
            phase.end(failed=safety.abort_requested())
            safety.exit_if_aborted()
    finally:
        if usage.requests:
            startup.report_ocr_usage(usage)
        ramscratch.run_exit_cleanup()
    return 0


def extras_chapters_only(program: str, script_dir: str, roots: list,
                         *, items,
                         ram_prefix: str = "ingestMovies",
                         log=runlog.log,
                         again: redo.Redo = redo.NOTHING) -> int:
    """The extras' chapters phase on its own: every extra under each root that
    has no chapters is given chapters worked out by the chapter model."""
    if tooldeps.require_tools(program, tooldeps.command_tools("transcribe-audio")
                              + ["ffprobe", "mkvmerge", "mkvpropedit"]):
        return 1
    llm = chapterwork.model(program, "-O extras-chapters", log)
    if llm is None:
        return 1
    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir(ram_prefix)
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])
    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()
    from medialib.cli import ingest_movies_run as movierun
    state = movierun.Run(script_dir=script_dir, ram_root=ram_root, again=again)
    try:
        for root in roots:
            found = items(root)
            with phaselog.Phase('chaptering the %d extra(s) in "%s"'
                                % (len(found), root), found, log):
                if not found:
                    continue
                again.announce(redo.CHAPTERS, found)
                chaptering = lanes.ChapterLane(
                    found, lambda movie, whisper, _root=root:
                    movierun._chapter_extra(state, _root, llm, movie, whisper),
                    log)
                chaptering.start()
                chaptering.finish()
            safety.exit_if_aborted()
    finally:
        ramscratch.run_exit_cleanup()
    return 0


def drop_backups(program: str, script_dir: str, roots: list, names: list,
                 write: bool, kept: tuple, *, items=None,
                 backups_list: str, log=runlog.log) -> int:
    """The drop-backups sweep: verify ``(old)`` originals against their
    improved copies and, with ``write``, tag the copies and drop the
    originals."""
    tools = ["mkvmerge", "ffprobe"] + (["mkvpropedit"] if write else [])
    if tooldeps.require_tools(program, tools):
        return 1
    say = preview_log(write, log)
    dropped = 0
    held_back = 0
    for root, name in zip(roots, names, strict=True):
        held: list = []
        candidates = convertphase.drop_candidates([root], items)
        phase = phaselog.Phase(
            'checking the "(old)" originals kept beside the improved copies '
            'in "%s"' % root
            + ("" if write else " - DRY RUN, nothing will be changed"),
            candidates, say).start()
        for movie, old in candidates:
            place = "./" + os.path.relpath(old, root)
            reason = convertphase.backup_is_whole(movie, old, kept)
            if not reason and write:
                failure = convertphase.mark_ingested(movie)
                if failure:
                    reason = "the ingested tag could not be written: " + failure
            if reason:
                say("  %s - %s, %s"
                    % (place, "kept" if write else "would be kept", reason))
                held.append((place, reason))
                held_back += 1
            else:
                for track in convertphase.replaced_soundtracks(movie, old, kept):
                    say("  %s holds %s, which the improved copy has a better "
                        "one in place of" % (place, track))
                if write:
                    safety.remove_quietly(old)
                say("  %s - %s" % (place, "dropped" if write
                                   else "would be dropped"))
                dropped += 1
        phase.end()
        write_backup_list(commands.logs_file(script_dir, backups_list % name),
                          root, held, write, log=say)
        safety.exit_if_aborted()
    if not write:
        if dropped:
            say("Dry run: nothing was changed. Pass -w to drop the %d "
                "original%s." % (dropped, "s" if dropped != 1 else ""))
        return 0
    if dropped and held_back:
        say("Dropped %d (old) original%s; %d kept, the copy failing its "
            "check." % (dropped, "s" if dropped != 1 else "", held_back))
    elif dropped:
        say("Dropped %d (old) original%s."
            % (dropped, "s" if dropped != 1 else ""))
    elif held_back:
        say("No (old) original dropped: %d kept, the copy failing its check."
            % held_back)
    return 0


def write_backup_list(listing: str, root: str, held: list, write: bool, *,
                      log=runlog.log) -> None:
    """Write the ``(old)`` originals one folder kept because the improved copy
    failed its check, removing any stale list when none were held."""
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


def subtitle_totals(totals: dict, *, item_singular: str = "film") -> str:
    """The ``-O subtitles`` run's closing count."""
    if not any(totals.values()):
        return "No subtitle found beside any %s" % item_singular
    line = "%d subtitle(s) in step, %d out of step" % (totals["kept"],
                                                      totals["discarded"])
    if totals["untested"]:
        line += ", %d could not be tested" % totals["untested"]
    return line


def subtitles_only(program: str, script_dir: str, roots: list, names: list,
                   write: bool, wanted: tuple | None, *, done_path: str,
                   list_pattern: str, done_key=None,
                   item_label: str = "films", item_singular: str = "film",
                   log=runlog.log, again: redo.Redo = redo.NOTHING) -> int:
    """The subtitle phase on its own: test existing sidecars and, with ``-w``,
    sync in-step ones, delete out-of-step ones and download missing ones.
    ``again`` (-R) passes over none an earlier run did."""
    if wanted is None:
        wanted = languages.spoken_languages()
    say = preview_log(write, log)
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()
    tools = ["ffmpeg", "ffprobe", "ffsubsync"] + (["pipx"] if write else [])
    if tooldeps.require_tools(program, tools):
        return 1
    ffsubsync_quality = startup.settle_ffsubsync_quality(
        judged="a subtitle", say_unchecked=False)
    if ffsubsync_quality == "no":
        sys.stderr.write("This ffsubsync cannot refuse an alignment, so every "
                         "subtitle would pass the test.\nUpgrade ffsubsync. "
                         "Nothing was changed.\n")
        return 1
    providers = subtitlefiles.providers_to_ask() if write else ()
    download = bool(providers)
    if write and subtitlefiles.missing_login_warning(providers):
        say(subtitlefiles.missing_login_warning(providers)
            + ("" if download else ", the subtitles already here are only "
               "tested"))
    startup.warn_without_subcleaner()
    done_file = commands.logs_file(script_dir, done_path)
    done = donelog.RedoneLog(done_file, done_key, again=again,
                             part=redo.SUBTITLES)
    done.announce((movie for root in roots
                   for movie in subtitlefiles.subtitle_movies(root)),
                  tuple(row.code2 for row in wanted))
    totals = {"kept": 0, "discarded": 0, "untested": 0}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as meter_dir:
        ads_meter = os.path.join(meter_dir, "subtitleAds.meter")
        with aisubtitleads.metering(ads_meter):
            for root, name in zip(roots, names, strict=True):
                with phaselog.Phase(
                        'testing the subtitles already beside the %s in "%s"'
                        % (item_label, root)
                        + (" and downloading the missing" if download else "")
                        + ("" if write
                           else " - DRY RUN, nothing will be changed"),
                        log=say):
                    verdicts = subtitlefiles.check_subs(
                        root, movierules.MAX_SYNC_OFFSET,
                        movierules.MAX_SYNC_QUALITY_OFFSET, ffsubsync_quality,
                        write, say, providers or None, done, wanted=wanted)
                for verdict, found in verdicts.items():
                    totals[verdict] += len(found)
                startup.write_subtitle_list(
                    commands.logs_file(script_dir, list_pattern % name),
                    root, verdicts, write)
        say(subtitle_totals(totals, item_singular=item_singular))
        startup.report_subtitle_ads_usage(ads_meter)
    if not write:
        steps = []
        if totals["kept"]:
            steps.append("sync the subtitles in step")
        if totals["discarded"]:
            steps.append("throw out the ones out of step")
        steps.append("download what is missing")
        say("Dry run: nothing was changed. Pass -w to %s."
            % (", ".join(steps[:-1]) + " and " + steps[-1] if len(steps) > 1
               else steps[0]))
    return 0


def _write_chapter_set(work: tuple) -> str:
    movie, existing, chosen, name, again = work
    return chapterdb.apply_set(movie, existing, chosen, runlog.log, name, again)


def queued_chapters(root: str, meter_file: str = "", *, movies=None,
                    title_of=None, row_fits_for=None,
                    log=runlog.log, again: redo.Redo = redo.NOTHING) -> dict:
    """One folder's chapters, looked up and written concurrently via a worker
    queue."""
    outcome = chapterdb.empty_outcome()
    found: list = []

    def prepared():
        kwargs: dict = {}
        if meter_file:
            kwargs["meter_file"] = meter_file
        if movies is not None:
            kwargs["movies"] = movies
        if title_of is not None:
            kwargs["title_of"] = title_of
        if row_fits_for is not None:
            kwargs["row_fits_for"] = row_fits_for
        if again.parts:
            kwargs["again"] = again
        for movie, verdict, existing, chosen in chapterdb.findings(
                root, log, **kwargs):
            if verdict != "found":
                outcome[verdict].append(movie)
                continue
            found.append(movie)
            yield movie, (movie, existing, chosen,
                          os.path.relpath(movie, root), again)

    verdicts = apply_as_prepared(prepared(), _write_chapter_set, log=log)
    for movie, verdict in zip(found, verdicts, strict=True):
        outcome[verdict or "failed"].append(movie)
        if not verdict:
            workerpool.item_failed(movie)
    return outcome


def report_chapters(totals: dict, *, item_singular: str = "film",
                    log=runlog.log) -> None:
    """The chapter lookup's closing count."""
    parts = [(totals[verdict], said)
             for verdict, said in _CHAPTER_VERDICTS if totals.get(verdict)]
    if not parts:
        log("Chapters: no %s found" % item_singular)
        return
    log("Chapters: " + ", ".join(
        ("%%d %s(s) %%s" % item_singular if index == 0 else "%d %s") % part
        for index, part in enumerate(parts)))


def chapters_only(program: str, roots: list, *, movies_of=None, title_of=None,
                  row_fits_for=None, item_label: str = "films",
                  item_singular: str = "film", log=runlog.log,
                  again: redo.Redo = redo.NOTHING) -> int:
    """The chapter phase on its own: queued lookup + write, abort-flag trap
    and chapter-model metering."""
    if tooldeps.require_tools(program, ["ffprobe", "curl", "mkvpropedit"]):
        return 1
    totals: dict = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as scratch:
        safety.init_abort_flag(os.path.join(scratch, "abortRequested"))
        safety.trap_run_abort()
        meter_file = os.path.join(scratch, "chapterdb-model.jsonl")
        for root in roots:
            items = movies_of(root) if movies_of is not None else None
            if again.wants(redo.CHAPTERS):
                again.announce(redo.CHAPTERS, items if items is not None
                               else subtitlefiles.subtitle_movies(root))
            with phaselog.Phase('looking up chapters for the %s in "%s"'
                                % (item_label, root),
                                items, log):
                for verdict, found in queued_chapters(
                        root, meter_file, movies=items, title_of=title_of,
                        row_fits_for=row_fits_for, log=log,
                        again=again).items():
                    totals[verdict] = totals.get(verdict, 0) + len(found)
            safety.exit_if_aborted()
        report_chapters(totals, item_singular=item_singular, log=log)
        spans, tally = modelmeter.gathered(meter_file)
        if tally.requests > 1:
            log("Chapter model over the run: "
                + modelmeter.rate_line("all", spans.seconds, tally))
    return 0


def write_path_list(script_dir: str, relative_path: str, paths: list,
                    message: str, *, log=runlog.log) -> None:
    """Write ``paths`` one per line to ``logs_file(script_dir, relative_path)``
    when non-empty and log ``message % path``."""
    if not paths:
        return
    path = commands.logs_file(script_dir, relative_path)
    with open(path, "w", encoding="utf-8") as handle:
        for entry in paths:
            handle.write(entry + "\n")
    log(message % path)


def commentary_only(program: str, script_dir: str, roots: list, *,
                    items=None, fragments_file: str = "",
                    ram_prefix: str = "ingestMovies", orphans_list: str,
                    unfixed_list: str = "", before_root=None,
                    rename_fn=None, log=runlog.log) -> int:
    """The commentary transcription phase on its own over each folder in
    ``roots``."""
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()
    if tooldeps.require_tools(program, ["ffmpeg", "ffprobe", "mkvmerge"]):
        return 1
    from medialib.cli import ingest_movies_run as movierun
    if not startup.settle_subtitle_work(commentary_only=True):
        log("Commentary-only has no other phase to run - nothing was done.")
        return 0
    ffsubsync_quality = startup.settle_ffsubsync_quality(judged="")
    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir(ram_prefix)
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])
    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()
    whisper = commentarytranscription.whisper_plan(ram_root)
    state_kwargs = {"script_dir": script_dir, "ram_root": ram_root,
                    "skips": safety.RunSkipLog(),
                    "fragments_file": fragments_file,
                    "whisper": whisper,
                    "ffsubsync_quality": ffsubsync_quality,
                    "long_names": tmdblookup.LongNames()}
    if items is not None:
        state_kwargs["items"] = items
    state = movierun.Run(**state_kwargs)
    clean_name = rename_fn or (lambda name: name)
    orphans: list[str] = []
    unfixed: list[str] = []
    try:
        for root in roots:
            if len(roots) > 1:
                log('Transcribing commentary in "%s"' % root)
            if before_root is not None:
                before_root(root, state)
            durations: dict[str, int] = {}
            root_orphans: list[str] = []
            root_unfixed: list[str] = []
            commentarytranscription.export_commentary(
                root, movierules.read_track_info, movierules.is_bonus_folder,
                clean_name, trackmodel.audio_stream_index, state.ram_root,
                state.whisper, log,
                lambda producer: movierun._drain_commentary(
                    state, producer),
                movierules.MAX_WHISPER_SYNC_OFFSET, state.ffsubsync_quality,
                lambda prefix, movie, _durations=durations:
                startup.sidecar_too_small(prefix, movie, _durations),
                same_commentary_name=movierules._same_commentary,
                orphans=root_orphans,
                unfixed=root_unfixed if unfixed_list else None)
            for relative in root_orphans:
                orphans.append(os.path.normpath(
                    os.path.join(root, relative)))
            for relative in root_unfixed:
                unfixed.append(os.path.normpath(
                    os.path.join(root, relative)))
            safety.exit_if_aborted()
    finally:
        whisper_lib.report_fallbacks(ram_root)
        ramscratch.run_exit_cleanup()
    write_path_list(
        script_dir, orphans_list, orphans,
        "Commentary transcript(s) with no matching track in the film, "
        "written to %s", log=log)
    if unfixed_list:
        write_path_list(
            script_dir, unfixed_list, unfixed,
            "Movie(s) left untranscribed - no dot before the extension in "
            "the name, written to %s", log=log)
    return workerpool.exit_status(0)
