"""ingest-series's run: the phase sequence, carried out.

The decisions - what a folder is, where an episode goes, what it is renamed
to - are `medialib/cli/ingest_series.py`. Everything that works on one video
file is the movie ingest's run (`medialib/cli/ingest_movies_run.py`), handed
this command's walker (the episodes) and its language rule (the show's).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import typing
from typing import NamedTuple

from medialib import commands
from medialib.cli import convert_video_chapters as chapterwork
from medialib.cli import ingest_discs as discs
from medialib.cli import ingest_movies as movierules
from medialib.cli import ingest_movies_carry as carryphase
from medialib.cli import ingest_movies_commentary as commentarynaming
from medialib.cli import ingest_movies_convert as convertphase
from medialib.cli import ingest_movies_lanes as lanes
from medialib.cli import ingest_movies_layout as layoutphase
from medialib.cli import ingest_movies_mux as muxphase
from medialib.cli import ingest_movies_plex as plexphase
from medialib.cli import ingest_movies_run as movierun
from medialib.cli import ingest_movies_startup as startup
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.cli import ingest_only
from medialib.cli import ingest_series as rules
from medialib.cli import ingest_series_counted as seriescounted
from medialib.cli import ingest_series_discs as seriesdiscs
from medialib.cli import ingest_series_extras as seriesextras
from medialib.cli import ingest_series_names as seriesreading
from medialib.launch import launch
from medialib.lib import (
    aicommentarynames,
    aiepisodes,
    aisubtitleads,
    chapterdb,
    cleannamesindividually,
    clioptions,
    commentarytranscription,
    console,
    diskturn,
    durationcheck,
    editionchapters,
    episodes,
    ffmpegselect,
    keepparts,
    languages,
    librarymatch,
    mediaserver,
    modelmeter,
    phaselog,
    plexcompare,
    plexnames,
    ramscratch,
    redo,
    runcontext,
    safety,
    seriesfolders,
    seriesidentify,
    seriesnames,
    seriessplit,
    statusline,
    subtitlefiles,
    tmdbclient,
    tmdbidentify,
    tooldeps,
    treewalk,
    tvdbclient,
    webqueue,
    workerpool,
)
from medialib.lib import whisper as whisper_lib
from medialib.lib.filmmatch import Film
from medialib.lib.runlog import log

# Every file this command leaves behind about a run, under logs/ in the
# medialib data directory, as ingest-movies' are.
LOGS = "ingest-series"

SPLIT_PHASE = "splitting the files holding several episodes"
UNMATCHED_LIST = os.path.join(LOGS, "ingest-series-unmatched-%s.tsv")
AMBIGUOUS_LIST = os.path.join(LOGS, "ingest-series-ambiguous-%s.txt")
LAYOUT_LIST = os.path.join(LOGS, "ingest-series-layout-%s.txt")
RENAMES_LIST = os.path.join(LOGS, "ingest-series-renames-%s.txt")
NEAR_MISS_LIST = os.path.join(LOGS, "ingest-series-nearmisses-%s.txt")
CONFLICTS_LIST = os.path.join(LOGS, "ingest-series-conflicts-%s.txt")
DUPLICATES_LIST = os.path.join(LOGS, "ingest-series-duplicates.txt")
SUBTITLES_LIST = os.path.join(LOGS, "ingest-series-subtitles-%s.txt")
SUBTITLES_DONE = os.path.join(LOGS, "ingest-series-subtitles-done.txt")
BACKUPS_LIST = os.path.join(LOGS, "ingest-series-backups-%s.txt")
SPLIT_LIST = os.path.join(LOGS, "ingest-series-unsplit-%s.txt")
FILMS_LIST = os.path.join(LOGS, "ingest-series-films-%s.txt")
COMMENTARY_NAMES_LIST = os.path.join(LOGS,
                                     "ingest-series-commentarynames-%s.txt")
COMMENTARY_ORPHANS_LIST = os.path.join(LOGS, "commentaryOrphans.txt")


# --- the shows, as the run knows them -----------------------------------------

class Shows:
    """Which show each show folder is, asked once and kept: what the remux
    reads an episode's original language off, before the tagging names the
    folder. Keyed by the folder's path as the run found it."""

    def __init__(self) -> None:
        self._shows: dict = {}

    def remember(self, folder: str, show) -> None:
        self._shows[_key(folder)] = show

    def of(self, folder: str):
        """The show ``folder`` is of, or None where none settles it - or
        no catalogue answered, which the next asking may."""
        try:
            return self._ask(folder)
        except webqueue.NoAnswer:
            return None

    def _ask(self, folder: str):
        key = _key(folder)
        if key not in self._shows:
            self._shows[key] = _show_for(folder)
        return self._shows[key]

    def languages_of(self, episode: str):
        """What the show an episode is of is spoken in."""
        try:
            show = self._ask(seriesnames.series_folder_of(episode))
        except webqueue.NoAnswer as error:
            log("  WARNING: %s about the show's languages; keeping every "
                "track: %s" % (error, episode))
            return tmdbidentify.FilmLanguages(unanswered=True)
        except Exception as error:  # noqa: BLE001 - the first track's stands
            log("  WARNING: could not ask the catalogue for the show's "
                "languages (%s); keeping the first audio track's: %s"
                % (error, episode))
            show = None
        return seriesidentify.languages_of(show)


def _key(folder: str) -> str:
    return os.path.normcase(os.path.abspath(folder))


def _show_for(folder: str, ids: dict | None = None, notes: list | None = None,
              by_model: list | None = None):
    """The show a folder is: an id the list names, the tag it carries, or
    the ladder - None where none settles it. What a model read it as, where
    it took one, is added to ``by_model``."""
    name = os.path.basename(folder.rstrip("/\\"))
    on_disk = rules.episodes_on_disk(folder)
    if ids and name in ids:
        provider, number = ids[name]
        return seriesidentify.by_tag(provider, number, on_disk)
    read = seriesfolders.read_series_folder(name)
    if read.tag:
        provider, number = plexnames.id_of(read.tag)
        return seriesidentify.by_tag(provider, number, on_disk)
    if not os.environ.get("tmdbApiKey") and not tvdbclient.available():
        return None
    result = seriesidentify.identify(read.title, read.year, on_disk)
    if result.show is None and result.ambiguous:
        # Told apart by the episodes' lengths, measured only now that two
        # shows fit.
        measured = rules.episodes_on_disk(folder, movierules._running_time_of)
        result = seriesidentify.identify(read.title, read.year, measured)
    if result.show is None:
        # The folder is called what its owner calls the show; its files, what
        # the release did.
        theirs = rules.title_its_files_give(folder)
        if theirs[0] and theirs != (read.title, read.year):
            again = seriesidentify.identify(*theirs, on_disk)
            result = again._replace(
                notes=(*result.notes, *again.notes),
                ambiguous=again.ambiguous or result.ambiguous)
    if notes is not None:
        notes.extend(result.notes)
        if result.ambiguous:
            notes.append("AMBIGUOUS")
    if result.show is None and not result.ambiguous and on_disk.episodes:
        return _show_a_model_names(name, folder, on_disk, notes, by_model)
    return result.show


def _show_a_model_names(name: str, folder: str, on_disk, notes: list | None,
                        by_model: list | None = None):
    """Under -A, the show a model says a folder no catalogue knows by its
    name is - where a catalogue has it, with the episodes on disk."""
    named = aiepisodes.name_show(name, [
        os.path.basename(path) for path in rules.all_episode_files(folder)])
    if named is None:
        return None
    show = seriesreading.confirmed(named, on_disk)
    line = '"%s": a model reads it as "%s"%s - %s' % (
        name, named.titles[0], " (%s)" % named.year if named.year else "",
        "confirmed by the catalogue" if show is not None
        else "no catalogue confirms it")
    log("  " + line)
    if notes is not None:
        notes.append("  " + line)
    if show is not None and by_model is not None:
        by_model.append('read as "%s"' % named.titles[0]
                        + (": " + named.reason if named.reason else ""))
    return show


# --- the command ----------------------------------------------------------------

def main(argv: list, program: str = "ingest-series",
         script_dir: str = "") -> int:
    declaration = rules.spec(program)
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status
    if clioptions.args_out_of_range(len(result.positionals), 1, None):
        sys.stderr.write(clioptions.no_args_text(declaration))
        return 1
    script_dir = script_dir or commands.script_dir()
    if not ingest_only.settle_redo(declaration, result, program, script_dir,
                                   rules.REDO_PARTS, records_subtitles=False):
        return 1
    if "O" in result.given:
        return ingest_only.only_phases(declaration, result, program,
                                       script_dir, rules, _main_one, log=log)
    result.values["extrasChapters"] = "1" if "A" in result.given else ""
    return _main_one(declaration, result, program, script_dir)


def _main_one(declaration, result, program: str, script_dir: str,
              phase: str = "") -> int:
    try:
        kept = trackmodel.kept_languages()
        wanted = languages.spoken_languages()
        keep_parts = (keepparts.parse(result.values["keepParts"],
                                      ("audio", "tracks", "dv"))
                      if "k" in result.given else frozenset())
        omit_phases = (keepparts.parse(result.values["omitPhases"],
                                       rules.OMIT_PHASES, flag="-o",
                                       word="phase")
                       if "o" in result.given else frozenset())
        plexnames.naming_style()
        trackmodel.lossless_audio_target()
        trackmodel.better_audio()
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1

    if result.values.get("writeTags") and not phase:
        clioptions.refuse_usage(
            declaration,
            "-w on its own does nothing to carry out: it is what turns the dry "
            "run of the\nlayout, tagging, subtitles, names and backups phases of -O "
            "into the real thing, and none was\ngiven. Without one this is a "
            "FULL INGEST.\n\nDid you mean -wO tagging?")
        return 1
    if result.values.get("idList") and not phase:
        clioptions.refuse_usage(
            declaration,
            "-i is the id list the tagging phase reads back, and no phase was "
            "named.\nDid you mean -O tagging -i <file>?")
        return 1
    if "k" in result.given and result.values.get("convertRemuxes"):
        clioptions.refuse_usage(
            declaration,
            "-k says take nothing away, and -r converts the remuxes by "
            "encoding\nthem: they contradict each other. Drop one.")
        return 1
    # What they need under -O was settled with the phases.
    if clioptions.refuse_instructions(
            declaration, result,
            bool(phase or result.values.get("extrasChapters")), "needs -A"):
        return 1

    script_dir = script_dir or commands.script_dir()
    runcontext.settle("LOG_TIMESTAMPS", "1")
    roots, names = startup.resolve_roots(declaration, result.positionals)
    if roots is None:
        return 1

    # A film is ingest-movies' to ingest: a folder holding one feature-length
    # video and no episode is passed over by every walk of the run, and
    # listed at its end.
    # A disc folder's structure is held out of every walk too: its VOBs are
    # no episodes, and the disc is kept as it came.
    films: dict = {}
    try:
        with treewalk.holding_out_discs():
            for root, name in zip(roots, names, strict=True):
                films[name] = rules.films_in(root, movierules._running_time_of)
            held = [path for found in films.values() for path in found]
            with treewalk.holding_out(held):
                return _run_phases(result, program, script_dir, roots, names,
                                   kept, wanted, keep_parts, omit_phases,
                                   phase)
    finally:
        _report_films(script_dir, films)
        ramscratch.run_exit_cleanup()


def _report_films(script_dir: str, films: dict) -> None:
    for name, found in films.items():
        listing = commands.logs_file(script_dir, FILMS_LIST % name)
        if rules.write_lines(listing, "Folders holding a film rather than a "
                             "show, left alone - ingest-movies is for them:",
                             found):
            log('%d folder(s) hold a film rather than a show and were left '
                'alone - listed in "%s"' % (len(found), listing))


def _run_phases(result, program: str, script_dir: str, roots: list,
                names: list, kept: tuple, wanted: tuple,
                keep_parts: frozenset, omit_phases: frozenset,
                phase: str) -> int:
    write = bool(result.values.get("writeTags"))
    if phase == "layout":
        return _layout_only(program, script_dir, roots, names,
                            result.values["again"], write,
                            str(result.values.get("idList") or ""))
    if phase == "roles":
        return ingest_only.roles_only(program, roots, item_label="episodes",
                                      item_singular="episode", log=log)
    if phase == "ocr":
        return ingest_only.ocr_only(program, script_dir, roots, wanted,
                                    items=rules.episode_files,
                                    ram_prefix="ingestSeries",
                                    item_label="episodes", log=log)
    if phase == "commentary":
        if not ingest_only.may_overwrite(script_dir, names, (),
                                         (COMMENTARY_ORPHANS_LIST,)):
            return 1
        return _commentary_only(program, script_dir, roots)
    if phase == "tagging":
        if not ingest_only.may_overwrite(
                script_dir, names, (UNMATCHED_LIST, AMBIGUOUS_LIST,
                                    RENAMES_LIST, NEAR_MISS_LIST,
                                    CONFLICTS_LIST), (DUPLICATES_LIST,)):
            return 1
        return _tags_only(program, script_dir, roots, names, write,
                          result.values.get("idList") or "")
    if phase == "subtitles":
        if not ingest_only.may_overwrite(script_dir, names, (SUBTITLES_LIST,)):
            return 1
        return _subtitles_only(program, script_dir, roots, names, write,
                               wanted, result.values["again"])
    if phase == "names":
        if tooldeps.require_tools(program, ["mkvmerge", "mkvextract"]
                                  + (["mkvpropedit"] if write else [])):
            return 1
        if not ingest_only.may_overwrite(script_dir, names,
                                         (COMMENTARY_NAMES_LIST,)):
            return 1
        return _names_only(roots, names, write, script_dir)
    if phase == "chapters":
        return ingest_only.chapters_only(
            program, roots, movies_of=rules.all_episode_files,
            title_of=show_title, row_fits_for=row_fits_for,
            item_label="episodes", item_singular="episode", log=log,
            again=result.values["again"])
    if phase == "extras-chapters":
        return ingest_only.extras_chapters_only(
            program, script_dir, roots,
            items=rules.extras_files, ram_prefix="ingestSeries", log=log,
            again=result.values["again"])
    if phase == "split":
        return _split_only(program, script_dir, roots, names)
    if phase == "plex":
        if tooldeps.require_tools(program, ["curl", "mkvmerge", "mediainfo",
                                            "ffprobe", "ffmpeg"]):
            return 1
        return compare_roots(roots, log)
    if phase == "backups":
        if not ingest_only.may_overwrite(script_dir, names, (BACKUPS_LIST,)):
            return 1
        return ingest_only.drop_backups(program, script_dir, roots, names,
                                        write, kept,
                                        items=rules.all_episode_files,
                                        backups_list=BACKUPS_LIST, log=log)
    return _full_ingest(result, program, script_dir, roots, names, kept,
                        wanted, keep_parts, omit_phases)


# --- the layout ------------------------------------------------------------------

def _lay_out(state: movierun.Run, root: str, omit: frozenset = frozenset(),
             remux_ahead: bool = False, names_only: bool = False) -> set:
    """The layout phases: the junk gone, every video Matroska, each loose
    episode and season pack in its show's folder, every season in a
    ``Season NN``, the specials in ``Season 00``, the extras where the
    servers read them and the subtitles beside their episode. Answers the
    files named as remuxes, before anything renames them.

    ``remux_ahead`` is the full ingest, whose improve remux writes each
    episode into Matroska as part of the one copy it makes: the episodes are
    left as they are, and only the rest is muxed, once the layout is done.

    ``names_only`` is the dry run, on a stand-in with nothing in its files:
    what reads or writes a video is left out."""
    if "junk" in omit:
        phaselog.omitted(startup.JUNK_PHASE, "-o junk", log)
    else:
        with phaselog.Phase(startup.JUNK_PHASE, log=log):
            layoutphase.cleanup(root)
    if not names_only:
        seriesdiscs.rip_discs(state, root)
    if not remux_ahead and not names_only:
        with phaselog.Phase("muxing non-Matroska videos into Matroska",
                            log=log):
            muxphase.mkv_mux(root)
    named = (convertphase.named_remuxes(root)
             if state.convert_remuxes else set())
    with phaselog.Phase("normalising file extensions to lower case", log=log):
        safety.lower_case_extensions(root, state.skips)
    with phaselog.Phase("sorting loose episodes and season packs into their "
                        "shows", log=log):
        rules.loose_episodes_into_shows(root, state.skips)
        rules.season_packs_into_shows(root, state.skips)
    with phaselog.Phase("reading episodes named by a bare number", log=log):
        seriescounted.name_counted(root, state.skips)
    seriesreading.read_names(root, state.skips)
    with phaselog.Phase("sorting episodes into season folders", log=log):
        for path in rules.not_shows_in(root):
            log("WARNING: %s is not taken for a show - no season folder or "
                "episode token it can read - and every show phase passes it "
                "over" % os.path.basename(path))
        for show in rules.shows_in(root):
            rules.season_folders_named(show, state.skips)
            rules.episodes_into_seasons(show, state.skips)
    # Before the sorting reads the extras' names to put each in its folder.
    seriesextras.name_extras(state, root)
    with phaselog.Phase("sorting extras into the folders the servers read",
                        log=log):
        for show in rules.shows_in(root):
            rules.extras_sorted(show, state.skips)
    with phaselog.Phase("moving subtitles beside their episodes", log=log):
        for show in rules.shows_in(root):
            rules.subtitles_beside(show, state.skips)
    if remux_ahead:
        movierun.mux_all_but_main(state, root)
    return named


def _layout_only(program: str, script_dir: str, roots: list, names: list,
                 again: redo.Redo = redo.NOTHING, write: bool = False,
                 plan: str = "") -> int:
    """The layout on its own: a dry run that leaves its plan, or with
    ``write`` the layout itself - by ``plan``, where one is handed back."""
    def lay(state: movierun.Run, root: str) -> None:
        _lay_out(state, root)
        layoutphase.cleanup(root)

    def lay_names(state: movierun.Run, root: str) -> None:
        _lay_out(state, root, names_only=True)
        layoutphase.cleanup(root)

    def left(root: str) -> list[str]:
        return ["%s - not taken for a show" % os.path.basename(path)
                for path in rules.not_shows_in(root)] \
            + ["%s - no season or episode read" % os.path.relpath(
                os.path.join(group.folder, name), root)
               for group in seriesreading.unread(root) if group.show
               for name in group.names]

    return ingest_only.layout_phase(
        program, script_dir, roots, names, write=write, plan=plan,
        listing=LAYOUT_LIST, lay=lay, lay_names=lay_names, left=left,
        finish=muxphase.mkv_mux, ram_prefix="ingestSeries",
        log=log, disc_tool=discs.TOOL, again=again)


# --- the commentary ----------------------------------------------------------------

def _commentary_only(program: str, script_dir: str, roots: list) -> int:
    """The commentary transcription on its own, over every episode."""
    return ingest_only.commentary_only(
        program, script_dir, roots, items=rules.episode_files,
        ram_prefix="ingestSeries", orphans_list=COMMENTARY_ORPHANS_LIST,
        log=log)


# --- the tagging -------------------------------------------------------------------

def tag_shows(root: str, write: bool, say, skips, ids: dict | None = None,
              shows: Shows | None = None, tagged: dict | None = None,
              seen: set | None = None) -> dict:
    """Every show under ``root`` identified and, with ``write``, named: the
    series folder, its seasons and every episode. Answers the run's lists:
    unmatched, ambiguous, near misses and the renames planned."""
    lists: dict = {"unmatched": [], "ambiguous": [], "near": [],
                   "renames": [], "hints": [], "modelled": {}}
    for show_path in rules.shows_in(root):
        name = os.path.basename(show_path.rstrip("/\\"))
        if seen is not None:
            seen.add(name)
        notes: list = []
        by_model: list = []
        try:
            show = _show_for(show_path, ids, notes, by_model)
            if show is not None:
                dated = any(episodes.date_of(os.path.basename(path))
                            and not episodes.has_episode_token(
                                os.path.basename(path))
                            for path in rules.all_episode_files(show_path))
                seasons = (sorted(show.seasons) if dated else sorted(
                    rules.episodes_on_disk(show_path).episodes))
                show = seriesidentify.with_episodes(show, seasons)
        except webqueue.NoAnswer as error:
            # In none of the lists: a row there says the catalogue was asked.
            say("WARNING: %s about %s - left as it is for a later run"
                % (error, name))
            continue
        if show is None:
            if "AMBIGUOUS" in notes:
                lists["ambiguous"].append(name)
            else:
                lists["unmatched"].append(name)
            lists["near"].extend(line for line in notes if line != "AMBIGUOUS")
            say("Not identified, left as it is: " + name)
            continue
        if shows is not None:
            shows.remember(show_path, show)
        read = seriesfolders.read_series_folder(name)
        provider, number = show.tag_provider()
        if by_model:
            lists["modelled"][name] = ((provider, number), by_model[0])
        if tagged is not None:
            tagged.setdefault("{%s-%s}" % (provider, number), []).append(
                show_path)
        renames = rules.plan_renames(show_path, show,
                                     spelling=seriesreading.spelling(show, read.title))
        for target, sources in rules.duplicate_targets(renames):
            say("  WARNING: %d files would all be named %s - left as they "
                "are" % (len(sources), os.path.basename(target)))
            for source in sources:
                skips.record(source, target)
            renames = [rename for rename in renames
                       if os.path.normcase(rename.target) != target]
        unlisted = seriesidentify.beyond(
            show.seasons, rules.episodes_on_disk(show_path))
        if unlisted:
            hint = "holds more than the catalogue lists in " + ", ".join(
                "%s (%d more)" % (seriesnames.season_folder_name(season), more)
                for season, more in sorted(unlisted.items())) \
                + " - episodes there keep their names unless the titles agree"
            lists["hints"].append("%s: %s" % (name, hint))
            say("  NOTE: %s - %s" % (name, hint))
        hint = rules.order_hint(show)
        if hint:
            lists["hints"].append("%s: %s" % (name, hint))
            say("  NOTE: %s - %s" % (name, hint))
        say("%s: %s %s \"%s\"%s" % (name, "TMDb" if provider == "tmdb"
                                     else "TheTVDB", number, show.title,
                                     " (%s)" % show.year if show.year else ""))
        for rename in renames:
            lists["renames"].append("%s\n    -> %s"
                                    % (os.path.relpath(rename.source, root),
                                       os.path.basename(rename.target)))
        if write:
            rules.carry_out(renames, skips, say)
        else:
            for rename in renames:
                say("  would rename %s -> %s"
                    % (os.path.basename(rename.source),
                       os.path.basename(rename.target)))
    return lists


def _tags_only(program: str, script_dir: str, roots: list, names: list,
               write: bool, id_list: str) -> int:
    """The tagging on its own: each show identified and named. A dry run
    unless -w, writing the lists a person works through."""
    say = ingest_only.preview_log(write, log)
    blank: list = []
    ids = rules.read_id_list(id_list, blank) if id_list else {}
    if ids is None:
        sys.stderr.write('The id list "%s" cannot be read.\nNothing was '
                         "changed.\n" % id_list)
        return 1
    if not os.environ.get("tmdbApiKey") and not tvdbclient.available():
        sys.stderr.write("Neither tmdbApiKey nor tvdbApiKey is set, so there "
                         "is nothing to tag with.\n")
        return 1
    if tooldeps.require_tools(program, ["curl"]):
        return 1
    if not tvdbclient.available():
        say("tvdbApiKey is not set: a show TMDb cannot name is not asked of "
            "TheTVDB")
    tmdbclient.remember_answers()
    tvdbclient.remember_answers()
    phase = phaselog.Phase(
        "naming shows and episodes (Plex/Jellyfin naming)"
        + ("" if write else " - DRY RUN, nothing will be renamed"),
        log=say).start()
    tagged: dict = {}
    seen: set = set()
    unmatched_all: list = []
    try:
        for root, name in zip(roots, names, strict=True):
            if len(roots) > 1:
                say('Tagging "%s"' % root)
            skips = safety.RunSkipLog()
            lists = tag_shows(root, write, say, skips, ids, tagged=tagged,
                              seen=seen)
            muxphase.retitle_renamed(skips)
            _write_tag_lists(script_dir, name, root, lists,
                             skips.skips, write, bool(id_list), say)
            unmatched_all += lists["unmatched"]
    finally:
        tmdbclient.remember_answers(False)
        tvdbclient.remember_answers(False)
        phase.end()
    _write_duplicates(script_dir, tagged, say)
    if id_list and write:
        rules.write_id_list(id_list, unmatched_all, ids, program)
    stale = sorted(set(ids or {}) - seen) if id_list else []
    for base in stale:
        sys.stderr.write('ERROR: the id list names "%s", which is not a show '
                         "folder here - not applied\n" % base)
    if not write:
        say("Dry run: nothing was renamed. Pass -w to carry these out.")
    return 0


def _write_duplicates(script_dir: str, tagged: dict, say) -> None:
    listing = commands.logs_file(script_dir, DUPLICATES_LIST)
    duplicates = ["%s\n    %s" % (tag, "\n    ".join(folders))
                  for tag, folders in sorted(tagged.items())
                  if len(folders) > 1]
    if rules.write_lines(listing, "Shows kept in more than one folder:",
                         duplicates):
        say("WARNING: %d show(s) are kept in more than one folder - listed in "
            '"%s"' % (len(duplicates), listing))


def _write_tag_lists(script_dir: str, name: str, root: str, lists: dict,
                     held_back: list, write: bool, id_list: bool, say) -> None:
    def path(pattern: str) -> str:
        return commands.logs_file(script_dir, pattern % name)

    if held_back:
        rules.write_lines(path(CONFLICTS_LIST), "Renames held back, the name "
                          "already taken:", ["%s\n    -> %s" % pair
                                             for pair in held_back])
        say('%d rename(s) in "%s" were held back, the name already taken - '
            'listed in "%s"' % (len(held_back), root, path(CONFLICTS_LIST)))
    if id_list:
        return
    # A run that named them has their ids on the folders.
    modelled = {} if write else lists["modelled"]
    if lists["unmatched"] or modelled:
        rules.write_id_list(path(UNMATCHED_LIST), lists["unmatched"],
                            modelled=modelled)
    if modelled:
        say('%d show(s) in "%s" a model named - kept in "%s", so -O tagging '
            "-w -i with it asks no model again"
            % (len(modelled), root, path(UNMATCHED_LIST)))
    if lists["unmatched"]:
        say('%d show(s) in "%s" could not be identified - listed in "%s" to '
            "fill in by hand" % (len(lists["unmatched"]), root,
                                 path(UNMATCHED_LIST)))
    if rules.write_lines(path(AMBIGUOUS_LIST), "Shows more than one catalogue "
                         "entry fits - give the id with -i:",
                         lists["ambiguous"]):
        say('%d show(s) in "%s" fit more than one catalogue entry - listed in '
            '"%s"' % (len(lists["ambiguous"]), root, path(AMBIGUOUS_LIST)))
    if rules.write_lines(path(RENAMES_LIST), "Every rename the tagging %s:"
                         % ("made" if write else "would make"),
                         lists["hints"] + lists["renames"]):
        say('%d rename(s) in "%s" %s - listed in "%s"'
            % (len(lists["renames"]), root, "made" if write else "would be made",
               path(RENAMES_LIST)))
    if not write:
        rules.write_lines(path(NEAR_MISS_LIST), "What the catalogues were "
                          "asked about the shows left alone:", lists["near"])


# --- the subtitles -----------------------------------------------------------------

def _subtitles_only(program: str, script_dir: str, roots: list, names: list,
                    write: bool, wanted: tuple,
                    again: redo.Redo = redo.NOTHING) -> int:
    """The subtitles beside every episode tested, and with -w synced or
    thrown out and the missing ones downloaded - searched for by the show's
    IMDb id with the season and episode. A dry run unless -w."""
    return ingest_only.subtitles_only(
        program, script_dir, roots, names, write, wanted,
        done_path=SUBTITLES_DONE, list_pattern=SUBTITLES_LIST,
        done_key=seriesnames.series_key, item_label="episodes",
        item_singular="episode", log=log, again=again)


# --- the split -------------------------------------------------------------------

def multi_episode_files(root: str) -> list[str]:
    """The episode files under ``root`` that hold more than one episode."""
    return [path for path in rules.episode_files(root)
            if len(episodes.episodes_of(os.path.basename(path))) > 1]


# What reads an episode's pictures while its cuts are planned, settled once
# per process on the ladder's terms: the NVIDIA card's decode units where they
# answer for it (:func:`convert_video_probes.decode_ladder`), else the
# machine's own rung - iGPU, VideoToolbox, software. Where a read on the
# chosen decoder comes up short the span is read again on the CPU's
# (:func:`scenecuts.window_frames`), so this decides preference only.
_split_decode: list = []


def _episode_decode(path: str) -> tuple[str, ...]:
    if not _split_decode:
        from medialib.cli import convert_video_probes as probes
        from medialib.cli import convert_video_startup as cvstartup
        from medialib.lib import decodepool
        machine = cvstartup.machine_decode_rung()
        _split_decode.append(
            decodepool.rungs_for(probes.decode_ladder(path, machine), machine))
    return _split_decode[0]


def split_file(path: str, ram_root: str, say, meter_file: str = "",
               choose=None) -> str:
    """One multi-episode file cut into one file per episode, the original
    kept as "<name> - old.mkv"; "" when done, else why not."""
    name = os.path.basename(path)
    if editionchapters.holds_several(path):
        return ("it holds several cuts, whose chapters point into the whole "
                "file")
    found = episodes.episodes_of(name)
    season = found[0][0]
    try:
        show = _show_for(seriesnames.series_folder_of(path))
        if show is None:
            return ("its show is not identified, so there are no runtimes to "
                    "go by")
        show = seriesidentify.with_episodes(show, [season])
    except webqueue.NoAnswer as error:
        return "%s, so there are no runtimes to go by" % error
    runtimes = []
    for _season, number in found:
        episode = show.episode(season, number)
        if episode is None or not episode.runtime:
            return "the catalogue gives no runtime for episode %d" % number
        runtimes.append(episode.runtime * 60.0)
    length = float(movierules._duration_of(path) or 0)
    from medialib.lib import chapterdb
    existing = chapterdb.existing_chapters(path)
    chapters = [float(start) for start in existing.starts] if existing else []

    from medialib.lib import decodepool
    accel = decodepool.as_pool(_episode_decode(path))

    def read_window(start: float, span: float):
        from medialib.lib import scenecuts
        return (scenecuts.window_frames(path, start, span, accel),
                seriessplit.silences(path, start, span))

    transcript = _transcript_reader(path)
    pick = choose or (lambda expected, candidates: seriessplit.ask_model(
        expected, candidates, transcript, say, meter_file=meter_file))
    plan = seriessplit.plan_split(length, runtimes, chapters, read_window,
                                  pick)
    if not plan.cuts:
        return plan.reason
    say("  Cutting at " + plan.reason)
    scratch = tempfile.mkdtemp(prefix="split-", dir=ram_root)
    try:
        pattern = os.path.join(scratch, "piece.mkv")
        status, said = seriessplit.cut(path, plan.cuts, pattern)
        if status >= 2:
            return "mkvmerge could not cut it: " + said.splitlines()[-1:][0] \
                if said else "mkvmerge could not cut it"
        made = seriessplit.pieces(pattern, len(found))
        if not all(os.path.isfile(piece) for piece in made):
            return "mkvmerge did not write every piece"
        read = seriesnames.read_episode_name(name)
        series = read.series if read else seriesnames.series_folder_of(path)
        folder = os.path.dirname(path)
        targets = []
        for (_season, number), piece in zip(found, made, strict=True):
            episode = show.episode(season, number)
            target = os.path.join(folder, seriesnames.episode_name(
                series, season, [number], episode.title if episode else ""))
            if os.path.lexists(target):
                return "%s is already there" % os.path.basename(target)
            targets.append((piece, target))
        old = plexnames.old_name_for(path)
        if os.path.lexists(old):
            return '"%s" is already there' % os.path.basename(old)
        for piece, target in targets:
            failure = safety.put_in_place(piece, target)
            if failure:
                return "%s could not be written: %s" % (
                    os.path.basename(target), failure)
        os.rename(path, old)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return ""


def _transcript_reader(path: str):
    """What is said between two moments of ``path``, from a text subtitle
    beside it or inside it: the model's view of either side of a seam."""
    cues: list = []
    stem = os.path.splitext(path)[0]
    for name in sorted(os.listdir(os.path.dirname(path) or ".")):
        full = os.path.join(os.path.dirname(path), name)
        if full.startswith(stem + ".") and name.endswith(".srt"):
            cues = _read_srt(full)
            if cues:
                break

    def said(start: float, end: float) -> str:
        return " ".join(text for at, text in cues if start <= at < end)[:1200]
    return said


def _read_srt(path: str) -> list:
    import re
    stamp = re.compile(r"^(\d+):(\d+):(\d+)[,.](\d+)\s*-->")
    cues, at = [], None
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = stamp.match(line.strip())
                if match:
                    hours, minutes, seconds, millis = (int(group) for group
                                                       in match.groups())
                    at = hours * 3600 + minutes * 60 + seconds + millis / 1000
                elif line.strip() and at is not None \
                        and not line.strip().isdigit():
                    cues.append((at, line.strip()))
    except OSError:
        return []
    return cues


def _split_phase(state: movierun.Run, root: str, name: str, script_dir: str) -> None:
    files = multi_episode_files(root)
    if not files:
        log("  No file holds more than one episode")
        return
    left = []
    for path in files:
        log("Splitting: " + path)
        why = split_file(path, state.ram_root, log,
                         state.split_meter)
        if why:
            log("  Left whole: " + why)
            left.append("%s\n    %s" % (path, why))
        safety.exit_if_aborted()
    rules.write_lines(commands.logs_file(script_dir, SPLIT_LIST % name),
                      "Files holding several episodes, left whole:", left)


def _split_only(program: str, script_dir: str, roots: list,
                names: list) -> int:
    if tooldeps.require_tools(program, ["ffmpeg", "ffprobe", "mkvmerge",
                                        "curl"]):
        return 1
    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir("ingestSeries")
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])
    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()
    state = movierun.Run(script_dir=script_dir, ram_root=ram_root)
    for root, name in zip(roots, names, strict=True):
        with phaselog.Phase('%s in "%s"' % (SPLIT_PHASE, root), log=log):
            _split_phase(state, root, name, script_dir)
    return 0


# --- the commentary names --------------------------------------------------------

def commentary_episodes(root: str):
    """Every episode whose commentaries could be named, as ``(episode, the
    show folder's name without its id)``: the title and year a commentary's
    speakers are looked for under."""
    for path in rules.all_episode_files(root):
        folder = os.path.basename(seriesnames.series_folder_of(path))
        base, _tag = plexnames.untagged_base(folder)
        yield path, base


def _no_releases(_title: str, _year: str, _kind: str):
    """The disc database is not asked about an episode: it lists a show's
    commentaries per disc, not per episode, and naming a track after the
    wrong episode's speakers is worse than leaving it numbered."""
    return None


def _names_in(state_whisper, root: str, name: str, write: bool,
              script_dir: str, usage, whisper_provider=None) -> None:
    """``root``'s episodes' commentaries named. A show's episodes often have
    the same commentators, so those named from their speakers'
    introductions are asked about together, show by show."""
    commentarynaming._commentary_names_in(
        root, name, write, _no_releases, "", script_dir, queued=False,
        usage=usage, whisper=state_whisper,
        whisper_provider=whisper_provider, films=commentary_episodes,
        names_list=COMMENTARY_NAMES_LIST, by_show=True)


def _names_only(roots: list, names: list, write: bool,
                script_dir: str) -> int:
    """The commentary naming on its own: each episode's numbered
    commentaries named after the speakers who introduce themselves in their
    first minutes (a language model, under -A). A dry run unless -w."""
    say = ingest_only.preview_log(write, log)
    if not aicommentarynames.available():
        say("No model is set up to read who introduces themselves (run with "
            "-A, docs/models.md): every episode's commentaries stay numbered")
    usage = modelmeter.Usage()
    scratch_dirs: list[str] = []
    whisper = ingest_only.lazy_whisper_provider(
        "ingestSeries", scratch_dirs, log=log)
    try:
        ingest_only.abort_trap_dir("ingestSeriesNames.", scratch_dirs)
        for root, name in zip(roots, names, strict=True):
            with phaselog.Phase(
                    '%s in "%s"' % (startup.NAMING_PHASE, root)
                    + ("" if write else " - DRY RUN, nothing will be renamed"),
                    log=say):
                _names_in(None, root, name, write, script_dir, usage, whisper)
            safety.exit_if_aborted()
    finally:
        for directory in scratch_dirs:
            shutil.rmtree(directory, ignore_errors=True)
    if usage.requests:
        commentarynaming._report_commentary_names_usage(usage)
    if not write:
        say("Dry run: nothing was renamed. Pass -w to carry these out.")
    return 0


# --- the chapters ----------------------------------------------------------------

def show_title(episode: str) -> str:
    """The title an episode is looked up in the chapter archive by: its
    show's, once the tagging has given the show folder its id - "" before,
    when the title is only a guess."""
    read = seriesfolders.read_series_folder(
        os.path.basename(seriesnames.series_folder_of(episode)))
    return read.title if read.tag else ""


def _folded(text: str) -> str:
    return "".join(character for character in text.lower()
                   if character.isalnum())


def row_fits_for(episode: str, existing):
    """Which of the archive's sets are this episode's: filed under its show,
    and naming the episode - its token, or its title - in the set's title.
    A set that names neither is taken only for an episode that already has
    numbered chapters, where :func:`chapterdb.choose` then holds it to the
    same marks: sets of one show run to the same length episode after
    episode, and a length alone says nothing about which this is."""
    show = show_title(episode)
    found = episodes.episodes_of(os.path.basename(episode))
    read = seriesnames.read_episode_name(os.path.basename(episode))
    title = _folded(read.title) if read and len(read.title) > 3 else ""
    numbered = existing is not None and existing.kind == "numbered"

    def fits(row) -> bool:
        written = chapterdb._comparable(row.title)
        if not _folded(written).startswith(_folded(show)):
            return False
        theirs = episodes.episodes_of(written)
        if found and theirs:
            return theirs[0] == found[0]
        if title and title in _folded(written):
            return True
        return numbered
    return fits


def _chapter_phase(root: str, meter_file: str = "",
                   again: redo.Redo = redo.NOTHING) -> None:
    movies = rules.all_episode_files(root)
    with phaselog.Phase('looking up chapters for the episodes in "%s"' % root,
                        movies, log):
        if not movies:
            return
        again.announce(redo.CHAPTERS, movies)
        outcome = chapterdb.add_chapters(
            root, log, meter_file=meter_file, movies=movies,
            title_of=show_title, row_fits_for=row_fits_for, again=again)
        ingest_only.report_chapters({verdict: len(found)
                                     for verdict, found in outcome.items()},
                                    item_singular="episode", log=log)


# --- the carry-over from the media server's copy ----------------------------------

def episode_key(episode: str) -> tuple:
    """What an episode's carry-over is kept under for the run: its season
    folder (which the renames keep) and its season and episode."""
    found = episodes.episodes_of(os.path.basename(episode))
    return plexphase.folder_key(episode) + (found[0] if found else
                                            (os.path.basename(episode),))


def episode_edition(episode: str) -> tuple:
    """An episode's (edition, part): episodes have no edition."""
    read = seriesnames.read_episode_name(os.path.basename(episode))
    return "", read.part if read else ""


class _KeptEpisode(NamedTuple):
    folder: str
    read: seriesfolders.SeriesFolder
    season: int
    episode: int
    in_season: bool
    file_read: seriesfolders.SeriesFolder | None


class _EpisodeIndex(NamedTuple):
    by_id: dict
    by_title: dict
    by_folder: dict
    folder_shows: dict
    folder_read: dict
    tag_folders: dict


def _read_episodes(server) -> _EpisodeIndex:
    return _episode_index(server.episode_copies())


def _show_tags(folder: str, shows: Shows | None) -> list:
    """Every id the show an episode is of is known by, Plex spelling - the
    server may hold it under another catalogue's than the folder's."""
    tags = []
    match = plexnames.ID_TAG_RE.search(os.path.basename(folder))
    if match:
        tags.append(plexnames.canonical_id(match.group(0)))
    show = shows.of(folder) if shows is not None else None
    if show is not None:
        for provider, number in (("tmdb", show.tmdb), ("tvdb", show.tvdb),
                                 ("imdb", show.imdb)):
            if number and "{%s-%s}" % (provider, number) not in tags:
                tags.append("{%s-%s}" % (provider, number))
    return tags


def _kept_where(file: str) -> _KeptEpisode | None:
    """What a library file says it is, read off its own path and not off the
    server's match: its show's folder, the folder's read name, season and
    episode - None for a name that carries no episode token. A folder named
    with the bare season number ("Show/1") is a season when the file's own
    token is of that season."""
    basename = os.path.basename(file)
    found = episodes.episodes_of(basename)
    if not found:
        return None
    season, number = found[0]
    folder = os.path.dirname(file)
    name = os.path.basename(folder)
    in_season = (episodes.season_of_folder(name) is not None
                 or (name.isdigit() and int(name) == season))
    if in_season:
        folder = os.path.dirname(folder)
    read = seriesfolders.read_series_folder(os.path.basename(folder))
    ep = seriesnames.read_episode_name(basename)
    file_read = (seriesfolders.read_series_folder(ep.series)
                 if ep and ep.series else None)
    if not _folded(read.title) and (file_read is None
                                    or not _folded(file_read.title)):
        return None
    return _KeptEpisode(folder, read, season, number, in_season, file_read)


def _show_titles(episode: str, shows: Shows | None) -> tuple:
    """(titles, year, id tags) an episode's show is known by: its folder's,
    and the catalogue's where the show is identified."""
    folder = seriesnames.series_folder_of(episode)
    read = seriesfolders.read_series_folder(os.path.basename(folder))
    titles = [read.title]
    year = read.year
    show = shows.of(folder) if shows is not None else None
    if show is not None:
        titles += [show.title] + list(show.titles)
        year = year or show.year
    return ([title for title in titles if title], year,
            _show_tags(folder, shows))


def _names_this_show(read, titles: list, year: str, tags: list) -> bool:
    """Whether a library show folder, read, is named for the show known by
    ``titles``, ``year`` and ``tags``: its id tag where it carries one from a
    known provider, else its title, with a year that does not say otherwise."""
    return librarymatch.names_item(read.title, read.year, read.tag,
                                   titles, year, tags)


def _kept_names_show(kept: _KeptEpisode, titles: list, year: str,
                     tags: list) -> bool:
    """Whether a library episode's path names this show: its show folder, or
    (for a loose file sitting in an untagged, undated folder such as a
    library root) the show name in its own filename."""
    if _names_this_show(kept.read, titles, year, tags):
        return True
    if not kept.in_season and not kept.read.year and not kept.read.tag \
            and kept.file_read is not None:
        return _names_this_show(kept.file_read, titles, year, tags)
    return False


def _is_show_folder(kept: _KeptEpisode) -> bool:
    """Whether ``kept.folder`` looks like a dedicated folder for one show
    rather than a flat library root holding loose episodes of many shows."""
    if kept.in_season or kept.read.year or kept.read.tag:
        return True
    if kept.file_read is None or not kept.file_read.title:
        return True
    return bool(librarymatch.title_key_set((kept.read.title,))
                & librarymatch.title_key_set((kept.file_read.title,)))


def _moved_to(file: str) -> str:
    """Where a library file the server still lists is now, when it is no
    longer there: the same show's folder beside it - renamed, say, to carry
    its year and id - holding a video with the same episode token. "" where
    it is not found."""
    kept = _kept_where(file)
    if kept is None:
        return ""
    shelf = os.path.dirname(kept.folder)
    for name in librarymatch.folders_on(shelf):
        other = seriesfolders.read_series_folder(name)
        if not librarymatch.same_shelf_folder(
                kept.read.title, kept.read.year, kept.read.tag,
                other.title, other.year, other.tag):
            continue
        show = os.path.join(shelf, name)
        for _season, folder in [(None, show)] + seriesfolders.season_folders(show):
            for video in seriesfolders.videos_in(folder):
                if episodes.episodes_of(video)[:1] == [(kept.season, kept.episode)]:
                    return os.path.join(folder, video)
    return ""


def _copy_show_key(copy) -> tuple[str, ...]:
    """Stable identity for the show the server filed ``copy`` under."""
    tags = tuple(sorted(
        "{%s-%s}" % (provider, copy.show_ids[provider])
        for provider in ("tmdb", "tvdb", "imdb")
        if copy.show_ids.get(provider)))
    return tags or ("title:" + copy.show_title.casefold(),)


def _split_folder_fits(norm_folder: str, index: _EpisodeIndex,
                       titles: list, year: str, tags: list) -> bool:
    """Whether a library folder that the server split across multiple shows
    belongs to this show: either its folder name names this show, or it does
    not conflict on tag/year and does not specifically name one of the OTHER
    shows the server split it into."""
    read = index.folder_read.get(norm_folder)
    if read is None:
        return False
    if _names_this_show(read, titles, year, tags):
        return True
    if read.tag:
        canon = plexnames.canonical_id(read.tag)
        provider = librarymatch.tag_provider(canon)
        if provider and any(librarymatch.tag_provider(t) == provider
                            and t != canon for t in tags):
            return False
    if year and read.year and read.year != year:
        return False
    tag_set = set(tags)
    for show_key, show_title in index.folder_shows.get(norm_folder, {}).items():
        if any(t in tag_set for t in show_key):
            continue
        if show_title and librarymatch.names_item(
                read.title, read.year, "", [show_title], "", []):
            return False
    return True


def _copies_of(episode: str, index: _EpisodeIndex, shows: Shows | None,
               tags: list | None = None, notes: list | None = None,
               mismatches: librarymatch.MismatchLog | None = None) \
        -> list[tuple]:
    """The media server's copies of one episode kept anywhere but beside it,
    each as (copy, whether the server files it under this show).

    Found by the show's ids as the server matched them, by what the library's
    own files say they are - which finds a copy the server matched to another
    show - and by sibling seasons/episodes in a folder the server split across
    different shows. A copy the server files under this show whose own folder
    names another is the server's mistake, and is left out. A copy whose file
    has moved since the server's last scan is read where it is now. What was
    found wrong is said in ``notes`` and recorded in ``mismatches``."""
    found = episodes.episodes_of(os.path.basename(episode))
    if not found:
        return []
    season, number = found[0]
    titles, year, known_tags = _show_titles(episode, shows)
    show_label = titles[0] + (" (%s)" % year if year else "") if titles else ""
    if tags is None:
        tags = known_tags
    else:
        tags = list(tags) + [tag for tag in known_tags if tag not in tags]
    rescans = mismatches.rescans if mismatches is not None else None
    copies: list = []

    def add(copy, matched: bool) -> bool:
        copy = librarymatch.resolve_moved(copy, _moved_to, rescans, notes)
        if any(copy.key == seen.key and copy.files == seen.files
               for seen, _matched in copies) or any(
                librarymatch.same_folder_dir(file, episode)
                for file in copy.files):
            return False
        copies.append((copy, matched))
        return True

    def record_split(norm_folder: str, folder_path: str) -> None:
        if mismatches is None:
            return
        shows_in_folder = index.folder_shows.get(norm_folder, {})
        if len(shows_in_folder) > 1:
            names = ", ".join('"%s"' % title for title
                              in sorted(set(shows_in_folder.values())))
            mismatches.record(librarymatch.Mismatch(
                "split_folder", folder_path, names, show_label))

    for tag in tags:
        for copy in index.by_id.get((tag, season, number), ()):
            kept = _kept_where(copy.files[0]) if copy.files else None
            if kept is not None and not _kept_names_show(kept, titles,
                                                         year, tags):
                folder_base = os.path.basename(kept.folder)
                if notes is not None:
                    notes.append(
                        '  WARNING: the server files %s under this show, but '
                        'its folder is "%s" - left out; fix the match on the '
                        "server" % (copy.files[0], folder_base))
                if mismatches is not None:
                    mismatches.record(librarymatch.Mismatch(
                        "wrong_match", kept.folder,
                        '"%s"' % (show_label or copy.show_title),
                        folder_base, copy.files[0]))
                continue
            if add(copy, True) and kept is not None:
                record_split(os.path.normcase(kept.folder), kept.folder)

    for title_key in sorted(librarymatch.title_key_set(titles)):
        for copy in index.by_title.get((title_key, season, number), ()):
            kept = _kept_where(copy.files[0]) if copy.files else None
            if kept is None or not _kept_names_show(kept, titles, year, tags):
                continue
            matched = not tags or any(
                "{%s-%s}" % (provider, value) in tags
                for provider, value in copy.show_ids.items())
            if add(copy, matched):
                if not matched:
                    if notes is not None:
                        notes.append(_misfiled(copy))
                    if mismatches is not None:
                        mismatches.record(librarymatch.Mismatch(
                            "misfiled", kept.folder,
                            '"%s"' % copy.show_title,
                            '"%s"' % (show_label or kept.read.title),
                            copy.files[0]))
                record_split(os.path.normcase(kept.folder), kept.folder)

    # Same series folder split across different shows on the server: even when
    # the folder's own name did not match our titles (an abbreviation, say),
    # other seasons in that folder were matched to this show by the server.
    for tag in tags:
        for norm_folder in sorted(index.tag_folders.get(tag, ())):
            if len(index.folder_shows.get(norm_folder, ())) <= 1:
                continue
            if not _split_folder_fits(norm_folder, index, titles, year, tags):
                continue
            for copy in index.by_folder.get((norm_folder, season, number), ()):
                matched = any(
                    "{%s-%s}" % (provider, value) in tags
                    for provider, value in copy.show_ids.items())
                if add(copy, matched):
                    kept = _kept_where(copy.files[0]) if copy.files else None
                    folder_path = kept.folder if kept else norm_folder
                    if not matched:
                        if notes is not None:
                            notes.append(_misfiled(copy))
                        if mismatches is not None:
                            mismatches.record(librarymatch.Mismatch(
                                "misfiled", folder_path,
                                '"%s"' % copy.show_title,
                                '"%s"' % show_label,
                                copy.files[0] if copy.files else ""))
                    record_split(norm_folder, folder_path)
    return copies


def _misfiled(copy) -> str:
    """The line saying the server files a copy under another show than its
    own folder says."""
    return ('  WARNING: the server files %s under "%s" S%02dE%02d - its folder '
            "says this show; fix the match on the server"
            % (copy.files[0] if copy.files else copy.key, copy.show_title,
               copy.season, copy.episode))


def found_episode(shows: Shows | None, episode: str, index: _EpisodeIndex,
                  _tag: str = "") -> list:
    """The media server's copies of one episode, kept anywhere but beside
    it, as the carry-over reads a copy."""
    return [mediaserver.Copy(copy.key, Film(copy.show_title), copy.section,
                             "", copy.files)
            for copy, _matched in _copies_of(episode, index, shows)]


def start_carry(state: movierun.Run, root: str):
    """The carry-over of every episode under ``root`` from the media
    server's copy, looked up on a thread of its own from now on."""
    carry = carryphase.LibraryCarry(
        root, lambda: rules.episode_files(root), None, log, state.ram_root,
        state.keep_parts, read_library=_read_episodes,
        found_in=lambda episode, index, tag: found_episode(
            state.shows, episode, index, tag),
        key=episode_key, edition=episode_edition)
    carry.start()
    return carry


# --- the media server ------------------------------------------------------------

def _episode_index(copies: list) -> _EpisodeIndex:
    """The library's copies indexed by (show id, season, episode) as the
    server matched them, by every title key their own path carries (finding
    what the server matched wrongly), and by show folder (detecting folders
    the server split across different shows)."""
    by_id: dict = {}
    by_title: dict = {}
    by_folder: dict = {}
    folder_shows: dict = {}
    folder_read: dict = {}
    tag_folders: dict = {}
    for copy in copies:
        copy_tags = []
        for provider in ("tmdb", "tvdb", "imdb"):
            number = copy.show_ids.get(provider)
            if number:
                tag = "{%s-%s}" % (provider, number)
                copy_tags.append(tag)
                by_id.setdefault((tag, copy.season, copy.episode), []).append(
                    copy)
        kept = _kept_where(copy.files[0]) if copy.files else None
        if kept is None:
            continue
        title_candidates = [kept.read.title]
        if not kept.in_season and not kept.read.year and not kept.read.tag \
                and kept.file_read is not None and kept.file_read.title:
            title_candidates.append(kept.file_read.title)
        for key in librarymatch.title_key_set(title_candidates):
            by_title.setdefault((key, kept.season, kept.episode), []).append(
                copy)
        if _is_show_folder(kept):
            norm_folder = os.path.normcase(kept.folder)
            by_folder.setdefault(
                (norm_folder, kept.season, kept.episode), []).append(copy)
            folder_shows.setdefault(norm_folder, {})[
                _copy_show_key(copy)] = copy.show_title
            folder_read.setdefault(norm_folder, kept.read)
            for tag in copy_tags:
                tag_folders.setdefault(tag, set()).add(norm_folder)
    return _EpisodeIndex(by_id, by_title, by_folder, folder_shows,
                         folder_read, tag_folders)


def _rescan_folder(path: str) -> str:
    return (os.path.dirname(path)
            if seriesfolders.season_of(path) is not None else path)


def compare_roots(roots: list, say, state=None) -> int:
    """Every episode under ``roots`` held up against the media server's copy
    of it, found by the show's id and the season and episode; 1 where the
    server could not be asked. ``state`` is the full ingest's, whose episodes
    are said with what they carried over from their copy."""
    provider = mediaserver.provider()
    server = provider.local()
    say("%s: reading the show libraries at %s" % (provider.display, server.url))
    try:
        copies = server.episode_copies()
    except mediaserver.MediaServerError as error:
        say("%s: SKIPPED, the server could not be asked (%s) - %s"
            % (provider.display, error, provider.hint()))
        return 1
    say("%s: %d episode version(s) in the library" % (provider.display,
                                                      len(copies)))
    index = _episode_index(copies)
    shows = Shows()
    mismatches = librarymatch.MismatchLog()
    tally: dict = {}
    for root in roots:
        for path in rules.all_episode_files(root):
            verdict, places = _compare_episode(path, index, say, shows,
                                               mismatches, state)
            tally.setdefault(verdict, []).append((path, places))
    plexphase._report(tally, say)
    librarymatch.ask_rescans(server, provider.display, mismatches.rescans,
                             say, folder_for=_rescan_folder)
    mismatches.report(provider.display, say)
    return 0


def _compare_episode(path: str, index: _EpisodeIndex, say,
                     shows: Shows | None = None,
                     mismatches: librarymatch.MismatchLog | None = None,
                     state=None) -> tuple:
    say("%s: %s" % (mediaserver.provider().display, os.path.basename(path)))
    folder = os.path.basename(seriesnames.series_folder_of(path))
    match = plexnames.ID_TAG_RE.search(folder)
    found = episodes.episodes_of(os.path.basename(path))
    if not found:
        say("  not compared: no episode number in the file name")
        return "unread", []
    explicit_tags = [plexnames.canonical_id(match.group(0))] if match else None
    notes: list = []
    found_copies = _copies_of(path, index, shows, explicit_tags, notes,
                              mismatches)
    elsewhere = [copy for copy, _matched in found_copies]
    for note in notes:
        say(note)
    if not elsewhere:
        say("  not in the library")
        return "absent", []
    read = seriesnames.read_episode_name(os.path.basename(path))
    part = read.part if read else ""
    new = None if part else plexcompare.read_profile(path, "")
    carry = getattr(state, "carry", None)
    made = carry.plans.get(episode_key(path)) if carry is not None else None
    verdicts = []
    for copy in elsewhere:
        say("  in the library (%s):" % copy.section)
        for file in copy.files:
            say("    " + file)
        verdicts.append(plexphase._against(
            path, new, part, mediaserver.Copy(copy.key, Film(copy.show_title),
                                              copy.section, "", copy.files),
            say, state.carry_keeps if state is not None else None,
            made if made is not None and made.library in copy.files else None,
            getattr(state, "keep_parts", frozenset())))
    places = [file for copy in elsewhere for file in copy.files]
    for verdict in plexphase._INTEREST:
        if verdict in verdicts:
            return verdict, places
    return "unread", places


# --- the full ingest -------------------------------------------------------------

def converted_stem(stem: str) -> str:
    """The stem an episode's converted copy is written under: a second
    version of the episode, named the way the episode is."""
    naming = seriesnames.style_of(stem)
    if naming.version == "bracket":
        return "%s [%s]" % (stem, plexnames.CONVERTED_EDITION)
    return "%s - %s" % (stem, plexnames.CONVERTED_EDITION)


def _full_ingest(result, program: str, script_dir: str, roots: list,
                 names: list, kept: tuple, wanted: tuple,
                 keep_parts: frozenset, omit: frozenset) -> int:
    ffmpegselect.select_ffmpeg()
    ffmpegselect.report_ffmpeg_selection()
    tools = ["ffmpeg", "ffprobe", "mkvmerge", "mkvpropedit", "mediainfo"]
    if os.environ.get("tmdbApiKey") or tvdbclient.available():
        tools.append("curl")
    if result.values.get("extrasChapters"):
        tools += [spec for spec in tooldeps.command_tools("transcribe-audio")
                  if spec not in tools]
    if "layout" not in omit and discs.has_discs(roots):
        tools.append(discs.TOOL)
    if tooldeps.require_tools(program, tools):
        return 1
    extras_llm = None
    if result.values.get("extrasChapters"):
        extras_llm = chapterwork.model(program, "-A", log)
        if extras_llm is None:
            return 1
        ingest_only.announce_full_ingest(omit)
    subtitle_work = startup.settle_subtitle_work()
    quality = startup.settle_ffsubsync_quality() if subtitle_work else "no"
    if subtitle_work:
        startup.warn_without_subcleaner()
    if "ocr" not in omit:
        startup.warn_without_seconv()
    if not tvdbclient.available():
        log("tvdbApiKey is not set: a show TMDb cannot name is not asked of "
            "TheTVDB")

    ingestable = [root for root in roots
                  if movierules._files_below(root,
                                             matches=seriesfolders.is_video)
                  or ("layout" not in omit and discs.has_discs([root]))]
    for root in roots:
        if root not in ingestable:
            if len(roots) == 1:
                return safety.fail_no_relevant_input(
                    root, "episodes (.mkv, a video to remux, or a season's "
                    "discs)")
            log('Nothing this ingest can read under "%s" - skipped' % root)
    if not ingestable:
        return 1

    ramscratch.init_ram_base()
    ram_root, status = ramscratch.ram_scratch_dir("ingestSeries")
    if status != 0:
        return 1
    ramscratch.add_exit_cleanup([ram_root])
    statusline.init_status_line()
    console.Console(ram_root).activate()
    safety.init_safety_log(os.path.join(ram_root, "safetySkips.log"))
    durationcheck.init_log(os.path.join(ram_root, "lengthMismatch.log"))
    disk_turns = diskturn.init(os.path.join(ram_root, "diskTurns"))
    tmdbclient.remember_answers()
    tvdbclient.remember_answers()
    skips = safety.RunSkipLog()
    safety.init_abort_flag(os.path.join(ram_root, "abortRequested"))
    safety.trap_run_abort()
    ocr_usage = modelmeter.Usage()
    ads_meter = os.path.join(ram_root, "subtitleAds.meter")
    judge_usage = modelmeter.Usage()
    names_usage = modelmeter.Usage()
    unsure: list = []
    orphans: list = []

    def recap() -> None:
        safety.report_safety_skips()
        durationcheck.report()
        whisper_lib.report_fallbacks(ram_root)
        movierun._report_commentary_orphans(orphans)
        startup.report_unsure_commentaries(unsure)
        if judge_usage.requests:
            startup.report_commentary_judge_usage(judge_usage)
        if ocr_usage.requests:
            startup.report_ocr_usage(ocr_usage)
        startup.report_subtitle_ads_usage(ads_meter)
        if names_usage.requests:
            commentarynaming._report_commentary_names_usage(names_usage)

    safety.set_run_footer(recap)
    whisper: typing.Mapping = {}
    if subtitle_work:
        whisper = commentarytranscription.whisper_plan(ram_root)
    shows = Shows()
    tagged: dict = {}
    fragments_file, _ok = cleannamesindividually.fragments_file_for()
    state = movierun.Run(
        script_dir=script_dir, ram_root=ram_root, skips=skips,
        fragments_file=fragments_file, whisper=whisper,
        ffsubsync_quality=quality, long_names=None, unfixed_movies=[],
        unsure_commentaries=unsure, disk_turns=disk_turns,
        scratch_headroom=0, ocr_usage=ocr_usage,
        commentary_judge_usage=judge_usage, bonus_meter="",
        commentary_names_usage=names_usage,
        convert_remuxes=bool(result.values.get("convertRemuxes")),
        keep_parts=keep_parts, omit_phases=omit, extras_llm=extras_llm,
        again=result.values["again"],
        film_year_meter="", film_tags=None, carry=None,
        keep_languages=kept, subtitle_languages=wanted,
        tagged=tagged, commentary_orphans=orphans,
        items=rules.episode_files, languages_of=shows.languages_of,
        shows=shows, split_meter=os.path.join(ram_root, "split.meter"),
        ai=bool(result.values.get("extrasChapters")))
    listed = dict(zip(roots, names, strict=True))
    try:
        with aisubtitleads.metering(ads_meter):
            for root in ingestable:
                _ingest(state, root, subtitle_work, listed[root])
        if "tagging" not in omit:
            _write_duplicates(script_dir, tagged, log)
        if rules.write_lines(
                commands.logs_file(script_dir, COMMENTARY_ORPHANS_LIST),
                "Commentary transcripts with no matching track:",
                orphans):
            log('Commentary transcript(s) with no matching track in the '
                'episode, listed in "%s"' % commands.logs_file(
                    script_dir, COMMENTARY_ORPHANS_LIST))
        state.again.finish()
    finally:
        tmdbclient.remember_answers(False)
        tvdbclient.remember_answers(False)
        diskturn.adopt("")
        ramscratch.run_exit_cleanup()
    return workerpool.exit_status(1 if durationcheck.failures() else 0)


class _NoTags(lanes.FilmTags):
    """What the subtitle lane asks for ids, for a run that only has it test
    what is on the disk: an episode is searched for once its show is named."""

    def __init__(self) -> None:
        super().__init__("")

    def tags(self) -> dict:
        return {}


def _start_sidecar_lane(state: movierun.Run, root: str, locks, row):
    """The subtitles that arrived beside the episodes tested and synced on a
    thread of their own, each before its episode's remux takes it in - or
    None, without an ffsubsync that can say how sure it is."""
    if state.ffsubsync_quality == "no":
        return None

    def test(films: list) -> list:
        return subtitlefiles.download_subs_for(
            films, (), movierules.MAX_SYNC_OFFSET,
            movierules.MAX_SYNC_QUALITY_OFFSET, state.ffsubsync_quality, log,
            wanted=state.subtitle_languages, check_existing=True)

    lane = lanes.SubtitleLane(root, rules.episode_files(root), test, locks,
                              log, row, film_tags=_NoTags(),
                              check_existing=True)
    log("Subtitles: testing pre-existing sidecars ahead, on a thread of "
        "their own")
    lane.start()
    return lane


def _ingest(state: movierun.Run, root: str, subtitle_work: bool, name: str) -> None:
    omit: frozenset = state.omit_phases
    log("Starting ingest: " + root)
    held = len(state.skips.skips)
    named_remuxes = _lay_out(state, root, omit, remux_ahead=True)

    # Each show asked for now, so the remux keeps the language the show was
    # made in; the names are written only at the end.
    if state.shows is not None and (os.environ.get("tmdbApiKey")
                                    or tvdbclient.available()):
        for show in rules.shows_in(root):
            state.shows.of(show)

    # Before anything is made of the files: what follows treats each episode as
    # a file of its own, and a file already improved is not split.
    if "split" in omit:
        phaselog.omitted(SPLIT_PHASE, "-o split", log)
    elif state.ai:
        with phaselog.Phase(SPLIT_PHASE, log=log):
            _split_phase(state, root, name, state.script_dir)
    else:
        # Each file keeps its range name.
        phaselog.not_opted_in(SPLIT_PHASE, "-A", log)

    # The server's copies looked up and measured against while the phases up
    # to the lanes run, as ingest-movies does.
    state.carry = None
    if startup.has_tool("curl") and "plex" not in omit:
        state.carry = start_carry(state, root)

    if "roles" in omit:
        phaselog.omitted("measuring the subtitle roles", "-o roles", log)
    with phaselog.Phase("refreshing mkv tags and track flags", log=log):
        muxphase.update_tags(root, roles="roles" not in omit,
                             original_of=state.known_original_language,
                             remux_ahead=True)
    if "junk" not in omit:
        layoutphase.cleanup(root)

    listening = "listening for commentaries the files do not flag"
    if subtitle_work and "commentary" not in omit:
        with phaselog.Phase(listening, log=log):
            movierun._detect_commentaries(state, root)
    elif subtitle_work:
        phaselog.omitted(listening, "-o commentary", log)
    else:
        phaselog.missing(listening, startup.NO_SUBTITLE_TOOLS, log)

    carrying = ("settling what each episode carries over from the media "
                "server's copy")
    if state.carry is not None:
        with phaselog.Phase(carrying, log=log):
            state.carry.settle(state.carry_keeps, state.carry_names,
                               subtitle_work)
    elif "plex" in omit:
        phaselog.omitted(carrying, "-o plex", log)
    else:
        phaselog.missing(carrying, "curl is not installed", log)

    locks = lanes.FilmLocks()
    row = console.LaneRow((trackmodel.lossless_audio_target(), "whisper",
                           "remux", "subs", "chapters"))
    run_console = console.current()
    run_console.show(row.render, travels=False)
    testing = None
    if subtitle_work and "subtitles" not in omit:
        testing = _start_sidecar_lane(state, root, locks, row)
    try:
        movierun._films_in_lanes(state, root, subtitle_work, locks, row,
                                 fetching=testing,
                                 commentary_work=subtitle_work
                                 and "commentary" not in omit)
    finally:
        if testing is not None:
            testing.finish()
        run_console.hide()
    movierun.mux_what_is_left(root)

    naming = "naming shows and episodes (Plex/Jellyfin naming)"
    if "tagging" in omit:
        phaselog.omitted(naming, "-o tagging", log)
    elif not (os.environ.get("tmdbApiKey") or tvdbclient.available()):
        phaselog.missing(naming, "neither tmdbApiKey nor tvdbApiKey is set",
                         log)
    else:
        with phaselog.Phase(naming, log=log):
            lists = tag_shows(root, True, log, state.skips, shows=state.shows,
                              tagged=state.tagged)
            _write_tag_lists(state.script_dir, name, root, lists,
                             state.skips.skips[held:], True, False, log)
    # Before the converted copies, which take their title from the episode's.
    with phaselog.Phase(startup.TITLE_PHASE, log=log):
        muxphase.retitle(root)

    if "subtitles" in omit:
        phaselog.omitted(startup.DOWNLOAD_PHASE, "-o subtitles", log)
    elif subtitle_work:
        with phaselog.Phase(startup.DOWNLOAD_PHASE, log=log):
            subtitlefiles.download_subs(
                root, subtitlefiles.providers_to_ask(),
                movierules.MAX_SYNC_OFFSET, movierules.MAX_SYNC_QUALITY_OFFSET,
                state.ffsubsync_quality, log, wanted=state.subtitle_languages)
    else:
        phaselog.missing(startup.DOWNLOAD_PHASE, startup.NO_SUBTITLE_TOOLS,
                         log)

    if "commentary" in omit:
        phaselog.omitted(startup.NAMING_PHASE, "-o commentary", log)
    else:
        with phaselog.Phase(startup.NAMING_PHASE, log=log):
            _names_in(state.whisper or None, root, name, True,
                      state.script_dir, state.commentary_names_usage)
    chapters = "looking up chapters"
    if "chapters" in omit:
        phaselog.omitted(chapters, "-o chapters", log)
    elif not startup.has_tool("curl"):
        phaselog.missing(chapters, "curl is not installed", log)
    else:
        _chapter_phase(root, os.path.join(state.ram_root,
                                          "chapterdb-model.jsonl"),
                       state.again)

    comparing = "comparing with the media server"
    if "plex" in omit:
        phaselog.omitted(comparing, "-o plex", log)
    elif not startup.has_tool("curl"):
        phaselog.missing(comparing, "curl is not installed", log)
    else:
        with phaselog.Phase(comparing, log=log):
            compare_roots([root], log, state)

    if state.convert_remuxes:
        convertphase.convert_remuxes(root, named_remuxes, state.ram_root,
                                     state.script_dir, log,
                                     films=rules.all_episode_files,
                                     converted=converted_stem)
        safety.exit_if_aborted()
    else:
        phaselog.not_opted_in(convertphase.PHASE, convertphase.OPTION, log)

    if "junk" not in omit:
        layoutphase.cleanup(root)
    safety.print_run_footer()
    log("Ingest complete: " + root)


def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


if __name__ == "__main__":
    sys.exit(cli())
