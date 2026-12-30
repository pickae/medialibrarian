"""ingest-series: a library of television shows, sorted, named and improved
in place.

The counterpart of ingest-movies for shows. What works on one video file is
the movie ingest's, called as it is - the track flags, the lossless audio, the
commentary, the improved-copy remux, the subtitles' sync test, the backups.
What answers "which show is this, and what is each episode called" is this
module's: the layout of series, season and extras folders, and the tagging
that names a show from TMDb (or TheTVDB) and its episodes from the
catalogue's titles.

This module holds the decisions - what a folder is, where a file goes, what
it is renamed to; ``ingest_series_run`` carries them out.
"""

from __future__ import annotations

import collections
import os
import re
import sys
from collections.abc import Mapping
from typing import NamedTuple

from medialib import commands
from medialib.cli import ingest_movies as movies
from medialib.cli import ingest_movies_layout as layoutphase
from medialib.lib import (
    aibonuscategory,
    clioptions,
    enums,
    episodes,
    languages,
    llmroster,
    mediafacts,
    phaselog,
    plexnames,
    redo,
    releaseyear,
    safety,
    seriesfolders,
    seriesidentify,
    seriesnames,
    subtitletracks,
    titlematch,
    treewalk,
)
from medialib.lib.runlog import log

USAGE_HEAD = """Usage:
    {program} [options] <seriesDir>...

    seriesDir     directory holding the shows to ingest, or one show's own
                  folder. Several may be given: each is worked through in
                  full, one after the other, in the order they were typed.
                  With tagging each gets lists of its own, named after it.

    Options
    -------"""

# What -R does again: the chapters of the films or episodes and the extras,
# the names of the extras the model was asked about, and the subtitles recorded
# as done.
REDO_PARTS = (redo.CHAPTERS, redo.NAMES, redo.SUBTITLES)

OPT_SPEC = """
r |  | also convert the remuxes, last of all, with convert-video -k,
                  writing each converted copy beside its episode as a second
                  version of it. The episode itself is left as it is. A full
                  ingest only.
k | [part] | keep <part>, taking nothing away: audio (lossless audio stays
                  lossless), tracks (no track is dropped) and dv (a dual-layer
                  Dolby Vision profile 7 keeps its enhancement layer),
                  comma-separated; a bare -k keeps all three. Cannot be
                  combined with -r.
o | [phase] | omit <phase> from a full ingest: junk, subtitles, ocr,
                  roles, commentary, chapters, plex, tagging and split,
                  comma-separated; a bare -o omits all nine.
O | <phases> | do only these phases, each on its own, over the whole tree
                  below each folder given, in the order typed and stopping at
                  the first that fails: layout, roles, ocr, tagging,
                  subtitles, commentary, names, chapters, extras-chapters,
                  split, plex and backups, comma-separated. Cannot be
                  combined with -r, -k or -o.
A |  | let language models help (docs/models.md): in a full ingest
                  also chapter the extras that have no chapters and split
                  the files holding several episodes, and in any run let the
                  track, commentary, subtitle and extras steps ask a model.
                  Without -A none is asked, and -O extras-chapters and -O
                  split are refused.
""" + redo.option(REDO_PARTS).replace(" " * 20, " " * 18) + """
P | <text> | with -A: your own instructions for the chapters and for
                  names. For the extras' chapters, where they start and how
                  they are titled, e.g. "a chapter per scene"; the model then
                  reasons at medium effort and may search the web where it
                  can. For chapters from ChapterDB, which set an episode
                  gets and how its titles are translated. For names, those
                  of extras whose file names say nothing, of numbered
                  commentaries, and of the speakers in their transcripts.
                  They make no step ask a model that would not, and no other
                  step is given them. With -O, one of layout, commentary,
                  names, chapters and extras-chapters has to be named.
w |  | with -O layout, tagging, subtitles, names or backups: carry
                  out what their dry run only lists. On its own it is refused.
i | <file> | a list a dry run left, read back: with -O tagging the
                  unmatched list, filled in with ids - a TMDb number,
                  tvdb-<number> or an IMDb id; with -O layout the layout
                  plan, as you edited it. A dry run unless -w is given."""

OPT_VARS = ("r:convertRemuxes P:instructions "
            "w:writeTags i:idList k:keepParts o:omitPhases "
            "O:onlyPhases R:redo")
OPT_COLUMN = 18
OPT_LONG = ("r:convert-remuxes P:prompt w:write "
            "i:ids k:keep o:omit O:only R:redo")

# The single-phase sweeps -O names, in the order the page lists them.
ONLY_PHASES = ("layout", "roles", "ocr", "tagging", "subtitles", "commentary",
               "names", "chapters", "extras-chapters", "split", "plex",
               "backups")

# Of those, the ones whose dry run -w carries out.
ONLY_WRITES = ("layout", "tagging", "subtitles", "names", "backups")

# Of those, the ones that ask a language model, and so need -A.
ONLY_NEEDS_AI = ("extras-chapters", "split")

# The phases a full ingest can be told to omit with -o.
OMIT_PHASES = ("junk", "subtitles", "ocr", "roles", "commentary",
               "chapters", "plex", "tagging", "split")

USAGE_TAIL = """

    Phases
    ------
    A full ingest runs all but backups (and extras-chapters and split
    without -A), and remuxes each episode once into an improved copy,
    keeping the original as "<name> - old.mkv". An episode that is not
    Matroska is written into it by that same remux. -O runs them one at a
    time.
    junk             deletes release junk (movieJunkExtensions) and samples
    layout           rips a season's discs (an .iso, or a VIDEO_TS or BDMV
                     folder) into its episodes and extras, keeping the disc;
                     remuxes into Matroska, sorts the episodes into Season
                     folders, the specials into Season 00 and the extras into
                     the folders the servers read; with -O a dry run that
                     lists its moves, unless -w
    roles            puts the subtitles' forced and SDH flags right
    ocr              reads picture subtitles into text (seconv)
    tagging          names each show from TMDb, or TheTVDB (tmdbApiKey,
                     tvdbApiKey), and each episode after its title
    subtitles        downloads, syncs and tests the subtitles spokenLanguages
                     names
    commentary       finds and transcribes the commentary tracks (whisper)
    names            names numbered commentaries after who introduces
                     themselves in them (-A)
    chapters         gives the episodes their disc's chapters from ChapterDB
    extras-chapters  chapters the extras by the language model (-A)
    split            cuts a file holding several episodes into one per
                     episode, where the model confirms the seam (-A)
    plex             compares each episode with the media server's copy,
                     and carries over what it lacks
    backups          drops the (old) originals whose copies pass the checks

    Dependencies
    ------------
    Required: ffmpeg, mkvtoolnix, mediainfo. The optional tools, and what a
    run does without each, are in docs/requirements.md.

    Everything else: docs/commands/ingest-series.md"""

# The words a release writes after its title, which a show's name is cut
# before: a resolution, a source, a codec.
_RELEASE_WORDS = re.compile(
    r"(?<![A-Za-z0-9])(?:2160p|1080p|1080i|720p|576p|480p|4k|uhd|bluray|"
    r"blu-ray|bdrip|brrip|web-?dl|webrip|web|hdtv|dvdrip|dvd|remux|x264|"
    r"x265|h\.?264|h\.?265|hevc|avc|complete)(?![A-Za-z0-9])", re.I)
_YEAR_WORD = re.compile(r"(?<![0-9])\(?([12][0-9]{3})\)?(?![0-9])")


def spec(program: str) -> clioptions.Spec:
    omit_arm = ("^(" + "|".join(OMIT_PHASES) + ")(,("
                + "|".join(OMIT_PHASES) + "))*$")
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        flags=("optionalArg:k:^(audio|tracks|dv)(,(audio|tracks|dv))*$"
               " optionalArg:o:" + omit_arm),
        column=OPT_COLUMN,
        tail=USAGE_TAIL,
        no_args_with_credits=False,
        no_args_stream="stderr",
    ))


# --- reading a release's name -------------------------------------------------

def show_title_of(name: str) -> tuple[str, str]:
    """(title, year) a release's file or folder name gives its show: what
    stands before the episode or season token, the year it writes, or the
    first release word - with dots and underscores read as spaces. A number
    that cannot be a release year (:func:`releaseyear.plausible`) is read as
    the end of the title instead."""
    stem = name
    if "." in name and enums.lower_extension_of(name) in (
            "mkv", *enums.SOURCE_VIDEO_EXTENSIONS):
        stem = os.path.splitext(name)[0]
    stem = plexnames.ID_TAG_RE.sub(" ", stem)
    text = stem if " " in stem.strip() else stem.replace(".", " ")
    text = text.replace("_", " ")
    span = episodes.episode_span(text)
    cut = span[0] if span and span[0] else len(text)
    for pattern in (episodes.EPISODE, episodes.CROSS_EPISODE,
                    episodes.NAMES_SEASON, _RELEASE_WORDS):
        match = pattern.search(text)
        if match and match.start() > 0:
            cut = min(cut, match.start())
    head = text[:cut]
    year = ""
    years = list(_YEAR_WORD.finditer(head))
    if years and years[-1].start() > 0:
        last = years[-1]
        if releaseyear.plausible(last.group(1)):
            year = last.group(1)
            head = head[:last.start()]
        else:
            # A year no work can have is the end of the title: "Show 2099".
            head = head[:last.start()] + " " + last.group(1) \
                + head[last.end():]
    title = " ".join(head.replace(" - ", " ").split()).strip(" -.[(")
    return title, year


def show_folder_name(title: str, year: str) -> str:
    return seriesnames.safe_title(title) + (" (%s)" % year if year else "")


# --- the walk ------------------------------------------------------------------

def is_one_show(root: str) -> bool:
    """Whether a folder handed to the run is one show's own folder rather
    than a library of them: it holds season folders, it is itself named for
    a season, or the episodes loose in it are of a show its own name names.
    A folder of loose episodes named for something else - "Downloads" - is a
    library they are sorted out of."""
    name = os.path.basename(root.rstrip("/\\"))
    if not seriesfolders.looks_like_series(root):
        return False
    if seriesfolders.season_folders(root) \
            or episodes.season_of_folder(name) is not None:
        return True
    # Read as a release names itself, so a season pack handed over whole
    # ("Show.S02.1080p") is the show it is a season of.
    own = show_title_of(name)[0]
    for video in seriesfolders.videos_in(root):
        title, _year = show_title_of(video)
        if title and own and titlematch.equivalent(title, own):
            return True
    return False


def shows_in(root: str) -> list[str]:
    """The show folders a run works through under ``root``: ``root`` itself
    when it is one show, else every show directly under it."""
    if is_one_show(root):
        return [*nested_shows(root), root]
    found = []
    for name in sorted(movies._names_in(root)):
        path = os.path.join(root, name)
        if not name.startswith(".") and os.path.isdir(path) \
                and not treewalk.is_held_out(path):
            # Before the folder they are in, which a rename moves.
            found += nested_shows(path)
            if seriesfolders.looks_like_series(path):
                found.append(path)
    return found


def nested_shows(folder: str) -> list[str]:
    """The shows kept one level down: every show in a folder that is none
    itself - a collection of a presenter's, a franchise's - and, in a show's
    own folder, the ones its episodes are not of ("Show/Its Spin-off/1")."""
    if plexnames.is_bonus_folder_name(os.path.basename(folder.rstrip("/\\"))):
        return []
    own = "" if not seriesfolders.looks_like_series(folder) \
        else show_title_of(os.path.basename(folder.rstrip("/\\")))[0]
    found = []
    for name in sorted(movies._names_in(folder)):
        path = os.path.join(folder, name)
        if name.startswith(".") or not os.path.isdir(path) \
                or plexnames.is_bonus_folder_name(name) \
                or treewalk.is_held_out(path) \
                or episodes.NAMES_SEASON.search(name) \
                or seriesfolders.season_of(path) is not None \
                or not seriesfolders.looks_like_series(path):
            continue
        title = title_its_files_give(path)[0]
        if own and not seriesfolders.season_folders(path) \
                and (not title or is_part_of(title, own, name)):
            continue
        found.append(path)
    return found


def is_part_of(title: str, show: str, folder: str) -> bool:
    """Whether the episodes titled ``title`` in a sub-folder called
    ``folder`` are the surrounding ``show``'s: under its title, or one that
    only adds to it ("Show XL") where the folder does not name that show of
    its own ("Show/Junior High" of "Show Junior High")."""
    if titlematch.equivalent(title, show):
        return True
    theirs = titlematch.normalize_title(title).split()
    ours = titlematch.normalize_title(show).split()
    called = set(titlematch.normalize_title(folder).split())
    return theirs[:len(ours)] == ours and not called & set(theirs[len(ours):])


def title_its_files_give(show: str) -> tuple[str, str]:
    """(title, year) of the show most of a folder's episodes are named for,
    or ("", "") where no title is on most of them."""
    named = [show_title_of(os.path.basename(path)) for path
             in _episode_paths(show)
             if episodes.has_episode_token(os.path.basename(path))
             and not names_no_show(os.path.basename(path))]
    if not named:
        return "", ""
    counted = collections.Counter(titlematch.normalize_title(title)
                                  for title, _year in named)
    spelled, times = counted.most_common(1)[0]
    if not spelled or times * 2 <= len(named):
        return "", ""
    theirs = [one for one in named
              if titlematch.normalize_title(one[0]) == spelled]
    return collections.Counter(theirs).most_common(1)[0][0]


def _episode_paths(show: str) -> list[str]:
    """The episode videos in a show folder and its season folders."""
    return [os.path.join(folder, name) for folder in
            [show, *(path for _s, path in seriesfolders.season_folders(show))]
            for name in seriesfolders.videos_in(folder)
            if not seriesnames.is_inline_extra(name)]


def not_shows_in(root: str) -> list[str]:
    """The folders directly under ``root`` that hold a video somewhere but
    that the run does not take for a show - no season folder it can read,
    no episode tokens - and that no film guard is holding out: what every
    show phase passes over without a word unless it is said."""
    if is_one_show(root):
        return []
    found = []
    for name in movies._names_in(root):
        path = os.path.join(root, name)
        if os.path.isdir(path) and not name.startswith(".") \
                and not plexnames.is_bonus_folder_name(name) \
                and not treewalk.is_held_out(path) \
                and not seriesfolders.looks_like_series(path) \
                and not nested_shows(path) \
                and any(seriesfolders.is_video(file) for _parent, _dirs, files
                        in os.walk(path) for file in files):
            found.append(path)
    return found


def films_in(root: str, duration=None) -> list[str]:
    """The folders under ``root`` that hold a film rather than a show - the
    reverse guard, ingest-series' skipping of what ingest-movies is for."""
    if is_one_show(root):
        return []
    found = []
    for name in movies._names_in(root):
        path = os.path.join(root, name)
        if os.path.isdir(path) and not name.startswith(".") \
                and not seriesfolders.looks_like_series(path) \
                and not plexnames.is_bonus_folder_name(name) \
                and seriesfolders.looks_like_film(path, duration):
            found.append(path)
    return found


def _is_episode_video(name: str) -> bool:
    return (plexnames.is_video_name(name)
            and not plexnames.is_kept_copy(name)
            and not seriesnames.is_inline_extra(name))


def episode_files(root: str, say=None) -> list[str]:
    """Every episode file under ``root`` the per-file phases work through:
    the videos of every show's seasons (and any loose in a show folder),
    Matroska or not yet, not the extras, not a kept or converted copy. One already
    improved is skipped, and said so to ``say``."""
    from medialib.cli import ingest_movies_run as movierun
    found = []
    for show in shows_in(root):
        folders = [show] + [path for _season, path
                            in seriesfolders.season_folders(show)]
        for folder in folders:
            for name in sorted(movies._names_in(folder)):
                path = os.path.join(folder, name)
                if not os.path.isfile(path) or not _is_episode_video(name):
                    continue
                improved = movierun._already_improved(path)
                if improved:
                    if say:
                        say("Already improved, left as it is: %s - %s"
                            % (path, improved))
                    continue
                found.append(path)
    return found


def all_episode_files(root: str, say=None) -> list[str]:
    """:func:`episode_files`, improved or not."""
    found: list[str] = []
    for show in shows_in(root):
        for folder in [show] + [path for _season, path
                                in seriesfolders.season_folders(show)]:
            found.extend(os.path.join(folder, name)
                         for name in sorted(movies._names_in(folder))
                         if os.path.isfile(os.path.join(folder, name))
                         and _is_episode_video(name))
    return found


def extras_files(root: str) -> list[str]:
    """Every extra under ``root`` that can be given chapters: bonus-folder
    videos (at show or season level) and inline episode extras
    (``<episode>-deleted.mkv``, ``<episode>-featurette.mkv``, ...)."""
    found: list[str] = []
    seen: set[str] = set()
    for directory in [root] + movies._folders_below(root):
        if movies.is_bonus_folder(directory):
            for path in movies._files_below(
                    directory,
                    matches=lambda name: (name.endswith(".mkv")
                                          and not plexnames.is_kept_copy(name))):
                if path not in seen:
                    seen.add(path)
                    found.append(path)
    for show in shows_in(root):
        folders = [show] + [path for _season, path
                            in seriesfolders.season_folders(show)]
        for folder in folders:
            for name in sorted(movies._names_in(folder)):
                path = os.path.join(folder, name)
                if (os.path.isfile(path) and name.endswith(".mkv")
                        and not plexnames.is_kept_copy(name)
                        and seriesnames.is_inline_extra(name)
                        and path not in seen):
                    seen.add(path)
                    found.append(path)
    return found


def episodes_on_disk(show: str, durations=None) -> seriesidentify.OnDisk:
    """What a show folder holds, as the identification asks it: {season:
    {episode numbers}}, and with ``durations`` each episode's length."""
    held: dict = {}
    lengths: dict = {}
    for season, numbers, path in _episodes_with_numbers(show):
        held.setdefault(season, set()).update(numbers)
        if durations is not None and len(numbers) == 1:
            lengths[(season, numbers[0])] = durations(path)
    measure = None
    if durations is None:
        def measure():
            return episodes_on_disk(show, movies._running_time_of)
    return seriesidentify.OnDisk(held, lengths, measure=measure)


def _episodes_with_numbers(show: str):
    """(season, episode numbers, path) for every episode video of a show
    whose name or folder says which it is."""
    for season_number, folder in [(None, show)] + seriesfolders.season_folders(show):
        for name in sorted(movies._names_in(folder)):
            path = os.path.join(folder, name)
            if not os.path.isfile(path) or not seriesfolders.is_video(name) \
                    or seriesnames.is_inline_extra(name):
                continue
            found = episodes.episodes_of(name)
            if found:
                yield found[0][0], tuple(number for _s, number in found), path
                continue
            number = episodes.numbered_episode(name)
            if number is not None and season_number is not None:
                yield season_number, (number,), path


# --- the layout ----------------------------------------------------------------

def _move(source: str, target: str, skips) -> bool:
    """One rename, refused - and recorded - where the target is taken."""
    if os.path.lexists(target):
        if os.path.normcase(source) != os.path.normcase(target):
            skips.record(source, target)
            return False
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        os.rename(source, target)
    except OSError:
        return False
    skips.renamed(source, target)
    phaselog.worked()
    return True


def _merge_folder(source: str, target: str, skips) -> None:
    """``source``'s contents moved into ``target``, which is there already;
    a name taken in it is left behind and recorded."""
    for name in movies._names_in(source):
        from_path = os.path.join(source, name)
        to_path = os.path.join(target, name)
        if os.path.isdir(from_path) and os.path.isdir(to_path):
            _merge_folder(from_path, to_path, skips)
        else:
            _move(from_path, to_path, skips)
    try:
        os.rmdir(source)
    except OSError:
        return
    phaselog.worked()


def _rename_folder(source: str, target: str, skips) -> str:
    """A folder renamed, or merged into the one of that name already there.
    Answers where its contents now are."""
    if os.path.normcase(os.path.abspath(source)) \
            == os.path.normcase(os.path.abspath(target)):
        if source != target:
            # Only the case differs: two steps, or the system takes it for
            # one name.
            step = target + ".renaming"
            if _move(source, step, skips):
                _move(step, target, skips)
        return target
    if os.path.isdir(target):
        _merge_folder(source, target, skips)
        return target
    return target if _move(source, target, skips) else source


def names_no_show(name: str) -> bool:
    """Whether an episode's name starts at its episode token: "S01E02.mkv"."""
    span = episodes.episode_span(name)
    return span is not None \
        and not any(letter.isalnum() for letter in name[:span[0]])


def _same_show(named: tuple[str, str], shows: list) -> tuple[str, str] | None:
    """The one of ``shows`` that ``named`` - (title, year) - is: the same
    title however it is spelled, and the same year where both give one. None
    where none is, or an undated name could be either of two."""
    found = [show for show in shows if titlematch.equivalent(named[0], show[0])
             and (named[1] == show[1] or not named[1] or not show[1])]
    exact = [show for show in found if show[1] == named[1]]
    if exact:
        return exact[0]
    return found[0] if len(found) == 1 else None


def loose_episodes_into_shows(root: str, skips) -> int:
    """A loose episode file directly under a library folder - and its
    sidecars - put in a folder for its show, named for what its name says
    the show is. One whose name says no show ("S01E02.mkv") goes with the
    others where they are all of one show, and stays where it is otherwise.
    Answers how many were moved."""
    if is_one_show(root):
        return 0
    loose = {name: ("", "") if names_no_show(name) else show_title_of(name)
             for name in sorted(movies._names_in(root))
             if os.path.isfile(os.path.join(root, name))
             and seriesfolders.is_video(name)
             and episodes.has_episode_token(name)}
    shows: list[tuple[str, str]] = []
    # The dated spellings first, for an undated one to be read as.
    for named in sorted(loose.values(), key=lambda named: not named[1]):
        if named[0] and _same_show(named, shows) is None:
            shows.append(named)
    moved = 0
    for name, named in loose.items():
        path = os.path.join(root, name)
        show = _same_show(named, shows) if named[0] \
            else shows[0] if len(shows) == 1 else None
        if show is None:
            continue
        folder = os.path.join(root, show_folder_name(*show))
        if _move(path, os.path.join(folder, name), skips):
            moved += 1
            _move_sidecars(root, name, folder, skips)
    return moved


def _move_sidecars(folder: str, video: str, target: str, skips) -> None:
    """The sidecars in ``folder`` of the video named ``video``
    (:func:`plexnames.sidecar_names`) moved into ``target`` after it."""
    for other in plexnames.sidecar_names(sorted(movies._names_in(folder)),
                                         video):
        if os.path.isfile(os.path.join(folder, other)):
            _move(os.path.join(folder, other), os.path.join(target, other),
                  skips)


def season_packs_into_shows(root: str, skips) -> int:
    """A folder directly under a library that is one season of a show - a
    season pack, "Show.S02.1080p.BluRay" - made that show's "Season 02"
    inside a folder for the show. Answers how many were moved."""
    if is_one_show(root):
        return 0
    moved = 0
    for name in sorted(movies._names_in(root)):
        path = os.path.join(root, name)
        if not os.path.isdir(path) or plexnames.is_bonus_folder_name(name):
            continue
        if seriesfolders.season_folders(path):
            continue
        match = episodes.NAMES_SEASON.search(name)
        if match is None or match.start() == 0 \
                or not seriesfolders.videos_in(path):
            continue
        title, year = show_title_of(name)
        if not title:
            continue
        season = int(match.group(1))
        target = os.path.join(root, show_folder_name(title, year),
                              seriesnames.season_folder_name(season))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        _rename_folder(path, target, skips)
        moved += 1
    return moved


def season_folders_named(show: str, skips) -> int:
    """Every season folder of a show named ``Season NN`` - "S1", "Staffel
    2", "Series 3", "Specials" - merged where two name one season. Answers
    how many were renamed."""
    renamed = 0
    for name in sorted(movies._names_in(show)):
        path = os.path.join(show, name)
        if not os.path.isdir(path):
            continue
        season = seriesfolders.season_of(path)
        if season is None:
            match = episodes.NAMES_SEASON.search(name)
            if match is None or plexnames.is_bonus_folder_name(name) \
                    or not seriesfolders.videos_in(path):
                continue
            season = int(match.group(1))
        wanted = seriesnames.season_folder_name(season)
        if name != wanted:
            _rename_folder(path, os.path.join(show, wanted), skips)
            renamed += 1
    return renamed


def episodes_into_seasons(show: str, skips) -> int:
    """Every loose episode of a show - and its sidecars - moved into the
    season folder its token names; a special (season 0) into Season 00.
    Answers how many were moved."""
    moved = 0
    for name in sorted(movies._names_in(show)):
        path = os.path.join(show, name)
        if not os.path.isfile(path) or not seriesfolders.is_video(name):
            continue
        found = episodes.episodes_of(name)
        if not found:
            continue
        folder = os.path.join(show, seriesnames.season_folder_name(found[0][0]))
        stem = os.path.splitext(name)[0]
        for other in sorted(movies._names_in(show)):
            if other == name or not other.startswith(stem) \
                    or not os.path.isfile(os.path.join(show, other)):
                continue
            if other[len(stem):len(stem) + 1] in (".", " ", "-"):
                _move(os.path.join(show, other), os.path.join(folder, other),
                      skips)
        if _move(path, os.path.join(folder, name), skips):
            moved += 1
    return moved


def _episode_for(season_folder: str, found: list) -> str:
    """The episode video in ``season_folder`` holding the first of
    ``found``'s (season, episode)."""
    for name in sorted(movies._names_in(season_folder)):
        if not _is_episode_video(name) and not seriesfolders.is_video(name):
            continue
        if seriesnames.is_inline_extra(name):
            continue
        theirs = episodes.episodes_of(name)
        if theirs and theirs[0] == found[0] \
                and movies.bonus_category_for(
                    episodes.EPISODE.sub(" ", name)) == "":
            return os.path.join(season_folder, name)
    return ""


def extras_sorted(show: str, skips) -> int:
    """A show's extras put where the servers read them.

    At series and season level, a folder of extras ("Extras", "Bonus",
    "Featurettes") is sorted into the category folders: by the innermost
    folder that names a category, else by the movie ingest's keywords, what
    neither places staying in "Featurettes". One kept by season in a show's
    folder - "Featurettes/Season 2" - goes into that season's. An extra that
    names an episode - "S01E02 Deleted Scene" - is that episode's own, and is
    put beside it named after it, ``<episode>-deleted.mkv``. A video in a
    season folder that carries an episode token AND a bonus keyword, beside
    the episode itself, is the same. Answers how many were moved.
    """
    moved = 0
    levels = [show] + [path for _season, path
                       in seriesfolders.season_folders(show)]
    for level in levels:
        for name in sorted(movies._names_in(level)):
            folder = os.path.join(level, name)
            if not os.path.isdir(folder):
                continue
            folded = enums.shell_lower(name)
            if not (folded.endswith(("extras", "bonus", "featurettes"))
                    or plexnames.is_bonus_folder_name(name)):
                continue
            for parent, dirs, files in os.walk(folder):
                dirs[:] = [name for name in dirs if not treewalk.is_held_out(
                    os.path.join(parent, name))]
                if treewalk.is_held_out(parent):
                    continue
                for file in sorted(files):
                    if not seriesfolders.is_video(file):
                        continue
                    path = os.path.join(parent, file)
                    moved += _place_extra(show, level, path, file, skips)
        if level != show:
            for name in sorted(movies._names_in(level)):
                path = os.path.join(level, name)
                if not os.path.isfile(path) or not seriesfolders.is_video(name) \
                        or seriesnames.is_inline_extra(name):
                    continue
                found = episodes.episodes_of(name)
                category = movies.bonus_category_for(
                    episodes.EPISODE.sub(" ", os.path.splitext(name)[0]))
                if not found or not category:
                    continue
                episode = _episode_for(level, found)
                if episode and episode != path:
                    moved += _inline(path, episode, category, skips)
        featurettes = os.path.join(level, "Featurettes")
        if os.path.isdir(featurettes) and aibonuscategory.enabled():
            resolved_models, _why = llmroster.optional(llmroster.BONUS_CATEGORY)
            if resolved_models:
                remaining = sorted(
                    name for name in movies._names_in(featurettes)
                    if seriesfolders.is_video(name)
                    and os.path.isfile(os.path.join(featurettes, name))
                    and not movies.bonus_category_for(name))
                if remaining:
                    title, year = show_title_of(
                        os.path.basename(os.path.normpath(show)))
                    facts_map = {
                        name: mediafacts.probe(os.path.join(featurettes, name))
                        for name in remaining
                    }
                    answered = aibonuscategory.classify_many(
                        remaining,
                        film_title=title,
                        film_year=year,
                        media_facts_map=facts_map,
                        allow_search=True,
                        models=resolved_models,
                    )
                    for name, subfolder in zip(remaining, answered, strict=True):
                        if not subfolder:
                            continue
                        target_dir = os.path.join(level, subfolder)
                        os.makedirs(target_dir, exist_ok=True)
                        dest = safety.unique_suffix_path(
                            os.path.join(target_dir, name))
                        movies._rename_quiet(
                            os.path.join(featurettes, name), dest)
                        moved += 1
    layoutphase._remove_empty_below(show)
    return moved


# The categories that say no more than "an extra": in these folders the
# file's own name is asked first.
_ANY_EXTRA = ("Featurettes", "Other")


def _category_of(show: str, level: str, path: str) -> str:
    """The category folder an extra belongs in: what the innermost folder
    between it and ``level`` names, else what its own name says."""
    title, _year = show_title_of(os.path.basename(os.path.normpath(show)))
    own = movies.bonus_category_for(os.path.basename(path))
    folders = os.path.relpath(os.path.dirname(path), level).split(os.sep)
    for folder in reversed(folders):
        category = _category_named(folder, title)
        if category in _ANY_EXTRA:
            return own or category
        if category:
            return category
    return own or "Featurettes"


# "Seasons 1-3", "Season 1 & 2": the season a name gives is not the only one.
_MORE_SEASONS = re.compile(r"\s*(?:[-–&+,]|to|and)\s*[0-9]{1,3}(?![0-9])",
                           re.IGNORECASE)


def _level_of(show: str, level: str, path: str) -> str:
    """The folder an extra's category folder belongs in: the season folder of
    the season a folder between it and the show names, where the show has
    one, else ``level``."""
    if level != show:
        return level
    held: dict[int, str] = {}
    for season, folder in seriesfolders.season_folders(show):
        held.setdefault(season, folder)
    folders = os.path.relpath(os.path.dirname(path), level).split(os.sep)
    for folder in reversed(folders):
        match = episodes.NAMES_SEASON.search(folder)
        if match:
            if _MORE_SEASONS.match(folder, match.end()):
                return level
            return held.get(int(match.group(1)), level)
    return level


def _category_named(folder: str, title: str) -> str:
    """The category a folder's name gives - "Interviews", "Bloopers" - or
    "". The show's ``title`` in it is not read: "Short Pier Extras"."""
    for category in movies.BONUS_FOLDER_NAMES:
        if enums.shell_lower(folder) == enums.shell_lower(category):
            return category
    words = " ".join(re.split(r"[ ._]+", enums.shell_lower(folder)))
    if title:
        words = words.replace(enums.shell_lower(title), " ")
    return movies.bonus_category_for(words)


def _place_extra(show: str, level: str, path: str, name: str, skips) -> int:
    found = episodes.episodes_of(name)
    category = _category_of(show, level, path)
    if found:
        season_folder = os.path.join(
            show, seriesnames.season_folder_name(found[0][0]))
        episode = _episode_for(season_folder, found) \
            if os.path.isdir(season_folder) else ""
        if episode:
            return _inline(path, episode, category, skips)
    target = safety.unique_suffix_path(os.path.join(
        _level_of(show, level, path), category, name))
    if os.path.dirname(path) == os.path.dirname(target):
        return 0
    return 1 if _move(path, target, skips) else 0


def _inline(path: str, episode: str, category: str, skips) -> int:
    """An episode's own extra put beside it, named after it."""
    stem = os.path.splitext(os.path.basename(episode))[0]
    folder = os.path.dirname(episode)
    number = 1
    while True:
        name = seriesnames.inline_extra_name(
            stem, category, number,
            "." + enums.lower_extension_of(path))
        if not os.path.lexists(os.path.join(folder, name)):
            break
        number += 1
    return 1 if _move(path, os.path.join(folder, name), skips) else 0


def subtitles_beside(show: str, skips) -> int:
    """Every subtitle a release kept in a "Subs" folder - per episode, or
    named for one - moved beside its episode as ``<episode>.<xx>.srt``.
    Answers how many were moved."""
    moved = 0
    for parent, dirs, files in os.walk(show):
        dirs[:] = [name for name in dirs
                   if not plexnames.is_bonus_folder_name(name)
                   and not treewalk.is_held_out(os.path.join(parent, name))]
        if "subs" not in enums.shell_lower(parent):
            continue
        for file in sorted(files):
            if enums.lower_extension_of(file) not in ("srt", "ass", "ssa",
                                                      "sub", "idx", "vtt"):
                continue
            path = os.path.join(parent, file)
            relative = os.path.relpath(path, show)
            found = episodes.episodes_of(relative)
            if not found:
                continue
            season_folder = os.path.join(
                show, seriesnames.season_folder_name(found[0][0]))
            episode = _episode_for(season_folder, found) \
                if os.path.isdir(season_folder) else ""
            if not episode:
                continue
            code = _subtitle_language(file)
            if not code:
                continue
            stem = os.path.splitext(episode)[0]
            role = ("forced" if languages.is_forced_name(file)
                    else "sdh" if languages.is_sdh_name(file) else "full")
            target = subtitletracks.sidecar_name(stem, code, role)
            if enums.lower_extension_of(file) != "srt":
                target = target[:-len("srt")] + enums.lower_extension_of(file)
            if _move(path, target, skips):
                moved += 1
    layoutphase._remove_empty_below(show)
    return moved


def _subtitle_language(name: str) -> str:
    """The language a subtitle's file name says it is in, as code2."""
    stem = os.path.splitext(name)[0]
    for piece in reversed(re.split(r"[ ._\-\[\]()]+", stem)):
        if not piece:
            continue
        code = languages.code_from_tag(piece) if len(piece) in (2, 3) else ""
        if code:
            return code
        code = languages.code_from_name(piece)
        if code:
            return code
    return ""


# --- the tagging ---------------------------------------------------------------

class Rename(NamedTuple):
    """One rename the tagging makes: a file, or a folder."""

    source: str
    target: str


def episode_numbers(path: str, show: seriesidentify.Show | None) \
        -> tuple[int, tuple] | None:
    """(season, episode numbers) of one episode file: its token, or a date
    the catalogue aired one on, or "Episode N" in its season folder."""
    name = os.path.basename(path)
    found = episodes.episodes_of(name)
    if found:
        return found[0][0], tuple(number for _season, number in found)
    if show is not None:
        day = episodes.date_of(name)
        if day is not None:
            dated = show.by_date(day.isoformat())
            if dated is not None:
                return dated[0], (dated[1],)
    season = episodes.season_of_folder(os.path.basename(os.path.dirname(path)))
    number = episodes.numbered_episode(name)
    if season is not None and number is not None:
        return season, (number,)
    return None


def keeps_its_name(name: str, show: seriesidentify.Show, season: int,
                   numbers, beyond: Mapping) -> bool:
    """Whether an episode is of a season holding more than the catalogue
    lists, and its name does not bear the catalogue's title out: the two may
    count the season differently, and the title written would be another
    episode's."""
    if not beyond.get(season):
        return False
    episode = show.episode(season, numbers[0])
    title = titlematch.normalize_title(episode.title) if episode else ""
    return not title or title not in titlematch.normalize_title(name)


def plan_renames(show_path: str, show: seriesidentify.Show,
                 spelling: str = "") -> list[Rename]:
    """Every rename that names a show folder for the catalogue's show: the
    episodes (with their sidecars) first, then the season folders, then the
    series folder itself - each episode named after the catalogue's title of
    its first episode. ``spelling`` is the title to write, where the
    folder's own spelling of the show is one the catalogue knows.

    What is named right for the other server is left alone where this one reads
    it: every episode, and a folder with its id in curly brackets."""
    provider, number = show.tag_provider()
    tag = plexnames.id_tag(provider, number)
    title = spelling or show.title
    base = seriesnames.safe_title(title) + (" (%s)" % show.year
                                            if show.year else "")
    renames: list[Rename] = []
    beyond = seriesidentify.beyond(show.seasons, episodes_on_disk(show_path))
    for _season, folder in [(None, show_path)] \
            + seriesfolders.season_folders(show_path):
        names = sorted(movies._names_in(folder))
        # The files of each episode, and what each is called in every style.
        found: dict[tuple, dict[str, list[str]]] = {}
        for name in names:
            path = os.path.join(folder, name)
            # A converted copy is an episode of its own, a second version; a
            # kept original follows its episode as a sidecar.
            if not os.path.isfile(path) or seriesnames.is_inline_extra(name) \
                    or not (seriesfolders.is_video(name)
                            or plexnames.is_converted_copy(name)):
                continue
            numbers = episode_numbers(path, show)
            if numbers is None:
                continue
            season, eps = numbers
            if keeps_its_name(name, show, season, eps, beyond):
                continue
            read = seriesnames.read_episode_name(name)
            version = read.version if read else ""
            part = read.part if read else ""
            episode = show.episode(season, eps[0])
            episode_title = episode.title if episode else ""
            extension = os.path.splitext(name)[1].lower()
            found.setdefault((season, tuple(eps)), {})[name] = [
                seriesnames.episode_name(base, season, eps, episode_title,
                                         extension, part, version, style)
                for style in seriesnames.styles()]
        for files in found.values():
            # Copies of one episode are read as such where they are named alike.
            if any(list(files) == list(alike)
                   for alike in zip(*files.values(), strict=True)):
                continue
            for name, (wanted, *_others) in files.items():
                if wanted == name:
                    continue
                renames.append(Rename(os.path.join(folder, name),
                                      os.path.join(folder, wanted)))
                renames.extend(_sidecar_renames(
                    folder, names, os.path.splitext(name)[0],
                    os.path.splitext(wanted)[0], name))
    for season, folder in seriesfolders.season_folders(show_path):
        wanted = seriesnames.season_folder_name(season)
        if os.path.basename(folder) != wanted:
            renames.append(Rename(folder, os.path.join(show_path, wanted)))
    folder_name = plexnames.folder_name(base, tag)
    # Both servers read an id in curly brackets.
    if os.path.basename(show_path.rstrip("/\\")) not in (
            folder_name, plexnames.folder_name(base, plexnames.canonical_id(tag))):
        renames.append(Rename(show_path, os.path.join(
            os.path.dirname(show_path.rstrip("/\\")), folder_name)))
    return renames


def _sidecar_renames(folder: str, names: list, stem: str, wanted: str,
                     own: str) -> list[Rename]:
    """The files that follow an episode's name: its subtitles and
    transcripts (``<stem>.…``), its kept original (``<stem> - old.mkv``, or its own extension) and
    its own extras (``<stem>-deleted.mkv``)."""
    found = []
    for other in names:
        if other == own or not other.startswith(stem):
            continue
        rest = other[len(stem):]
        kept = rest.lower().startswith(
            plexnames.KEPT_SUFFIXES)
        extra = rest.startswith("-") and seriesnames.is_inline_extra(other)
        if rest.startswith(".") or kept or extra:
            found.append(Rename(os.path.join(folder, other),
                                os.path.join(folder, wanted + rest)))
    return found


def carry_out(renames: list[Rename], skips, log=log) -> int:
    """The renames made, in order; a target already there is refused and
    recorded - a folder there already is merged into. Answers how many were
    made."""
    done = 0
    moved: dict = {}
    for rename in renames:
        source = moved.get(rename.source, rename.source)
        if os.path.isdir(source):
            target = _rename_folder(source, rename.target, skips)
            if target != source:
                moved[rename.source] = target
                done += 1
                log("  %s -> %s" % (os.path.basename(source),
                                    os.path.basename(target)))
            continue
        if _move(source, rename.target, skips):
            done += 1
            log("  %s -> %s" % (os.path.basename(source),
                                os.path.basename(rename.target)))
    return done


def duplicate_targets(renames: list[Rename]) -> list[tuple[str, list]]:
    """The targets two files would both be renamed to: one episode kept
    twice, which the tagging leaves for someone to choose between."""
    seen: dict = {}
    for rename in renames:
        seen.setdefault(os.path.normcase(rename.target), []).append(
            rename.source)
    return [(target, sources) for target, sources in seen.items()
            if len(sources) > 1]


def order_hint(show: seriesidentify.Show) -> str:
    """What someone has to set on the server for a show the catalogue numbers
    in an order other than TMDb's aired one - "" where nothing."""
    if show.group:
        return ('numbered as TMDb\'s "%s" episode group, not its seasons - a '
                "server reading TMDb's seasons shows other episodes' titles"
                % show.group)
    if show.source == "tmdb" or show.order in ("aired", "default", "official"):
        return ""
    order = seriesidentify.ORDER_NAMES.get(show.order, show.order)
    return ("set the show's episode ordering to TheTVDB %s (Plex: the show's "
            "Episode ordering; Jellyfin: the TheTVDB plugin)" % order)


def id_tag_for(text: str) -> tuple[str, str]:
    """A hand-written id as (provider, number): a bare number is TMDb's,
    "tvdb-81189" TheTVDB's, "tt…" IMDb's - ("", "") for anything else."""
    text = text.strip().strip("{}[]()")
    match = re.fullmatch(r"(?:(tmdb|tmdbid|tvdb|tvdbid|imdb|imdbid)-)?"
                         r"(tt[0-9]+|[0-9]+)", text, re.I)
    if not match:
        return "", ""
    number = match.group(2)
    if number.lower().startswith("tt"):
        return "imdb", number.lower()
    provider = (match.group(1) or "tmdb").lower()[:4]
    if provider == "imdb":
        return "", ""
    return provider, number


def read_id_list(path: str, blank: list | None = None) -> dict | None:
    """The filled-in unmatched list as {folder name: (provider, number)}, or
    None when it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="surrogateescape") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    found: dict = {}
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, _tab, rest = line.partition("\t")
        written = rest.partition("\t")[0].partition("#")[0]
        parsed = id_tag_for(written)
        if not name.strip():
            continue
        if parsed[0]:
            found[name.strip()] = parsed
        elif blank is not None:
            blank.append(name.strip())
    return found


def write_id_list(path: str, names: list, ids: dict | None = None,
                  program: str = "ingest-series",
                  modelled: dict | None = None) -> bool:
    """The unmatched list: the ids filled in, then the shows still blank.
    ``modelled`` are the shows a model named, {name: (id, what it read)},
    each written with its id for the run that reads the list back."""
    lines = [
        "# Shows neither TMDb nor TheTVDB could identify on their own.",
        "# Put the id after the tab - a TMDb number, tvdb-<number> or an",
        "# IMDb id (tt...) - and run the tagging again with",
        "#   %s -O tagging -i <this file> <library>" % program,
        "# adding -w once the dry run reads right. Lines still blank are",
        "# simply the ones still to do.",
    ]
    def written(provider: str, number: str) -> str:
        return "%s-%s" % (provider, number) if provider == "tvdb" else number

    if modelled:
        lines.append("# Rows marked '# model' were named by one: keep the id "
                     "to use it, or clear it.")
    for name, (one, reason) in sorted((modelled or {}).items()):
        lines.append("%s\t%s\t# model: %s" % (name, written(*one),
                                              " ".join(reason.split())))
    for name, one in sorted((ids or {}).items()):
        lines.append("%s\t%s" % (name, written(*one)))
    for name in names:
        if name not in (ids or {}):
            lines.append(name + "\t")
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except OSError:
        return False
    return True


def write_lines(path: str, header: str, lines: list) -> bool:
    """A worklist: its header, then a line per entry. No entries removes
    the one an earlier run left."""
    if not lines:
        try:
            os.remove(path)
        except OSError:
            pass
        return False
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8",
                  errors="surrogateescape") as handle:
            handle.write("# " + header + "\n")
            handle.write("\n".join(lines) + "\n")
    except OSError:
        return False
    return True


if __name__ == "__main__":
    from medialib.cli import ingest_series_run
    raise SystemExit(ingest_series_run.main(
        sys.argv[1:], commands.program_name(ingest_series_run.__name__),
        commands.script_dir()))
