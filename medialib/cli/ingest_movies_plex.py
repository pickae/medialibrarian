"""The Plex comparison: each film ingested looked for in the Plex library -
by the id tag the tagging gave it, by its title and year where it has none -
and, where the library has it already, said where, and held up against it
(see :mod:`medialib.lib.plexcompare`).

On its own (-p) nothing is changed, on disk or on the server: each film says
what an ingest would take from the library's copy (:mod:`medialib.lib.plexcarry`),
and what it would not and why. In a full ingest the carry-over has been made
by then (:mod:`medialib.cli.ingest_movies_carry`), and the verdict is of the
film as the run leaves it - a MIXED one still MIXED for what could not be
carried, said under it. The closing count lists every film the library has,
MIXED first, each with where its library copy is.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from medialib.cli import ingest_movies as rules
from medialib.lib import (
    aieditions,
    chapterdb,
    commentarytranscription,
    filmfolders,
    llmclient,
    llmroster,
    mediaserver,
    modelmeter,
    plexcarry,
    plexcompare,
    plexnames,
    subtiming,
)

__all__ = ["compare_roots", "folder_key", "timing_of", "transcripts_beside"]

# How each verdict is said, and counted at the end.
_VERDICTS = {
    "absent": ("not in the library", "not in the library"),
    "new": ("the NEW file is better in every respect: the existing one can go",
            "better than the library's"),
    "old": ("the EXISTING file is better in every respect: the new one adds "
            "nothing", "worse than the library's"),
    "same": ("equivalent: nothing to gain either way", "equivalent"),
    "mixed": ("MIXED: each has something the other lacks", "MIXED"),
    "different": ("a DIFFERENT VERSION of the film: keep both, as editions",
                  "a different version"),
    "unread": ("in the library, but not compared", "not compared"),
}


# The order the closing summary lists the duplicates in: the ones that need
# work first.
_INTEREST = ("mixed", "different", "new", "old", "same", "unread")


@dataclass
class _EditionContext:
    """Shared state for suggesting edition names across one compare_roots run."""

    searchers: Sequence[llmclient.Llm] | None = None
    resolved: bool = False
    meter_file: str = ""
    tally: modelmeter.Tally = field(default_factory=modelmeter.Tally)
    spans: modelmeter.Spans = field(default_factory=modelmeter.Spans)
    cut_entries: list | None = None
    cut_suggestions: dict[str, list[str]] | None = None

    def ladder(self) -> Sequence[llmclient.Llm]:
        if self.searchers is not None:
            return self.searchers
        if not self.resolved:
            self.resolved = True
            ladder, _why = llmroster.optional(llmroster.AMBIGUOUS_EDITIONS)
            self.searchers = ladder
        return self.searchers or ()


def compare_roots(roots: list, log, keeps_for=None, carried=None,
                  keep_parts: frozenset = frozenset(), *,
                  cut_entries: list | None = None,
                  cut_suggestions: dict[str, list[str]] | None = None,
                  meter_file: str = "",
                  searchers: Sequence[llmclient.Llm] | None = None) -> int:
    """Every film under each folder of ``roots`` compared with the library;
    1 where the server could not be asked at all.

    ``keeps_for`` says, of a film, which of the library copy's soundtracks
    its improved copy would keep (every language, when not given) - what the
    carry-over an ingest would make is worked out with. ``carried`` are the
    carry-overs a full ingest made, by :func:`folder_key`: a film with one is
    said with what it took rather than what it would. ``keep_parts`` are the
    -k parts a full ingest was told to keep, of which this decides two:
    ``audio`` encodes nothing of what it carries, and ``tracks`` takes an
    audio description whatever the soundtracks."""
    provider = mediaserver.provider()
    server = provider.local()
    log("%s: reading the library at %s" % (provider.display, server.url))
    try:
        copies = server.copies()
    except mediaserver.MediaServerError as error:
        log("%s: SKIPPED, the server could not be asked (%s) - %s"
            % (provider.display, error, provider.hint()))
        return 1
    log("%s: %d film version(s) in the library" % (provider.display, len(copies)))
    index = _index(copies)
    edition_ctx = _EditionContext(
        searchers=searchers,
        resolved=searchers is not None,
        meter_file=meter_file,
        cut_entries=cut_entries,
        cut_suggestions=cut_suggestions,
    )
    tally: dict = {}
    for root in roots:
        for movie in films(root):
            verdict, places = _compare_film(movie, index, copies, log,
                                            keeps_for, carried or {},
                                            keep_parts, edition_ctx)
            tally.setdefault(verdict, []).append((movie, places))
    _report(tally, log)
    if edition_ctx.tally.requests and not meter_file:
        log("Ambiguous-editions model over the run: "
            + modelmeter.rate_line("all", edition_ctx.spans.seconds,
                                   edition_ctx.tally))
    return 0


def _server() -> str:
    """What the log calls the server the library is read from."""
    return mediaserver.provider().display


def films(root: str) -> list:
    """The main movie of every film folder under ``root``, improved or not:
    no bonus material, no copy an improvement kept."""
    found: list[str] = []
    for directory in [root] + rules._folders_below(root):
        if rules.is_bonus_folder(directory):
            continue
        base, _tag = plexnames.untagged_base(os.path.basename(directory.rstrip("/")))
        names = [name for name in rules._names_in(directory)
                 if os.path.isfile(os.path.join(directory, name))]
        found.extend(os.path.join(directory, name)
                     for name in plexnames.one_film_in(base, names))
    return found


def folder_key(movie: str) -> tuple:
    """A film as its carry-over is known by from the moment it is made to the
    end of the run: its folder's inode, which the tagging's renames keep."""
    try:
        found = os.stat(os.path.dirname(os.path.abspath(movie)))
    except OSError:
        return ()
    return found.st_dev, found.st_ino


def _fold(title: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", title.casefold())


def _index(copies: list) -> dict:
    index: dict = {}
    for copy in copies:
        for key in ({"{imdb-%s}" % copy.film.imdb} if copy.film.imdb else set()) \
                | ({"{tmdb-%s}" % copy.film.tmdb} if copy.film.tmdb else set()):
            index.setdefault(key, []).append(copy)
    return index


def _found(movie: str, index: dict, copies: list, tag: str = "") -> tuple:
    """The library's copies of the film, and how they were found. A copy kept
    in the film's own folder is the film itself, or a version beside it on
    purpose, and is not a duplicate. ``tag`` is the id the tagging will give a
    folder that carries none yet."""
    directory = os.path.dirname(os.path.abspath(movie))
    stem = os.path.splitext(os.path.basename(movie))[0]
    match = (plexnames.ID_TAG_RE.search(stem)
             or plexnames.ID_TAG_RE.search(os.path.basename(directory)))
    found_tag = (plexnames.canonical_id(match.group(0)) if match else tag)
    if found_tag:
        candidates, how = index.get(found_tag, []), "by its id " + found_tag
    else:
        base, _tag = plexnames.untagged_base(os.path.basename(directory))
        year = plexnames.year_of(base)
        title = _fold(plexnames.untitled_base(base, year))
        candidates = [copy for copy in copies if year and copy.film.year == year
                      and title in {_fold(name) for name in copy.film.titles}]
        how = "by title and year (the film carries no id)"
    elsewhere = [copy for copy in candidates
                 if not any(os.path.dirname(os.path.abspath(path)) == directory
                            for path in copy.files)]
    return elsewhere, how


def _compare_film(movie: str, index: dict, copies: list, log,
                  keeps_for=None, carried=None,
                  keep_parts: frozenset = frozenset(),
                  edition_ctx: _EditionContext | None = None) -> tuple:
    """The film's verdict, and the files of its library copies."""
    log("%s: %s" % (_server(), os.path.basename(movie)))
    found, how = _found(movie, index, copies)
    if not found:
        log("  not in the library (looked for %s)" % how)
        return "absent", []
    base, _tag = plexnames.untagged_base(os.path.basename(os.path.dirname(movie)))
    edition, part = plexnames.read_stem(base, os.path.splitext(
        os.path.basename(movie))[0])
    new = None if part else plexcompare.read_profile(movie, edition)
    made = (carried or {}).get(folder_key(movie))
    verdicts = []
    for copy in found:
        log("  in the library (%s), found %s:" % (copy.section, how))
        for path in copy.files:
            log("    " + path)
        verdicts.append(_against(
            movie, new, part, copy, log, keeps_for,
            made if made is not None and made.library in copy.files else None,
            keep_parts, edition_ctx))
    places = [path for copy in found for path in copy.files]
    # The film's own verdict: the most interesting of its copies'.
    for verdict in _INTEREST:
        if verdict in verdicts:
            return verdict, places
    return "unread", places


def _suggest_cut_editions(movie: str, new: plexcompare.Profile,
                          old: plexcompare.Profile, copy, log,
                          edition_ctx: _EditionContext) -> None:
    """Ask the model to identify cuts >60s apart; logs suggestions only and
    never renames files."""
    if not aieditions.enabled():
        return
    ladder = edition_ctx.ladder()
    if not ladder:
        return
    folder = os.path.dirname(movie)
    folder_name = os.path.basename(folder)
    _base, raw_tag, folder_title, folder_year, _ed = filmfolders.read_folder(
        folder_name)
    if not raw_tag:
        _, raw_tag = plexnames.untagged_base(folder_name)
    tag = plexnames.canonical_id(raw_tag) if raw_tag else ""
    title = folder_title or copy.film.title
    year = folder_year or copy.film.year
    tmdb = copy.film.tmdb or (tag[6:-1] if tag.startswith("{tmdb-") else "")
    imdb = copy.film.imdb or (tag[6:-1] if tag.startswith("{imdb-") else "")

    new_label = os.path.basename(new.path)
    old_label = os.path.basename(old.path)
    if new_label == old_label:
        new_label = "new: " + new_label
        old_label = "existing: " + old_label
    cuts = [
        aieditions.CutInfo(file=new_label, seconds=new.seconds,
                           edition=new.edition, role="new"),
        aieditions.CutInfo(file=old_label, seconds=old.seconds,
                           edition=old.edition, role="existing"),
    ]
    proposals = aieditions.identify_cuts(
        title, year, cuts, tmdb=tmdb, imdb=imdb, searchers=ladder,
        meter_file=edition_ctx.meter_file, log=log,
        tally=edition_ctx.tally, spans=edition_ctx.spans)
    if (proposals and edition_ctx.cut_entries is not None
            and edition_ctx.cut_suggestions is not None):
        if not any(entry[0] == folder for entry in edition_ctx.cut_entries):
            edition_ctx.cut_entries.append((
                folder,
                "holds cuts differing by more than a minute",
                [new_label, old_label],
            ))
        edition_ctx.cut_suggestions.setdefault(folder, []).extend(
            aieditions.format_cut_report_lines(proposals))


def _against(movie: str, new, part: str, copy, log, keeps_for=None,
             made: plexcarry.Plan | None = None,
             keep_parts: frozenset = frozenset(),
             edition_ctx: _EditionContext | None = None) -> str:
    if part or len(copy.files) > 1:
        log("  a film split into parts: not compared")
        return "unread"
    if new is None:
        log("  the new file could not be read: not compared")
        return "unread"
    old = plexcompare.read_profile(copy.files[0], copy.edition) \
        if os.path.isfile(copy.files[0]) else None
    if old is None:
        log("  the library's file cannot be read from here (is its disk "
            "mounted?): not compared")
        return "unread"
    if made is not None and made.timing is not None:
        timing, untimed = made.timing, ""
    else:
        timing, untimed = timing_of(new, old)
    comparison = plexcompare.compare(new, old, timing)
    log("  " + _VERDICTS[comparison.verdict][0])
    for reason in comparison.versions:
        log("    " + reason)
    if (comparison.verdict == "different" and edition_ctx is not None
            and plexcompare.needs_edition_names(new, old, timing)):
        _suggest_cut_editions(movie, new, old, copy, log, edition_ctx)
    for said, points in (("new", comparison.new_better),
                         ("existing", comparison.old_better)):
        for point in points:
            log("    %s has %s" % (said, _the(point)))
    if timing is not None:
        log("    " + timing.describe(new.seconds))
    elif untimed and comparison.verdict != "different":
        log("    not in sync: " + untimed)
    if made is not None:
        for line in made.carried:
            log("    carried from it: " + line)
        for line in made.left:
            log("    not carried: " + line)
    elif comparison.verdict in ("mixed", "old"):
        would = plexcarry.plan(
            new, old, timing, untimed,
            keeps_for(movie) if keeps_for is not None else lambda _audio: True,
            transcripts_beside(old.path), chapterdb.existing_chapters(old.path),
            keep_audio="audio" in keep_parts,
            keep_tracks="tracks" in keep_parts,
            subtitle_timing=lambda: subtiming.timing_between(new, old))
        for line in would.carried:
            log("    an ingest would carry from it: " + line)
        for line in would.left:
            log("    an ingest would not carry: " + line)
    return comparison.verdict


def timing_of(new, old) -> tuple:
    """Where the old file's moments fall in the new one, and "" - or None,
    and why the two cannot be put in sync."""
    if not plexcompare.worth_measuring(new, old):
        return None, (plexcompare.editions_differ(new, old)
                      or "their lengths are a version apart")
    pair = plexcompare.audio_pair(new, old)
    if pair is None:
        return None, "one of them has no soundtrack"
    try:
        offset = plexcompare.measure_offset(new, old, pair)
    except ImportError:
        return None, "numpy is not installed to measure it"
    if not offset.measured:
        return None, "no stretch of the two soundtracks matched"
    timing = offset.timing()
    if timing is None:
        return None, ("the offset changes along the film (%s): cut "
                      "differently inside it" % ", ".join(
                          "%s at %s" % ("%+d ms" % ms if ms is not None
                                        else "no match", _clock(at))
                          for at, ms in zip(offset.at, offset.ms, strict=True)))
    return timing, ""


def transcripts_beside(library: str):
    """What finds a commentary's transcripts beside the library's copy at
    ``library``: ``(srt, two-letter language)`` for each, by the track number
    the transcription named them after."""
    directory = os.path.dirname(library)
    stem = os.path.splitext(os.path.basename(library))[0]
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        names = []

    def find(audio) -> tuple:
        prefix = commentarytranscription.commentary_prefixes(stem, audio.track)
        best: dict = {}
        for name in names:
            if not (name.startswith(prefix) and name.endswith(".srt")):
                continue
            language = name[:-len(".srt")].rpartition(".")[2]
            if len(language) != 2 or not language.isalpha():
                continue
            if len(name) >= len(best.get(language, "")):
                best[language] = name
        return tuple((os.path.join(directory, name), language)
                     for language, name in sorted(best.items()))
    return find


def _the(point: str) -> str:
    """A point of the comparison as what one file has: "the better
    resolution: ..." for a weighing, "an isolated score track, ..." for a
    thing only it has."""
    if point.split(":")[0] in ("resolution", "HDR", "commentaries", "chapters") \
            or point.split(":")[0].endswith(" audio"):
        return "the better " + point
    return point


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    return "%d:%02d:%02d" % (seconds // 3600, seconds // 60 % 60, seconds % 60)


def _report(tally: dict, log) -> None:
    if not tally:
        log("%s: no film found" % _server())
        return
    log(_server() + ": " + ", ".join("%d %s" % (len(tally[verdict]), said)
                                     for verdict, (_long, said) in _VERDICTS.items()
                                     if verdict in tally))
    for verdict in _INTEREST:
        for movie, places in tally.get(verdict, ()):
            log("%s: %s: %s" % (_server(), "MIXED, needs a look" if verdict == "mixed"
                                else _VERDICTS[verdict][1], movie))
            for path in places:
                log(_server() + ":   the library's: " + path)
