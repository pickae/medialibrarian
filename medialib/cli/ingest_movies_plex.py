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
from typing import NamedTuple

from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_tracks as trackmodel
from medialib.lib import (
    acrosscuts,
    aieditions,
    chapterdb,
    commentarytranscription,
    cutmap,
    filmfolders,
    librarymatch,
    llmclient,
    llmroster,
    mediaserver,
    modelmeter,
    plexcarry,
    plexcompare,
    plexnames,
    releaseyear,
    seriesfolders,
    speakersubtitles,
    subtiming,
)

__all__ = ["Sync", "across_of", "compare_roots", "folder_key", "timing_of",
           "transcripts_beside"]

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
    mismatches = librarymatch.MismatchLog()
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
                                            keep_parts, edition_ctx,
                                            mismatches)
            tally.setdefault(verdict, []).append((movie, places))
    _report(tally, log)
    librarymatch.ask_rescans(server, provider.display, mismatches.rescans, log)
    mismatches.report(provider.display, log)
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


# A release-style movie filename ("Title.2007.1080p.BluRay") where a year
# appears before release tokens rather than at the very end.
_RELEASE_YEAR = re.compile(r"^(.*\S)[\s._-]+\(?([12][0-9]{3})\)?(?:[\s._-]+.*)?$")


class _KeptMovie(NamedTuple):
    folder: str
    title: str
    year: str
    tag: str
    label: str
    is_film_folder: bool
    file_title: str
    file_year: str
    file_tag: str


class _MovieIndex(NamedTuple):
    by_id: dict
    by_title: dict
    by_folder: dict
    folder_items: dict
    folder_kept: dict
    tag_folders: dict
    copies: list


def _parse_movie_name(name: str) -> tuple[str, str, str]:
    """Read (title, year, tag) from a movie folder name or file stem."""
    _base, tag, title, year, _ed = filmfolders.read_folder(name)
    if title:
        return title, year, tag
    read = seriesfolders.read_series_folder(name)
    if read.title and (read.year or read.tag):
        return read.title, read.year, read.tag
    base, tag = plexnames.untagged_base(name)
    text = base.strip()
    if " " not in text:
        text = text.replace(".", " ").replace("_", " ")
    match = _RELEASE_YEAR.match(text)
    if match:
        title, year = releaseyear.as_read(match.group(1).strip(" .-_"),
                                          match.group(2))
        return title, year, tag
    return text.strip(), "", tag


def _kept_where(file: str) -> _KeptMovie | None:
    """What a library movie file says it is, read off its own path and not off
    the server's match."""
    folder = os.path.dirname(file)
    folder_name = os.path.basename(folder)
    stem = os.path.splitext(os.path.basename(file))[0]
    f_title, f_year, f_tag = _parse_movie_name(folder_name)
    s_title, s_year, s_tag = _parse_movie_name(stem)
    is_film_folder = bool(
        f_year or f_tag
        or (f_title and s_title
            and (librarymatch.title_key_set((f_title,))
                 & librarymatch.title_key_set((s_title,)))))
    if f_year or f_tag:
        return _KeptMovie(folder, f_title, f_year, s_tag or f_tag, folder_name,
                          is_film_folder, s_title, s_year, s_tag)
    if s_year or s_tag:
        return _KeptMovie(folder, s_title, s_year, s_tag, stem,
                          is_film_folder, s_title, s_year, s_tag)
    if f_title or s_title:
        return _KeptMovie(folder, f_title or s_title, "", "",
                          folder_name or stem, is_film_folder,
                          s_title, s_year, s_tag)
    return None


def _kept_names_film(kept: _KeptMovie, titles: list, year: str,
                     tags: list) -> bool:
    """Whether a library movie's path names this film: its folder (or loose
    filename), falling back to its filename stem when sitting in an untagged,
    undated folder (such as a flat library root)."""
    if librarymatch.names_item(kept.title, kept.year, kept.tag,
                               titles, year, tags):
        return True
    if not kept.is_film_folder and kept.file_title:
        return librarymatch.names_item(kept.file_title, kept.file_year,
                                       kept.file_tag, titles, year, tags)
    return False


def _copy_film_tags(copy) -> tuple[str, ...]:
    tags = []
    if copy.film.imdb:
        tags.append("{imdb-%s}" % copy.film.imdb)
    if copy.film.tmdb:
        tags.append("{tmdb-%s}" % copy.film.tmdb)
    return tuple(sorted(tags))


def _copy_film_key(copy) -> tuple[str, ...]:
    return _copy_film_tags(copy) or (
        "title:%s|%s" % (copy.film.title.casefold(), copy.film.year),)


def _moved_to(file: str) -> str:
    """Where a library movie file the server still lists is now, when it is
    no longer there: the same film's folder beside it - renamed, say, to
    carry its year and id - holding the main film file. "" where not found."""
    kept = _kept_where(file)
    if kept is None or not kept.is_film_folder:
        return ""
    shelf = os.path.dirname(kept.folder)
    for name in librarymatch.folders_on(shelf):
        other_title, other_year, other_tag = _parse_movie_name(name)
        if not librarymatch.same_shelf_folder(
                kept.title, kept.year, kept.tag,
                other_title, other_year, other_tag):
            continue
        cand = os.path.join(shelf, name)
        base, _tag = plexnames.untagged_base(name)
        names = [entry for entry in rules._names_in(cand)
                 if os.path.isfile(os.path.join(cand, entry))]
        found = plexnames.one_film_in(base, names)
        if found:
            return os.path.join(cand, found[0])
    return ""


def _split_folder_fits(norm_folder: str, index: _MovieIndex,
                       titles: list, year: str, tags: list) -> bool:
    """Whether a film folder the server split across multiple movies belongs
    to this film."""
    kept = index.folder_kept.get(norm_folder)
    if kept is None:
        return False
    if _kept_names_film(kept, titles, year, tags):
        return True
    if kept.tag:
        canon = plexnames.canonical_id(kept.tag)
        provider = librarymatch.tag_provider(canon)
        if provider and any(librarymatch.tag_provider(t) == provider
                            and t != canon for t in tags):
            return False
    if year and kept.year and kept.year != year:
        return False
    tag_set = set(tags)
    for item_key, item_label in index.folder_items.get(norm_folder, {}).items():
        if any(t in tag_set for t in item_key):
            continue
        item_title, item_year, _ = _parse_movie_name(item_label)
        if item_title and librarymatch.names_item(
                kept.title, kept.year, "", [item_title], item_year, []):
            return False
    return True


def _index(copies: list) -> _MovieIndex:
    """The library's movie copies indexed by id as the server matched them,
    by every title key their own path carries (finding what the server
    matched wrongly), and by film folder (detecting folders split across
    different films)."""
    by_id: dict = {}
    by_title: dict = {}
    by_folder: dict = {}
    folder_items: dict = {}
    folder_kept: dict = {}
    tag_folders: dict = {}
    for copy in copies:
        copy_tags = _copy_film_tags(copy)
        for tag in copy_tags:
            by_id.setdefault(tag, []).append(copy)
        kept = _kept_where(copy.files[0]) if copy.files else None
        if kept is None:
            continue
        title_candidates = [kept.title]
        if not kept.is_film_folder and kept.file_title:
            title_candidates.append(kept.file_title)
        for key in librarymatch.title_key_set(title_candidates):
            by_title.setdefault(key, []).append(copy)
        if kept.is_film_folder:
            norm_folder = os.path.normcase(kept.folder)
            by_folder.setdefault(norm_folder, []).append(copy)
            folder_items.setdefault(norm_folder, {})[
                _copy_film_key(copy)] = str(copy.film)
            folder_kept.setdefault(norm_folder, kept)
            for tag in copy_tags:
                tag_folders.setdefault(tag, set()).add(norm_folder)
    return _MovieIndex(by_id, by_title, by_folder, folder_items, folder_kept,
                       tag_folders, list(copies))


def _misfiled(copy) -> str:
    """The line saying the server files a copy under another film than its
    own path says."""
    return ('  WARNING: the server files %s under "%s" - its path says this '
            "film; fix the match on the server"
            % (copy.files[0] if copy.files else copy.key, copy.film))


def _film_matches_copy(copy, titles: list, year: str, tags: list) -> bool:
    if tags:
        return any(tag in tags for tag in _copy_film_tags(copy))
    return any(librarymatch.names_item(name, copy.film.year, "",
                                       titles, year, [])
               for name in copy.film.titles)


def _found(movie: str, index: _MovieIndex, copies: list | None = None,
           tag: str = "", *, notes: list | None = None,
           mismatches: librarymatch.MismatchLog | None = None) -> tuple:
    """The library's copies of the film, and how they were found.

    A copy kept in the film's own folder is the film itself, or a version
    beside it on purpose, and is not a duplicate. ``tag`` is the id the
    tagging will give a folder that carries none yet.

    Holds the server's matches to what the library files' own paths say: a
    copy filed under this film whose own folder/file names another is left
    out; a copy whose path names this film is found even when the server
    matched it to another; a copy whose file moved since the server's last
    scan is located where it is now."""
    directory = os.path.dirname(os.path.abspath(movie))
    folder_name = os.path.basename(directory)
    stem = os.path.splitext(os.path.basename(movie))[0]
    match = (plexnames.ID_TAG_RE.search(stem)
             or plexnames.ID_TAG_RE.search(folder_name))
    found_tag = (plexnames.canonical_id(match.group(0)) if match else tag)
    base, _tag = plexnames.untagged_base(folder_name)
    year = plexnames.year_of(base)
    title = plexnames.untitled_base(base, year)
    titles = [title] if title else []
    tags = [found_tag] if found_tag else []
    film_label = ("%s (%s)" % (title, year) if title and year
                  else (title or folder_name))
    rescans = mismatches.rescans if mismatches is not None else None
    found_copies: list = []

    def add(copy) -> bool:
        copy = librarymatch.resolve_moved(copy, _moved_to, rescans, notes)
        if any(copy.key == seen.key and copy.files == seen.files
               for seen in found_copies) or any(
                librarymatch.same_folder_dir(path, movie)
                for path in copy.files):
            return False
        found_copies.append(copy)
        return True

    def record_split(norm_folder: str, folder_path: str) -> None:
        if mismatches is None:
            return
        items = index.folder_items.get(norm_folder, {})
        if len(items) > 1:
            names = ", ".join('"%s"' % label for label
                              in sorted(set(items.values())))
            mismatches.record(librarymatch.Mismatch(
                "split_folder", folder_path, names, film_label))

    if found_tag:
        server_candidates = index.by_id.get(found_tag, ())
        how = "by its id " + found_tag
    else:
        all_copies = index.copies if isinstance(index, _MovieIndex) else (
            copies or [])
        server_candidates = [
            copy for copy in all_copies
            if year and any(librarymatch.names_item(
                name, copy.film.year, "", titles, year, [])
                for name in copy.film.titles)]
        how = "by title and year (the film carries no id)"

    for copy in server_candidates:
        kept = _kept_where(copy.files[0]) if copy.files else None
        if kept is not None:
            verify_titles = titles + [t for t in copy.film.titles
                                      if t not in titles]
            verify_year = year or copy.film.year
            if not _kept_names_film(kept, verify_titles, verify_year, tags):
                if notes is not None:
                    notes.append(
                        '  WARNING: the server files %s under this film, but '
                        'its folder is "%s" - left out; fix the match on the '
                        "server" % (copy.files[0], kept.label))
                if mismatches is not None:
                    mismatches.record(librarymatch.Mismatch(
                        "wrong_match", kept.folder,
                        '"%s"' % (film_label or str(copy.film)),
                        kept.label, copy.files[0]))
                continue
        if add(copy) and kept is not None and kept.is_film_folder:
            record_split(os.path.normcase(kept.folder), kept.folder)

    # Path-based lookup: finds copies the server matched to another film.
    if titles and (year or found_tag):
        for title_key in sorted(librarymatch.title_key_set(titles)):
            for copy in index.by_title.get(title_key, ()):
                kept = _kept_where(copy.files[0]) if copy.files else None
                if kept is None or not _kept_names_film(kept, titles, year,
                                                        tags):
                    continue
                matched = _film_matches_copy(copy, titles, year, tags)
                if add(copy):
                    if not matched:
                        if notes is not None:
                            notes.append(_misfiled(copy))
                        if mismatches is not None:
                            mismatches.record(librarymatch.Mismatch(
                                "misfiled", kept.folder,
                                '"%s"' % (copy.film,),
                                '"%s"' % film_label,
                                copy.files[0]))
                    if kept.is_film_folder:
                        record_split(os.path.normcase(kept.folder),
                                     kept.folder)

    # Same film folder split across different movies on the server.
    for t in tags:
        for norm_folder in sorted(index.tag_folders.get(t, ())):
            if len(index.folder_items.get(norm_folder, ())) <= 1:
                continue
            if not _split_folder_fits(norm_folder, index, titles, year, tags):
                continue
            for copy in index.by_folder.get(norm_folder, ()):
                matched = _film_matches_copy(copy, titles, year, tags)
                if add(copy):
                    kept = _kept_where(copy.files[0]) if copy.files else None
                    folder_path = kept.folder if kept else norm_folder
                    if not matched:
                        if notes is not None:
                            notes.append(_misfiled(copy))
                        if mismatches is not None:
                            mismatches.record(librarymatch.Mismatch(
                                "misfiled", folder_path,
                                '"%s"' % (copy.film,),
                                '"%s"' % film_label,
                                copy.files[0] if copy.files else ""))
                    record_split(norm_folder, folder_path)

    return found_copies, how


def _compare_film(movie: str, index: _MovieIndex, copies: list, log,
                  keeps_for=None, carried=None,
                  keep_parts: frozenset = frozenset(),
                  edition_ctx: _EditionContext | None = None,
                  mismatches: librarymatch.MismatchLog | None = None) -> tuple:
    """The film's verdict, and the files of its library copies."""
    log("%s: %s" % (_server(), os.path.basename(movie)))
    notes: list = []
    found, how = _found(movie, index, copies, notes=notes,
                        mismatches=mismatches)
    for note in notes:
        log(note)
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
        sync = Sync(made.timing)
    else:
        sync = timing_of(new, old)
    timing = sync.timing
    comparison = plexcompare.compare(new, old, timing,
                                     sync.untimed if sync.cut_inside else "",
                                     sync.one_cut)
    log("  " + _VERDICTS[comparison.verdict][0])
    if comparison.verdict != "different" and plexcompare.editions_differ(new, old):
        log("    only one of them names its edition (%s), and their soundtracks "
            "show one cut" % (new.edition or old.edition))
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
    elif sync.untimed and comparison.verdict != "different":
        log("    not in sync: " + sync.untimed)
    if made is not None:
        for line in made.carried:
            log("    carried from it: " + line)
        for line in made.left:
            log("    not carried: " + line)
        return comparison.verdict
    across = across_of(new, old, sync, log) if trackmodel.across_cuts() else None
    if across is not None or comparison.verdict != "different":
        sound = Soundtracks(new, old, sync)
        would = plexcarry.plan(
            new, old, timing, sync.untimed,
            keeps_for(movie) if keeps_for is not None else lambda _audio: True,
            transcripts_beside(old.path), chapterdb.existing_chapters(old.path),
            keep_audio="audio" in keep_parts,
            keep_tracks="tracks" in keep_parts,
            subtitle_timing=lambda: subtiming.timing_between(new, old),
            same=sound.same, in_step=sound.in_step,
            better_audio=trackmodel.better_audio(), across=across,
            fill=trackmodel.across_cuts() == "padding", one_cut=sync.one_cut)
        for line in would.carried:
            log("    an ingest would carry from it: " + line)
        for line in would.left:
            log("    an ingest would not carry: " + line)
    return comparison.verdict


class Sync(NamedTuple):
    """Where the old file's moments fall in the new one, or None and why the
    two cannot be put in sync; ``cut_inside`` where that is because they were
    found to be cut differently, ``one_cut`` where they were found to be one cut
    all the same. ``pair`` are the soundtracks it was measured
    on, and ``offset`` what was measured."""

    timing: plexcompare.Timing | None
    untimed: str = ""
    cut_inside: bool = False
    pair: tuple = ()
    offset: plexcompare.Offset | None = None
    one_cut: bool = False


class Soundtracks:
    """How the soundtracks of two files relate, each pair measured once."""

    def __init__(self, new, old, sync: Sync) -> None:
        self.new, self._old = new, old
        self._offsets: dict = {}
        if sync.offset is not None:
            mine, theirs = sync.pair
            self._offsets[mine.track, theirs.track] = sync.offset

    def same(self, mine, theirs) -> bool | None:
        """Whether a soundtrack of each file are one recording - None where it
        cannot be said, as without numpy to measure it."""
        pair = mine.track, theirs.track
        if pair not in self._offsets:
            try:
                self._offsets[pair] = plexcompare.measure_offset(
                    self.new, self._old, (mine, theirs))
            except ImportError:
                return None
        return self._offsets[pair].same_recording

    def in_step(self, theirs, timing: plexcompare.Timing):
        """The timing of the old file's soundtrack ``theirs``: ``timing``, the
        files' own, unless the pairs measured with it say otherwise. None where
        they show it to be cut differently."""
        offsets = [offset for (_mine, track), offset in self._offsets.items()
                   if track == theirs.track]
        offsets.sort(key=lambda offset: offset.same_recording is not True)
        for offset in offsets:
            own = offset.timing()
            if own is not None:
                apart = max(abs(own.to_new(at) - timing.to_new(at))
                            for at in (0.0, self._old.seconds))
                close = apart * 1000 <= plexcompare.CONSISTENT_MS
                return timing if close and not offset.same_recording else own
        return None if any(offset.out_of_step for offset in offsets) else timing


def timing_of(new, old) -> Sync:
    """What the two soundtracks say of how the two files line up."""
    if not plexcompare.worth_measuring(new, old):
        return Sync(None, plexcompare.editions_differ(new, old)
                    or "their lengths are a version apart")
    pair = plexcompare.audio_pair(new, old)
    if pair is None:
        return Sync(None, "one of them has no soundtrack")
    try:
        offset = plexcompare.measure_offset(new, old, pair)
    except ImportError:
        return Sync(None, "numpy is not installed to measure it")
    if not offset.measured:
        return Sync(None, "no stretch of the two soundtracks matched")
    timing = offset.timing()
    if timing is not None:
        return Sync(timing, pair=pair, offset=offset, one_cut=True)
    points = ", ".join(
        "%s at %s" % ("%+d ms" % ms if ms is not None else "no match", _clock(at))
        for at, ms in zip(offset.at, offset.ms, strict=True))
    if offset.cut_inside:
        return Sync(None, "the offset changes along the film (%s): cut "
                    "differently inside it" % points, cut_inside=True)
    if offset.one_cut:
        return Sync(None, "the offset wanders by a few frames along the film (%s), "
                    "as between two masters of one cut" % points, one_cut=True)
    return Sync(None, "too few stretches of the two soundtracks matched (%s)"
                % points)


def across_of(new, old, sync: Sync, log) -> acrosscuts.Across | None:
    """How the old file goes into the new one where it is another cut of the film,
    or one that no single offset puts in sync, from every frame of both; None where
    there is no need, or no map."""
    if sync.timing is not None or not (
            sync.cut_inside or sync.one_cut or plexcompare.editions_differ(new, old)
            or not plexcompare.worth_measuring(new, old)) \
            or not plexcarry.worth_mapping(new, old):
        return None
    pair = plexcompare.audio_pair(new, old)
    log("  Comparing with the library's cut, frame by frame: " + old.path)
    try:
        return acrosscuts.across(cutmap.cut_map(
            new.path, old.path,
            (pair[0].stream, pair[1].stream) if pair else (0, 0)), old.path)
    except (cutmap.NoMapError, ImportError) as why:
        log("  WARNING: nothing can be taken from the library's cut: %s" % why)
        return None


def transcripts_beside(library: str):
    """What finds a commentary's transcripts beside the library's copy at
    ``library``: ``(srt, two-letter language)`` for each - the ``.ass`` with
    its speakers as well as the ``.srt`` - by the track number the
    transcription named them after."""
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
            if not (name.startswith(prefix)
                    and speakersubtitles.is_transcript_name(name)):
                continue
            language = os.path.splitext(name)[0].rpartition(".")[2]
            if len(language) != 2 or not language.isalpha():
                continue
            key = (language, speakersubtitles.form_of_path(name))
            if len(name) >= len(best.get(key, "")):
                best[key] = name
        return tuple((os.path.join(directory, name), language)
                     for (language, _form), name in sorted(best.items()))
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
