"""ingest-movies's discs: a DVD's, a Blu-ray's or a 4K Blu-ray's disc image
(``.iso``) or disc folder (one holding a ``VIDEO_TS`` or ``BDMV``) ripped
into the film and its extras, as the first thing the layout does, so every
later phase finds Matroska files where it finds a rip. The disc itself is
always kept, untouched.

Each disc is read with makemkvcon, and the titles worth keeping chosen
(:mod:`medialib.lib.discimages`). The discs of one film - every disc in one
folder, or the loose ones whose names differ only by the disc they are - are
planned together: the film comes from the disc it is longest on, and the
other discs give their extras.

What each extra is called is taken, in turn, from

1. the disc itself, where its title carries a name that is not a number, a
   file name or the disc's own name;
2. dvdcompare.net's listing of the film's releases, where exactly one listed
   extra runs the title's length to within a couple of seconds;
3. under ``-A``, a web-searching language model (:mod:`aidiscextras`), for
   the titles still unnamed;

and is otherwise ``Extra 01``, ``Extra 02`` and so on. The film is written
under the folder's name (or the disc's, for a loose one), another cut of it
as an edition of that name, and the extras into ``Featurettes`` beside it,
from which the bonus sorting that follows spreads them over the folders the
server reads. A loose disc is then moved into its film's folder.

Each title is ripped into a scratch directory, checked for its length and
put in place on its own, so a title that fails costs only itself. Which
titles of which disc are in place is recorded (:class:`DoneRecord`), by the
disc's content rather than its path, so the next run rips only what failed -
and does not read a disc it has finished at all.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from medialib.cli import ingest_discs as discs
from medialib.cli import ingest_movies as rules
from medialib.cli import ingest_movies_layout as layoutphase
from medialib.cli.ingest_discs import Source
from medialib.lib import (
    aidiscextras,
    discimages,
    dvdcompare,
    plexnames,
    runlog,
    safety,
    tooldeps,
)
from medialib.lib.runlog import log

__all__ = ["TOOL", "EXTRAS_FOLDER", "DONE_RECORD", "Group", "groups",
           "has_discs", "rip_discs", "rip_group", "film_stem"]

# makemkvcon, and whether a folder holds a disc: the shared module's.
TOOL = discs.TOOL
has_discs = discs.has_discs

# Where the extras are put: the folder the bonus sorting takes its extras
# from on every run - a rerun's extras included, where an "Extras" folder
# would not be renamed onto a Featurettes the first run left.
EXTRAS_FOLDER = discs.EXTRAS_FOLDER

# Which titles of which disc are in place, kept across runs under the
# medialib data directory's logs.
DONE_RECORD = os.path.join("ingest-movies", "ingest-movies-discs-done.txt")


@dataclass
class Group:
    """One film's discs: where the film goes, the name it is written under,
    and the discs."""

    folder: str
    stem: str
    sources: list[Source] = field(default_factory=list)


# --- finding the discs ------------------------------------------------------------

def film_stem(name: str) -> str:
    """The film a loose disc is of, read off its name the way a loose film
    file's folder is (:func:`plexnames.folder_for`): without the words that
    say which disc or part it is, and without its edition - cut at the year,
    or with no year, the edition tag taken off."""
    stem = plexnames.folder_for(discimages.disc_free_stem(name))
    return " ".join(plexnames.EDITION_RE.sub(" ", stem).split()) or stem


def _film_key(name: str) -> str:
    if discimages.names_only_a_disc(name):
        return ""
    return plexnames.film_key(film_stem(name)).casefold()


def _cut(group: Group, source: Source):
    """Which cut of the film a disc carries: None for a bonus disc - its own
    name, or the folder it stands in named only for it, says so - else its
    (edition, part), read off its name against the film's the way a film
    file's is (:func:`plexnames.read_stem`); ("", "") for the film itself."""
    parent = os.path.basename(os.path.dirname(os.path.normpath(source.path)))
    if discimages.is_bonus_disc(source.name) or (
            discimages.names_only_a_disc(parent)
            and discimages.is_bonus_disc(parent)):
        return None
    stem = discimages.set_free_stem(source.name)
    if not stem.casefold().startswith(group.stem.casefold()):
        return ("", "")
    edition, part = plexnames.read_stem(stem[:len(group.stem)], stem)
    return (plexnames.edition_name(discimages.file_safe(edition)) if edition
            else "", part)


def _location(root: str, source: Source) -> str:
    """The folder a disc is one of the discs of: the folder an image stands
    in, or a disc folder itself - unless its name says which disc of a set
    it is - and in either case above any folder named only for the disc
    (``Disc 2``)."""
    path = os.path.normpath(source.path)
    if source.folder and discimages.disc_free_stem(source.name) == source.name \
            and not discimages.names_only_a_disc(source.name):
        location = path
    else:
        location = os.path.dirname(path)
    while location != root \
            and discimages.names_only_a_disc(os.path.basename(location)):
        location = os.path.dirname(location)
    return location


def groups(root: str, sources: list[Source]) -> list[Group]:
    """``sources`` gathered into one group per film.

    The discs of one folder below ``root`` are one film's, written under the
    folder's name - unless their names say they are several films (a box
    set's folder), when each film is given a folder of its own as a loose
    disc is: named for the disc, without the words that say which disc it
    is. A disc named only for which disc it is goes with the folder's one
    film, and is left alone where there are several."""
    root = os.path.normpath(root)
    by_location: dict[str, list[Source]] = {}
    for source in sources:
        by_location.setdefault(_location(root, source), []).append(source)
    found: list[Group] = []
    for location, members in sorted(by_location.items()):
        films: dict[str, list[Source]] = {}
        for source in sorted(members, key=lambda item: item.path):
            films.setdefault(_film_key(source.name), []).append(source)
        named = [key for key in films if key]
        if location != root and len(named) <= 1:
            found.append(Group(location, os.path.basename(location),
                               sorted(members, key=lambda item: item.path)))
            continue
        for key in named:
            stem = film_stem(films[key][0].name)
            found.append(Group(os.path.join(location, stem), stem,
                               films[key]))
        for source in films.get("", []):
            log("WARNING: which film the disc %s is of cannot be told from "
                "its name, beside several films' discs - left as it is"
                % source.path)
    return found


# --- names -------------------------------------------------------------------------

def _listing(state, film: str, year: str, kind: str) -> list[str]:
    """dvdcompare.net's extras lines for the film, or [] where it cannot be
    asked or does not know the film."""
    if not film or not year:
        return []
    site = getattr(state, "disc_listing_site", None)
    if site is None:
        if not tooldeps.tool_present("curl"):
            return []
        site = dvdcompare.Site(dvdcompare.directory(state.script_dir), log)
        try:
            state.disc_listing_site = site
        except AttributeError:
            pass
    return site.extras(film, year, kind) or []


def _title_of(discs: list, pick: discimages.Pick) -> discimages.Title:
    return next(item for item in discs[pick.disc].titles
                if item.index == pick.title)


def _names(state, group: Group, discs: list, plan: discimages.Plan,
           pending: list[discimages.Pick]) -> dict[discimages.Pick, str]:
    """The name of each version and extra of the plan, by where it was
    found; a pick with none is left out. The model is asked only about the
    picks still to rip."""
    named: dict[discimages.Pick, str] = {}
    wanted = [pick for pick in plan.picks if pick.role != "main"]
    for pick in wanted:
        disc = discs[pick.disc]
        item = _title_of(discs, pick)
        for candidate in (item.name, item.comment):
            if not discimages.is_generic_name(candidate, disc):
                named[pick] = candidate
                runlog.detail('  Title %d of %s: "%s", as the disc names it'
                              % (item.index, disc.label, candidate))
                break
    unnamed = [pick for pick in wanted if pick not in named]
    if not unnamed:
        return named

    cleaned = layoutphase.rename(group.stem, state.fragments_file)
    film, year = rules._film_title_year(cleaned)
    main = plan.main
    kind = discs[main.disc].kind if main else ""
    listing = _listing(state, film, year, kind)
    listed = discimages.listed_durations(listing)
    if listed:
        lengths = {position: _title_of(discs, pick).seconds
                   for position, pick in enumerate(unnamed)}
        for position, name in discimages.match_listing(lengths, listed).items():
            pick = unnamed[position]
            named[pick] = name
            runlog.detail('  Title %d of %s: "%s", by its length in '
                          "dvdcompare.net's listing" % (
                              pick.title, discs[pick.disc].label, name))
        unnamed = [pick for pick in unnamed if pick not in named]

    unnamed = [pick for pick in unnamed if pick in pending]
    if unnamed and aidiscextras.enabled():
        keys = {"%d:%d" % (pick.disc + 1, pick.title): pick for pick in unnamed}
        asked = [aidiscextras.Asked(
            key, pick.role, item.seconds, item.chapters, item.size,
            item.source, discs[pick.disc].label, tuple(item.audio),
            tuple(item.subtitles))
            for key, pick in keys.items()
            for item in (_title_of(discs, pick),)]
        disc_names: list[str] = []
        for disc in discs:
            disc_names += [name for name in (disc.name, disc.volume, disc.label)
                           if name and name not in disc_names]
        answered = aidiscextras.name_titles(
            film or cleaned, year, kind, disc_names, asked, listing,
            meter_file=getattr(state, "disc_meter", ""))
        for key, name in answered.items():
            named[keys[key]] = name
    return named


def _targets(group: Group, plan: discimages.Plan,
             names: dict[discimages.Pick, str],
             pending: list[discimages.Pick],
             cuts: list | None = None) -> dict[discimages.Pick, str]:
    """Where each pick is written. The numbering runs over every pick, so a
    rerun gives the titles still to rip the names the first run would have;
    only those are kept clear of a file already there."""
    targets: dict[discimages.Pick, str] = {}
    taken: set[str] = set()
    versions = 0
    extras = 0
    extras_dir = os.path.join(group.folder, EXTRAS_FOLDER)
    for pick in plan.picks:
        if pick.role == "main":
            edition, part = (cuts[pick.disc] if cuts else None) or ("", "")
            target = os.path.join(group.folder, plexnames.plex_stem(
                group.stem, "", edition, part) + ".mkv")
        elif pick.role == "version":
            versions += 1
            edition = plexnames.edition_name(
                discimages.file_safe(names.get(pick, ""))) or (
                    "Alternate Cut" if versions == 1
                    else "Alternate Cut %d" % versions)
            target = os.path.join(group.folder, plexnames.plex_stem(
                group.stem, "", edition, "") + ".mkv")
        else:
            extras += 1
            name = discimages.file_safe(names.get(pick, "")) \
                or "Extra %02d" % extras
            target = os.path.join(extras_dir, name + ".mkv")
            stem = target[:-len(".mkv")]
            count = 1
            while target.casefold() in taken \
                    or (pick in pending and os.path.lexists(target)):
                count += 1
                target = "%s (%d).mkv" % (stem, count)
        taken.add(target.casefold())
        targets[pick] = target
    return targets


# --- ripping ---------------------------------------------------------------------

def rip_group(state, root: str, group: Group) -> int:
    """One film's discs ripped into place, as many titles as will; the
    number of titles put in place."""
    if discs.all_ripped(state, DONE_RECORD, group.sources):
        runlog.detail("  Already ripped, left as it is: "
                      + ", ".join(source.path for source in group.sources))
        discs.keep_discs(state, group.sources, group.folder)
        return 0
    read = discs.read_discs(group.sources)
    if read is None:
        return 0
    cuts = [_cut(group, source) for source in group.sources]
    plan = discimages.plan_cuts(read, cuts)
    if plan.refused:
        log("WARNING: %s - left as it is: %s" % (
            plan.refused, ", ".join(source.path for source in group.sources)))
        return 0
    discs.say_dropped(read, plan.dropped)

    done = discs.ripped_titles(state, DONE_RECORD, group.sources)
    pending = [pick for pick in plan.picks if pick.title not in done[pick.disc]]
    names = _names(state, group, read, plan, pending)
    targets = _targets(group, plan, names, pending, cuts)
    placed, left = discs.rip_plan(
        state, root, group.folder, group.sources, read, plan.picks, targets,
        DONE_RECORD, lambda pick: _ROLES.get(pick.role, "an extra"))

    names_said = ", ".join(os.path.basename(os.path.normpath(source.path))
                           for source in group.sources)
    if left:
        log("WARNING: ripped %d of the %d title(s) of %s, %d left for the next "
            "run - ./%s" % (len(plan.picks) - left, len(plan.picks),
                            names_said, left,
                            os.path.relpath(group.folder, root)))
    else:
        films = sum(1 for pick in plan.picks if pick.role == "main")
        log("Ripped %s: %s and %d other title(s) - ./%s" % (
            names_said, {0: "no film, extras only", 1: "the film"}.get(
                films, "the film in %d cuts or parts" % films),
            len(plan.picks) - films, os.path.relpath(group.folder, root)))
    discs.keep_discs(state, group.sources, group.folder)
    return placed


_ROLES = {"main": "the film", "version": "another cut of the film"}


def rip_discs(state, root: str) -> None:
    """Every disc under ``root`` ripped into its film and extras."""
    sources = discs.find_discs(root)
    if not sources:
        return
    log("Phase: ripping discs")
    shows = [source for source in sources if discs.is_a_shows_disc(root, source)]
    for source in shows:
        log("A show's disc - its name or folder names a season - left for "
            "ingest-series: " + source.path)
    sources = [source for source in sources if source not in shows]
    for group in groups(root, sources):
        if safety.abort_requested():
            return
        rip_group(state, root, group)
