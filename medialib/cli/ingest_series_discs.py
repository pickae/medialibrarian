"""ingest-series's discs: a season's DVDs, Blu-rays or 4K Blu-rays - disc
images (``.iso``) or disc folders (``VIDEO_TS``, ``BDMV``) - ripped into
its episodes and extras, as the first thing the layout does, so the layout,
the tagging and every per-episode phase find episode files where they find a
rip. The disc itself is always kept, untouched.

What is found, read and ripped is :mod:`medialib.cli.ingest_discs`'s, as it
is for a film's discs; what differs is what a disc *is*:

- **Which show and season.** Read the way a release's files are
  (:func:`ingest_series.show_title_of`, :mod:`medialib.lib.episodes`): from
  the folders the disc sits in - a show's folder, a ``Season 2`` (or ``S02``,
  ``Staffel 2``) folder, a season pack ``Show.S02.1080p`` - and from its own
  name (``Show S02 Disc 1``, ``Show.S02D1``, ``Show S02E01-E04``). Folders
  named only for a disc (``Disc 1``) are looked through. A disc that names no
  season is left alone - it may be a film's, which is ingest-movies' - unless
  it is a bonus disc, whose extras then go to the show.
- **Which titles are episodes** (:func:`discimages.plan_episodes`): the
  titles that run as long as most of them do; a "play all" and the same
  clips again are left out, and everything else is an extra. A bonus disc
  (``Bonus Disc``, ``Extras``, ``Special Features``) holds no episodes.
- **Which numbers.** The episodes are numbered in the order the discs and
  their titles come: by the disc's number in its set (``Disc 1``, ``DVD2``,
  ``D3``), or from the first episode its name gives (``S02E05-E08``). Without
  either, a season's discs must be numbered 1 to N with none missing - a
  missing disc would shift every number after it - and a single unnumbered
  disc starts at episode 1. Episode numbers are never changed later to fit a
  catalogue, so a set whose discs list their episodes out of order is named
  out of order: the catalogue's titles, written by the tagging, show it.

Each episode is written ``<show> - s02e05.mkv`` (``S02E05`` for Jellyfin)
into the show's ``Season 02``, the tagging adding the title; the extras into
that season's ``Featurettes`` - a season-less bonus disc's into the show's -
and named as a film's are, from the disc's own names or, under ``-A``, a
web-searching model; the extras sorting then spreads them over the folders
the servers read. A loose disc is moved into its season folder.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from medialib.cli import ingest_discs as discs
from medialib.cli import ingest_series as rules
from medialib.cli.ingest_discs import Source
from medialib.lib import (
    aidiscextras,
    discimages,
    episodes,
    plexnames,
    runlog,
    safety,
    seriesnames,
    titlematch,
)
from medialib.lib.runlog import log

__all__ = ["DONE_RECORD", "Place", "Group", "place_of", "groups",
           "rip_discs", "rip_group"]

# Which titles of which disc are in place, kept across runs under the
# medialib data directory's logs.
DONE_RECORD = os.path.join("ingest-series", "ingest-series-discs-done.txt")

@dataclass(frozen=True)
class Place:
    """Where a disc's rips go and how it is numbered: the show's folder,
    the season (None for a show-wide bonus disc), whether it holds no
    episodes, its number in its set, the first episode its name gives, and
    the season folder it already sits in, if any."""

    show: str
    season: int | None
    bonus: bool = False
    number: int | None = None
    first: int | None = None
    season_folder: str = ""


@dataclass
class Group:
    """One season's discs - or a show's season-less bonus discs - with where
    each stands."""

    show: str
    season: int | None
    members: list[tuple[Source, Place]] = field(default_factory=list)

    @property
    def folder(self) -> str:
        """Where the rips go: the season folder a disc already sits in -
        the layout names it ``Season NN`` after - or a new ``Season NN``;
        the show's folder for a season-less bonus disc."""
        if self.season is None:
            return self.show
        for _source, place in self.members:
            if place.season_folder:
                return place.season_folder
        return os.path.join(self.show, seriesnames.season_folder_name(self.season))

    @property
    def sources(self) -> list[Source]:
        return [source for source, _place in self.members]


def _number_in(name: str) -> int | None:
    return discs.season_disc_number(name)


def _show_named(root: str, name: str) -> str:
    """The show folder a loose disc's name gives, under ``root`` - ``root``
    itself where it is named for that show. "" when the name gives none."""
    title, year = rules.show_title_of(discimages.disc_free_stem(name))
    if not title:
        return ""
    own = rules.show_title_of(os.path.basename(root.rstrip("/\\")))[0]
    if own and titlematch.equivalent(title, own):
        return root
    return os.path.join(root, rules.show_folder_name(title, year))


def place_of(root: str, source: Source) -> Place | None:
    """Where a disc's rips go, read off the folders it sits in below
    ``root`` and its own name; None when no show, or no season for a disc
    that is not a bonus disc, can be read."""
    root = os.path.normpath(root)
    path = os.path.normpath(source.path)
    name = source.name
    bonus = discimages.is_bonus_disc(name)
    number = _number_in(name)
    found = episodes.episodes_of(name)
    first = found[0][1] if found else None
    season = discs.season_named(name)
    show = ""
    in_season_folder = False
    season_folder = path if source.folder \
        and episodes.season_of_folder(name) is not None else ""
    folder = os.path.dirname(path)
    while folder != root and len(folder) > len(root):
        folder_name = os.path.basename(folder)
        folder_season = episodes.season_of_folder(folder_name)
        if folder_season is not None:
            season = folder_season if season is None else season
            in_season_folder = True
            season_folder = season_folder or folder
        elif discimages.names_only_a_disc(folder_name):
            bonus = bonus or discimages.is_bonus_disc(folder_name)
            number = number if number is not None else _number_in(folder_name)
        else:
            pack = episodes.NAMES_SEASON.search(folder_name)
            if pack and pack.start() > 0 and not in_season_folder:
                # A season pack: "Show.S02.1080p" is that season of its show.
                season = int(pack.group(1)) if season is None else season
                show = _show_named(os.path.dirname(folder), folder_name)
            else:
                show = folder
            break
        folder = os.path.dirname(folder)
    if not show:
        show = root if in_season_folder else _show_named(root, name)
    if not show or (season is None and not bonus):
        return None
    return Place(show, season, bonus, number, first, season_folder)


def groups(root: str, sources: list[Source]) -> list[Group]:
    """``sources`` gathered into one group per show and season; a disc whose
    show or season cannot be told is said and left alone."""
    by_key: dict[tuple[str, int | None], Group] = {}
    for source in sorted(sources, key=lambda item: item.path):
        place = place_of(root, source)
        if place is None:
            log("WARNING: which show and season the disc %s is of cannot be "
                "told from its name or its folders - left as it is (a film's "
                "disc is ingest-movies')" % source.path)
            continue
        key = (os.path.normcase(place.show), place.season)
        group = by_key.setdefault(key, Group(place.show, place.season))
        group.members.append((source, place))
    return [by_key[key] for key in sorted(by_key, key=lambda key: (
        key[0], -1 if key[1] is None else key[1]))]


def _ordered(group: Group) -> list[tuple[Source, Place]] | None:
    """The group's discs in the order their episodes are numbered - the
    episode discs by their number in the set, then the bonus discs - or
    None, said why, when the numbering cannot be trusted."""
    holding = [member for member in group.members if not member[1].bonus]
    bonus = [member for member in group.members if member[1].bonus]
    holding.sort(key=lambda member: (
        member[1].first if member[1].first is not None else 10 ** 6,
        member[1].number if member[1].number is not None else 10 ** 6,
        member[0].path))
    if holding and holding[0][1].first is None:
        numbers = [place.number for _source, place in holding
                   if place.first is None]
        if len(holding) == 1 and numbers[0] in (None, 1):
            pass
        elif sorted(number or 0 for number in numbers) \
                != list(range(1, len(numbers) + 1)):
            log("WARNING: the discs of %s season %d are not numbered 1 to %d "
                "(%s): which episode each starts at cannot be told - left as "
                "they are" % (os.path.basename(group.show), group.season or 0,
                              len(numbers), ", ".join(
                                  source.name for source, _place in holding)))
            return None
    return holding + bonus


def _numbers(group: Group, members: list, plan: discimages.Plan) -> dict:
    """The episode number of each episode pick: counted on from the first
    disc, or from the first episode a disc's name gives."""
    numbers: dict[discimages.Pick, int] = {}
    following = 1
    for index, (_source, place) in enumerate(members):
        if place.first is not None:
            following = place.first
        for pick in plan.picks:
            if pick.disc == index and pick.role == "episode":
                numbers[pick] = following
                following += 1
    return numbers


def _show_base(show: str) -> str:
    name = os.path.basename(os.path.normpath(show))
    return " ".join(plexnames.ID_TAG_RE.sub(" ", name).split()) or name


def _names(state, group: Group, read: list, plan: discimages.Plan,
           pending: list) -> dict:
    """The extras' names: the disc's own, then, under ``-A``, the model's for
    the ones still unnamed and still to rip."""
    named: dict[discimages.Pick, str] = {}
    extras = [pick for pick in plan.picks if pick.role == "extra"]
    for pick in extras:
        disc = read[pick.disc]
        item = next(title for title in disc.titles if title.index == pick.title)
        for candidate in (item.name, item.comment):
            if not discimages.is_generic_name(candidate, disc):
                named[pick] = candidate
                break
    unnamed = [pick for pick in extras if pick not in named and pick in pending]
    if not unnamed or not aidiscextras.enabled():
        return named
    keys = {"%d:%d" % (pick.disc + 1, pick.title): pick for pick in unnamed}
    asked = []
    for key, pick in keys.items():
        disc = read[pick.disc]
        item = next(title for title in disc.titles if title.index == pick.title)
        asked.append(aidiscextras.Asked(
            key, "extra", item.seconds, item.chapters, item.size, item.source,
            disc.label, tuple(item.audio), tuple(item.subtitles)))
    disc_names: list[str] = []
    for disc in read:
        disc_names += [name for name in (disc.name, disc.volume, disc.label)
                       if name and name not in disc_names]
    title, year = rules.show_title_of(_show_base(group.show))
    what = title or _show_base(group.show)
    if group.season is not None:
        what += ", season %d" % group.season
    answered = aidiscextras.name_titles(
        what, year, read[0].kind if read else "", disc_names, asked, (),
        meter_file=getattr(state, "disc_meter", ""), subject="Show")
    for key, name in answered.items():
        named[keys[key]] = name
    return named


def _targets(group: Group, plan: discimages.Plan, numbers: dict,
             names: dict, pending: list) -> dict:
    """Where each pick goes. The extras are numbered over every extra, so a
    rerun names the ones still to rip as the first run would have."""
    targets: dict[discimages.Pick, str] = {}
    taken: set[str] = set()
    extras = 0
    base = _show_base(group.show)
    extras_dir = os.path.join(group.folder, discs.EXTRAS_FOLDER)
    for pick in plan.picks:
        if pick.role == "episode":
            assert group.season is not None
            target = os.path.join(group.folder, seriesnames.episode_stem(
                base, group.season, [numbers[pick]]) + ".mkv")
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


def rip_group(state, root: str, group: Group) -> int:
    """One season's discs ripped into place, as many titles as will; the
    number of titles put in place."""
    members = _ordered(group)
    if members is None:
        return 0
    sources = [source for source, _place in members]
    if discs.all_ripped(state, DONE_RECORD, sources):
        runlog.detail("  Already ripped, left as it is: "
                      + ", ".join(source.path for source in sources))
        discs.keep_discs(state, sources, group.folder)
        return 0
    read = discs.read_discs(sources)
    if read is None:
        return 0
    holding = {index for index, (_source, place) in enumerate(members)
               if not place.bonus}
    plan = discimages.plan_episodes(read, holding)
    if plan.refused:
        log("WARNING: %s - left as it is: %s" % (
            plan.refused, ", ".join(source.path for source in sources)))
        return 0
    discs.say_dropped(read, plan.dropped)
    numbers = _numbers(group, members, plan)
    done = discs.ripped_titles(state, DONE_RECORD, sources)
    pending = [pick for pick in plan.picks if pick.title not in done[pick.disc]]
    names = _names(state, group, read, plan, pending)
    targets = _targets(group, plan, numbers, names, pending)

    def describe(pick: discimages.Pick) -> str:
        if pick.role == "episode":
            return "episode %d" % numbers[pick]
        return "an extra"

    placed, left = discs.rip_plan(state, root, group.folder, sources, read,
                                  plan.picks, targets, DONE_RECORD, describe)
    said = ", ".join(os.path.basename(os.path.normpath(source.path))
                     for source in sources)
    if left:
        log("WARNING: ripped %d of the %d title(s) of %s, %d left for the next "
            "run - ./%s" % (len(plan.picks) - left, len(plan.picks), said,
                            left, os.path.relpath(group.folder, root)))
    else:
        count = len(numbers)
        span = ("episodes %d-%d" % (min(numbers.values()), max(numbers.values()))
                if count > 1 else "episode %d" % next(iter(numbers.values()))
                if count else "no episode")
        log("Ripped %s: %s and %d extra(s) - ./%s" % (
            said, span, len(plan.picks) - count,
            os.path.relpath(group.folder, root)))
    discs.keep_discs(state, sources, group.folder)
    return placed


def rip_discs(state, root: str) -> None:
    """Every disc under ``root`` ripped into its season's episodes and
    extras."""
    sources = discs.find_discs(root)
    if not sources:
        return
    log("Phase: ripping discs")
    for group in groups(root, sources):
        if safety.abort_requested():
            return
        rip_group(state, root, group)
