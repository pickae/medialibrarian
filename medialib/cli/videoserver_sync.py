"""videoserver-sync: what was watched, when, how it was rated and what is still
wanted, carried from one provider to another - a media server, or a site that
keeps a diary.

A run reads both sides, works out what the target lacks of the source and says
it. Only with -w is any of it written. Nothing is ever removed: nothing is marked
unwatched, no rating is replaced, and nothing leaves a watchlist.

Who the providers are and what each can take is `medialib/lib/syncproviders.py`;
what the target lacks is `medialib/lib/watchsync.py`. Neither they nor this
command know one provider from another.
"""

import collections
import datetime
import os
import sys
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from medialib import commands
from medialib.launch import launch
from medialib.lib import (
    ailetterboxd,
    clioptions,
    filmids,
    keepparts,
    runlog,
    syncproviders,
    syncstate,
    tooldeps,
    watchsync,
)
from medialib.lib.filmmatch import Found
from medialib.lib.syncproviders import Outcome, Provider, ProviderError, Side, SyncProvider
from medialib.lib.watchsync import Can, Change, State

PARTS = ("watched", "ratings", "progress", "watchlist")

USAGE_HEAD = """Usage:
    {program} [options] --from <provider>[=<which>]
                     --to <provider>[=<which>] [<path>...]
Between two media servers, a <path>, a file or a folder, limits the run to the
films and episodes in it.
Providers:
    plex[=<number>]     The Plex server plexUrl and plexToken name. <number> is
                        another account's on it, listed at <plexUrl>/accounts,
                        which can only be the source.
    jellyfin[=<user>]   The Jellyfin server jellyfinUrl and jellyfinApiKey name,
                        for jellyfinUser or the user named here.
    letterboxd[=<export.zip|account>]
                        A Letterboxd account. As the source, give its data
                        export (Settings > Data > Export), or its name, whose
                        public feed holds the fifty or so latest diary entries.
                        The first run needs an export. As the target, it gets a
                        file to upload.
Environment:
    plexUrl             The Plex server, e.g. http://192.168.1.10:32400
    plexToken           Its X-Plex-Token.
    jellyfinUrl         The Jellyfin server, e.g. http://192.168.1.10:8096
    jellyfinApiKey      An API key it made (Dashboard > API Keys).
    jellyfinUser        The user whose library this is.
    tmdbApiKey          Finds films the two sides have under other titles.
Options:"""

OPT_SPEC = """
f | <provider> | Read what was watched from this one. Required.
t | <provider> | Bring this one up to date with it. Required.
w |  | Write it. Without this, a run only says what it would
                    change.
b |  | Both ways: also bring --from up to date with --to.
O | <parts> | Only these, comma-separated: watched, ratings,
                    progress (how far something begun was played),
                    watchlist. Default: all of them.
s | <names> | Only the servers' libraries with these titles,
                    comma-separated. Default: every one. A watchlist belongs to
                    the account, and is not limited by it, nor by a <path>.
o | <file> | Where a provider that takes a file gets it. Default:
                    logs/<provider>-import-<date>.csv in the medialib data
                    directory. A file already there is kept, and the new one
                    gets a number.
F |  | Read everything rather than what changed since the last
                    run - which a run also does by itself once a week, to see
                    what was removed or marked unplayed.
S | <dir> | Remember what each provider had, and what it was told,
                    in <dir>. Default: data/videoserver-sync in the medialib
                    data directory.
h |  | Print this help page.
"""

OPT_VARS = ("f:source t:target w:write b:both O:parts s:sections o:out F:whole "
            "S:stateDir")
OPT_COLUMN = 20
OPT_LONG = ("f:from t:to w:write b:both O:only s:sections o:output F:full "
            "S:state h:help")


def spec(program: str) -> clioptions.Spec:
    return clioptions.with_shared_options(clioptions.Spec(
        head=USAGE_HEAD.format(program=program),
        options=OPT_SPEC,
        long=OPT_LONG,
        vars=OPT_VARS,
        checks="",
        column=OPT_COLUMN,
    ))


class End(NamedTuple):
    """One of the two providers of a run, as it was read."""

    name: str
    provider: Provider
    sync: SyncProvider
    kept: syncstate.Kept
    side: Side


class Plan(NamedTuple):
    """What one direction of a run would change."""

    source: End
    target: End
    changes: Sequence[Change]
    wanted: Sequence[State]
    unlisted: Sequence[State]           # wanted, and not in the target's library
    unwanted: Sequence[State]           # of a kind its watchlist does not take
    disagree: Sequence[tuple]           # (source State, target State)
    refused: Sequence[State]
    absent: Sequence[State]
    ambiguous: Sequence[tuple]          # (Film, Found)


# --- the command line -----------------------------------------------------------

def _ends(source: str | None, target: str | None) -> tuple:
    """The two providers named, each with its ``which``, or a UsageError."""
    if not (source and target):
        raise clioptions.UsageError(
            "--from and --to are both needed. The providers are %s."
            % ", ".join(syncproviders.PROVIDERS))
    one, other = syncproviders.named(source), syncproviders.named(target)
    if one[0] is other[0] and not one[0].twice:
        raise clioptions.UsageError("%s cannot be synced with itself."
                                    % one[0].display)
    if not (one[0].accounts or one[1]):
        raise clioptions.UsageError("--from %s needs %s: %s=<which>." % (
            one[0].name, one[0].which, one[0].name))
    return one, other


def _check_paths(paths: Sequence[str], providers: Sequence[Provider]) -> None:
    """Paths a run can be limited to, or a UsageError."""
    for provider in providers if paths else ():
        if not provider.files:
            raise clioptions.UsageError(
                "A path limits a run between two media servers, and %s keeps no "
                "files." % provider.display)
    for path in paths:
        if not os.path.exists(path):
            raise clioptions.UsageError('"%s" does not exist.' % path)


def _named_list(value: str | None) -> tuple:
    return tuple(filter(None, (name.strip() for name in (value or "").split(","))))


# --- reading --------------------------------------------------------------------

def _opened(named: Sequence, outs: Sequence[str], directory: str) -> list:
    """Each provider as (name, provider, sync, what is remembered of it)."""
    found = []
    for (provider, which), out in zip(named, outs, strict=True):
        sync = provider.open(which, out)
        name = provider.display
        if named[0][0] is named[1][0]:
            name += " (%s)" % (which or "the user the settings name")
        found.append((name, provider, sync, syncstate.load(syncstate.path_for(
            directory, provider.name, sync.account()))))
    if found[0][3].path == found[1][3].path:
        raise ProviderError("--from and --to name the same account")
    return found


def _read(opened: tuple, whole: bool) -> End:
    name, provider, sync, kept = opened
    side = sync.read(kept.read, whole)
    runlog.log("%s: %s, %s" % (name, _counted(side.items), "read whole"
               if side.whole else "what changed since the last run read"))
    return End(name, provider, sync, kept, side)


def _identified(end: End, other: End) -> End:
    """``end`` with TMDb's ids for the films ``other`` does not settle."""
    ids = filmids.looked_up([state.film for state in _films(end.side.items)],
                            [state.film for state in _films(other.side.items)],
                            end.kept.ids)

    def filled(states: Sequence[State]) -> list:
        return [state._replace(film=filmids.with_ids(state.film, ids))
                if state.kind == "movie" else state for state in states]
    return end._replace(kept=end.kept._replace(ids=ids), side=end.side._replace(
        items=filled(end.side.items), wanted=filled(end.side.wanted)))


def _remember(end: End, changed: bool) -> None:
    """Keep what the next run is to know. A run that changes nothing keeps only
    copies: what a provider was told, and is done with, stays as it was."""
    syncstate.save(end.kept._replace(read=end.side.keep)
                   if changed or end.side.copy else end.kept)


# --- the plan -------------------------------------------------------------------

def _limited(can: Can, parts: frozenset) -> Can:
    """What a provider takes, less what this run is not to carry."""
    if "watched" not in parts:
        can = can._replace(marks=False, plays="none", creates=False, counts=False)
    return can._replace(ratings=can.ratings and "ratings" in parts,
                        progress=can.progress and "progress" in parts,
                        watchlist=can.watchlist if "watchlist" in parts else "none")


def _of(states: Sequence[State], sections: tuple) -> list:
    """The items in the libraries a run is limited to. A provider without
    libraries has all of its items in every one."""
    return [state for state in states
            if not sections or not state.library or state.library in sections]


def _films(states: Sequence[State]) -> list:
    return [state for state in states if state.kind == "movie"]


def _episodes(states: Sequence[State]) -> list:
    return [state for state in states if state.kind == "episode"]


def _files(paths: Sequence[str]) -> set:
    """The names of every file in ``paths``."""
    found: list[str] = []
    for path in map(os.path.abspath, paths):
        if os.path.isfile(path):
            found.append(path)
        for folder, _folders, names in os.walk(path):
            found.extend(os.path.join(folder, name) for name in names)
    return watchsync.file_names(found)


def _within(groups: Sequence[watchsync.Group], names: set) -> list:
    """The films that have a file among ``names``. A copy the target keeps
    elsewhere is left out where it has one among them."""
    found = []
    for group in groups:
        target = tuple(state for state in group.target
                       if watchsync.is_one_of(state, names))
        if target or any(watchsync.is_one_of(state, names)
                         for state in group.source):
            found.append(group._replace(target=target or group.target))
    return found


def plan(source: End, target: End, parts: frozenset, sections: tuple = (),
         names: set | None = None) -> Plan:
    """What the target lacks - of the films and episodes that have a file among
    ``names``, where it is given."""
    can = _limited(target.sync.can, parts)
    here, there = source.side, target.side
    ours, theirs = _of(here.items, sections), _of(there.items, sections)
    groups = watchsync.groups(_films(ours), _films(theirs), source.sync.can.copies,
                              target.sync.can.copies, there.sent)
    episodes = watchsync.episodes(_episodes(ours), _episodes(theirs))
    if names is not None:
        groups = _within(groups, names)
        episodes = [pair for pair in episodes
                    if any(state and watchsync.is_one_of(state, names)
                           for state in pair)]
    found = watchsync.diff([*watchsync.pairs(groups), *episodes], can)
    wanted = watchsync.wishes(here.wanted, there.wanted, [
        *watchsync.seen(here.items), *watchsync.seen(there.items)], can,
        there.wanted_sent)
    unlisted: Sequence[State] = ()
    if can.listed_only:
        listed, unlisted = watchsync.listed(wanted, there.items)
        wanted = [wish for wish, _item in listed]
    return Plan(source, target, found.changes, wanted, unlisted,
                [state for state in here.wanted if state.kind == "show"]
                if can.watchlist == "films" else [],
                found.disagree, found.refused,
                found.absent if "watched" in parts else [], _ambiguous(groups))


def _ambiguous(groups: Sequence[watchsync.Group]) -> list:
    """The films that might be either of two, where knowing would have changed
    something: one the source watched or rated, or one of the target's that is
    not watched yet."""
    found = []
    for group in groups:
        if group.ambiguous and (
                any(state.watched or state.rating for state in group.source)
                or not all(state.watched for state in group.target)):
            film = (*group.source, *group.target)[0].film
            found.append((film, Found(None, group.ambiguous, group.how)))
    return found


# --- saying it ------------------------------------------------------------------

_KINDS = {"movie": "film(s)", "episode": "episode(s)", "show": "show(s)"}


def _counted(states: Iterable[State]) -> str:
    """How many there are of each kind; of nothing, that there are no films."""
    counts = collections.Counter(state.kind for state in states)
    return ", ".join("%d %s" % (counts[kind], said) for kind, said in _KINDS.items()
                     if counts[kind]) or "0 film(s)"


def _name(state: State) -> str:
    if state.kind != "episode":
        return str(state.film)
    if state.at:
        season, first, last = state.at
        return "%s S%02dE%02d%s" % (state.film, season, first,
                                    "-E%02d" % last if last > first else "")
    return "%s, %s" % (state.film, os.path.basename(state.files[0])
                       if state.files else "an episode without a number")


def _said(change: Change) -> str:
    parts = []
    if change.dates or change.last:
        parts.append("watched " + ", ".join(
            change.dates or (watchsync.local_day(change.last),)))
    elif change.watched:
        parts.append("watched")
    if change.times > 1:
        parts.append("played %d times" % change.times)
    if change.position:
        parts.append("begun, %s in" % datetime.timedelta(
            seconds=change.position // 1000))
    if change.rating:
        parts.append("rated %d/10" % change.rating)
    # A number of plays that is the first one the target has says no more.
    return ", ".join(parts) or "played once"


def _summed(changes: Sequence[Change]) -> str:
    """The changes to the episodes of one show in a line."""
    counts = [("watched", sum(change.watched for change in changes)),
              ("with a later or more plays", sum(
                  bool(change.last or change.dates or change.times)
                  and not change.watched for change in changes)),
              ("begun", sum(bool(change.position) for change in changes)),
              ("rated", sum(bool(change.rating) for change in changes))]
    return "%d episode(s): %s" % (len(changes), ", ".join(
        "%d %s" % (count, what) for what, count in counts if count))


def _listed(states: Sequence[State], said: Callable[[str], None]) -> None:
    """One line for each film, and one for all of a show's episodes."""
    shows = collections.Counter(str(state.film) for state in _episodes(states))
    for state in states:
        if state.kind != "episode":
            said("  %s" % (state.film,))
    for film, count in shows.items():
        said("  %s: %d episode(s)" % (film, count))


def _report_changes(one: Plan) -> None:
    shows: dict = {}
    for change in one.changes:
        item = change.target or change.source
        if item.kind == "episode":
            shows.setdefault((item.library, item.show, str(item.film)), []).append(change)
            continue
        runlog.result("  %s: %s" % (item.film, _said(change)))
        if str(item.film) != str(change.source.film):
            runlog.result("      on %s: %s" % (one.source.name, change.source.film))
    for (_library, _show, film), changes in shows.items():
        runlog.result("  %s: %s" % (film, _summed(changes)))
        for change in changes:
            runlog.detail("      %s: %s" % (_name(change.target or change.source),
                                            _said(change)))


def report(one: Plan, disagreements: bool = True) -> None:
    source, target = one.source.name, one.target.name
    runlog.result("%s -> %s: %s to bring up to date" % (
        source, target, _counted(change.source for change in one.changes)))
    _report_changes(one)
    if one.target.sync.can.watchlist == "none":
        runlog.log("%s keeps no watchlist" % target)
    else:
        runlog.result("%s -> %s: %s for the watchlist"
                      % (source, target, _counted(one.wanted)))
        for state in one.wanted:
            runlog.result("  %s" % (state.film,))
    if one.unwanted:
        runlog.log("%s on the watchlist left out: %s takes none"
                   % (_counted(one.unwanted), target))
    if one.unlisted:
        runlog.log("%s on the watchlist left out: not in the library of %s"
                   % (_counted(one.unlisted), target))
        _listed(one.unlisted, runlog.detail)
    if one.refused:
        runlog.log("%s left out: %s takes none" % (_counted(one.refused), target))
    if one.absent:
        runlog.log("%s watched on %s are not on %s"
                   % (_counted(one.absent), source, target))
        _listed(one.absent, runlog.detail)
    if one.ambiguous:
        runlog.warn("%d film(s) might each be either of two, and are left alone:"
                    % len(one.ambiguous))
        for film, found in one.ambiguous:
            runlog.warn("  %s - %s" % (film, "; ".join(map(str, found.ambiguous))))
    if disagreements and one.disagree:
        runlog.warn("%s are rated differently, and neither rating is changed:"
                    % _counted(here for here, _there in one.disagree))
        for here, there in one.disagree:
            runlog.warn("  %s: %s %d/10, %s %d/10" % (
                _name(here), source, here.rating, target, there.rating))


def _suggested(plans: Sequence[Plan], sections: tuple) -> None:
    """What a model makes of the films that titles alone did not settle. It is
    said, and changes nothing."""
    ends = plans[0].source, plans[0].target
    if ends[0].provider.titles_only == ends[1].provider.titles_only:
        return
    bare, other = ends if ends[0].provider.titles_only else ends[::-1]
    ailetterboxd.report_suggestions(ailetterboxd.suggest_for_sync(
        _of(_films(other.side.items), sections),
        [state.film for state in _films(bare.side.items)],
        [pair for one in plans for pair in one.ambiguous]), other.name)


def _came_of(target: End, outcome: Outcome) -> None:
    if outcome.done:
        runlog.result("%s: %d change(s) made" % (target.name, outcome.done))
    for state, reason in outcome.left:
        runlog.warn("%s: %s: left out: %s" % (target.name, _name(state), reason))
    for state, reason in outcome.failed:
        runlog.error("%s: %s: %s" % (target.name, _name(state), reason))
    if outcome.waiting:
        runlog.result("%s: %d change(s) wait for you:" % (target.name,
                                                          outcome.waiting))
    for path, what in outcome.files:
        runlog.result('  "%s": %s' % (path, what))


# --- the run --------------------------------------------------------------------

def cli(argv: list | None = None) -> int:
    return launch(main, __spec__.name, argv)


def main(argv: list, program: str = "videoserver-sync",
         script_dir: str = "") -> int:
    declaration = spec(program)
    if not argv:
        sys.stdout.write(clioptions.no_args_text(declaration))
        return 1
    result, status = clioptions.read_command_line(declaration, argv)
    if result is None:
        return status
    values, given = result.values, result.given
    try:
        named = _ends(values["source"], values["target"])
        parts = keepparts.parse(values["parts"] or "", PARTS, "-O")
        _check_paths(result.positionals, [provider for provider, _which in named])
    except clioptions.UsageError as error:
        clioptions.refuse_usage(declaration, error.message)
        return 1
    if tooldeps.require_tools(program, ["curl"]):
        return 1
    try:
        script_dir = script_dir or commands.script_dir()
        outs = [values["out"] or commands.logs_file(
            script_dir, "%s-import-%s.csv" % (
                provider.name, datetime.date.today().isoformat()))
            for provider, _which in named]
        return _run(named, parts, _named_list(values["sections"]),
                    result.positionals, outs,
                    values["stateDir"] or os.path.join(script_dir, "data",
                                                       program),
                    both="b" in given, write="w" in given, whole="F" in given)
    except (ProviderError, ValueError, OSError) as error:
        runlog.error(str(error))
        return 1


def _run(named: Sequence, parts: frozenset, sections: tuple,
         paths: Sequence[str], outs: Sequence[str], directory: str, both: bool,
         write: bool, whole: bool) -> int:
    opened = _opened(named, outs, directory)
    for _name, _provider, sync, _kept in opened if both else opened[1:]:
        if sync.read_only:
            raise ProviderError(sync.read_only)
    one, other = (_read(end, whole) for end in opened)
    held = {state.library for end in (one, other) for state in end.side.items}
    missing = [name for name in sections if name not in held]
    if missing:
        raise ProviderError("no library with anything in it is called %s"
                            % " or ".join('"%s"' % name for name in missing))
    names = _files(paths) if paths else None
    if names is not None and not any(
            watchsync.is_one_of(state, names)
            for end in (one, other) for state in end.side.items):
        raise ProviderError("neither %s nor %s has a file in %s" % (
            one.name, other.name, ", ".join('"%s"' % path for path in paths)))
    one = _identified(one, other)
    other = _identified(other, one)

    plans = [plan(one, other, parts, sections, names)]
    if both:
        # From the same read: what one direction is about to change is not news
        # to the other.
        plans.append(plan(other, one, parts, sections, names))
    for count, each in enumerate(plans):
        report(each, disagreements=not count)
    if (paths or sections) and any(each.wanted for each in plans):
        runlog.log("A watchlist belongs to the account: it is not limited to the %s"
                   % ("paths" if paths else "libraries"))
    _suggested(plans, sections)

    for end in (one, other):
        _remember(end, changed=write)
    if not write:
        runlog.result("Nothing was changed. Add -w to write this.")
        return 0
    failed = 0
    for each in plans:
        try:
            outcome = each.target.sync.write(each.changes, each.wanted)
        finally:
            # Also for a run that is stopped half way: what a server dated to the
            # moment it was told is known only here.
            _remember(each.target, changed=True)
        _came_of(each.target, outcome)
        failed += len(outcome.failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(cli())
